"""
blockchain.py — Ethereum Smart Contract Interface
===================================================
This module connects the Python FL pipeline to the FLLogger smart contract.

It handles:
  - Connecting to the local Hardhat node via Web3.py
  - Loading the deployed contract ABI and address from deployment.json
  - Hashing model weights (SHA-256 → bytes32)
  - Logging each FL round on-chain
  - Querying the audit trail
  - Verifying model integrity by re-checking hashes

Architecture reminder:
  server.py  →  blockchain.py  →  Hardhat node  →  FLLogger.sol
  (calls log_round after each aggregation)

Usage:
    # Test the connection and log a dummy round
    python blockchain.py --test

    # Query all logged rounds
    python blockchain.py --query

    # Verify a specific round's model hash
    python blockchain.py --verify 3 path/to/model_round_3.pt
"""

import argparse
import hashlib
import json
import time
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass

try:
    from web3 import Web3
    from web3.middleware import geth_poa_middleware
    WEB3_AVAILABLE = True
except ImportError:
    WEB3_AVAILABLE = False
    print("[Blockchain] web3 not installed. Run: pip install web3")


# ─────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────

HARDHAT_RPC_URL = "http://127.0.0.1:8545"
DEPLOYMENT_FILE  = Path(__file__).parent / "deployment.json"


# ─────────────────────────────────────────────
# Data Classes
# ─────────────────────────────────────────────

@dataclass
class RoundRecord:
    """Python representation of one on-chain round log entry."""
    round_number: int
    model_hash: str          # hex string, 0x-prefixed
    timestamp: int           # Unix timestamp
    participants: List[str]  # Ethereum addresses
    accuracy_bps: int        # accuracy × 10000 (basis points)
    accuracy_pct: float      # human-readable percentage
    flagged: bool
    tx_hash: Optional[str] = None


# ─────────────────────────────────────────────
# Hash Utilities
# ─────────────────────────────────────────────

def hash_numpy_weights(parameters: List[np.ndarray]) -> bytes:
    """
    Compute SHA-256 of model weights represented as numpy arrays.

    The hash is deterministic — same weights always produce the same hash.
    We concatenate all parameter arrays into a single byte stream before hashing
    so that the layer order is preserved in the fingerprint.

    Returns raw 32-byte digest (bytes32 in Solidity).
    """
    flat = np.concatenate([p.flatten().astype(np.float32) for p in parameters])
    return hashlib.sha256(flat.tobytes()).digest()


def hash_pytorch_model(model_path: str) -> bytes:
    """
    Hash a saved PyTorch model checkpoint (.pt file).
    Used for post-hoc verification — load saved weights, recompute hash,
    compare against what's on-chain.
    """
    try:
        import torch
        state_dict = torch.load(model_path, map_location="cpu")
        arrays = [v.numpy() for v in state_dict.values()]
        return hash_numpy_weights(arrays)
    except Exception as e:
        raise RuntimeError(f"Failed to hash model at {model_path}: {e}")


def bytes_to_hex(b: bytes) -> str:
    """Convert raw bytes to 0x-prefixed hex string (for display)."""
    return "0x" + b.hex()


# ─────────────────────────────────────────────
# Main Blockchain Logger Class
# ─────────────────────────────────────────────

class FLBlockchainLogger:
    """
    Python interface to the FLLogger smart contract.

    Typical usage in server.py:
        logger = FLBlockchainLogger()
        tx_hash = logger.log_round(
            round_num=3,
            weight_hash=hash_numpy_weights(aggregated_params),
            participant_addresses=["0xABC...", "0xDEF..."],
            accuracy=0.9512,
        )

    The logger caches the Web3 connection and contract instance,
    so creating one instance per server session is fine.
    """

    def __init__(
        self,
        rpc_url: str = HARDHAT_RPC_URL,
        deployment_file: Path = DEPLOYMENT_FILE,
    ):
        if not WEB3_AVAILABLE:
            raise RuntimeError("Install web3: pip install web3")

        # Connect to node
        self.w3 = Web3(Web3.HTTPProvider(rpc_url))

        # Some test networks (Hardhat, Ganache) use PoA consensus
        # This middleware handles the extra block fields they add
        self.w3.middleware_onion.inject(geth_poa_middleware, layer=0)

        if not self.w3.is_connected():
            raise ConnectionError(
                f"Cannot connect to Ethereum node at {rpc_url}.\n"
                f"Start Hardhat with: npx hardhat node"
            )

        print(f"[Blockchain] Connected to node at {rpc_url}")
        print(f"[Blockchain] Chain ID: {self.w3.eth.chain_id}")

        # Load deployment info (written by deploy.js)
        if not deployment_file.exists():
            raise FileNotFoundError(
                f"deployment.json not found at {deployment_file}.\n"
                f"Deploy the contract first: npx hardhat run scripts/deploy.js --network localhost"
            )

        with open(deployment_file) as f:
            self.deployment = json.load(f)

        self.contract = self.w3.eth.contract(
            address=self.deployment["contractAddress"],
            abi=self.deployment["abi"],
        )

        # The aggregator account signs all transactions
        # In Hardhat, account[0] is pre-funded automatically
        self.aggregator = self.w3.eth.accounts[0]

        print(f"[Blockchain] Contract: {self.deployment['contractAddress']}")
        print(f"[Blockchain] Aggregator: {self.aggregator}")
        print(f"[Blockchain] Registered hospitals: {len(self.deployment['hospitalAddresses'])}")

    # ─────────────────────────────────────────────
    # Write Operations (cost gas on mainnet)
    # ─────────────────────────────────────────────

    def log_round(
        self,
        round_num: int,
        weight_hash: bytes,
        participant_addresses: List[str],
        accuracy: float,
    ) -> str:
        """
        Write one FL round to the blockchain.

        Args:
            round_num:             round index (1-based, must be sequential)
            weight_hash:           raw 32-byte SHA-256 of aggregated weights
            participant_addresses: list of hospital Ethereum addresses
            accuracy:              float 0.0–1.0 (converted to basis points on-chain)

        Returns:
            Transaction hash (hex string) — permanent on-chain identifier
        """
        # Convert accuracy to basis points (integer math, no floats on-chain)
        accuracy_bps = int(accuracy * 10000)
        accuracy_bps = max(0, min(10000, accuracy_bps))

        # Solidity bytes32: pad or truncate to exactly 32 bytes
        hash_bytes32 = weight_hash[:32].ljust(32, b'\x00')

        # Checksum addresses (Ethereum requires this format)
        checksummed = [
            Web3.to_checksum_address(addr)
            for addr in participant_addresses
        ]

        # Build and send the transaction
        try:
            tx = self.contract.functions.logRound(
                round_num,
                hash_bytes32,
                checksummed,
                accuracy_bps,
            ).transact({
                "from": self.aggregator,
                "gas": 300_000,   # upper bound; actual cost ~85k
            })

            # Wait for the transaction to be mined
            receipt = self.w3.eth.wait_for_transaction_receipt(tx, timeout=30)

            tx_hash = receipt["transactionHash"].hex()
            block_num = receipt["blockNumber"]

            print(f"[Blockchain] Round {round_num} logged")
            print(f"             tx:    0x{tx_hash[:20]}...")
            print(f"             block: {block_num}")
            print(f"             accuracy: {accuracy_bps/100:.2f}%")

            return tx_hash

        except Exception as e:
            print(f"[Blockchain] ERROR logging round {round_num}: {e}")
            raise

    def flag_round(self, round_num: int, reason: str) -> str:
        """Mark a round for review (e.g. poisoning detected by server.py)."""
        tx = self.contract.functions.flagRound(
            round_num, reason
        ).transact({"from": self.aggregator, "gas": 100_000})
        receipt = self.w3.eth.wait_for_transaction_receipt(tx)
        return receipt["transactionHash"].hex()

    # ─────────────────────────────────────────────
    # Read Operations (free — no gas)
    # ─────────────────────────────────────────────

    def get_round(self, round_num: int) -> RoundRecord:
        """Fetch a single round's log from the chain."""
        raw = self.contract.functions.getRound(round_num).call()

        # Solidity struct returns as a tuple; unpack by position
        return RoundRecord(
            round_number=raw[0],
            model_hash=bytes_to_hex(raw[1]),
            timestamp=raw[2],
            participants=list(raw[3]),
            accuracy_bps=raw[4],
            accuracy_pct=raw[4] / 100.0,
            flagged=raw[6],
        )

    def get_all_rounds(self) -> List[RoundRecord]:
        """Fetch the complete audit trail."""
        total = self.contract.functions.totalRounds().call()
        return [self.get_round(i + 1) for i in range(total)]

    def verify_model_hash(self, round_num: int, model_path: str) -> bool:
        """
        Verify that a saved model file matches what was logged on-chain.

        This is how a regulator or auditor confirms integrity:
          1. They receive the model file from the hospital/aggregator
          2. They call this function with the round number
          3. True = file matches exactly what was committed on-chain
          4. False = file has been modified (tampering detected)
        """
        recomputed_hash = hash_pytorch_model(model_path)
        result = self.contract.functions.verifyRoundHash(
            round_num,
            recomputed_hash[:32].ljust(32, b'\x00'),
        ).call()

        status = "MATCH" if result else "MISMATCH"
        print(f"[Blockchain] Hash verification round {round_num}: {status}")
        if not result:
            on_chain = self.get_round(round_num).model_hash
            recomputed = bytes_to_hex(recomputed_hash)
            print(f"             On-chain:   {on_chain}")
            print(f"             Recomputed: {recomputed}")
        return result

    def get_hospital_contributions(self, address: str) -> int:
        """How many rounds did this hospital contribute to?"""
        return self.contract.functions.getHospitalContributions(
            Web3.to_checksum_address(address)
        ).call()

    def print_audit_report(self):
        """Pretty-print the full on-chain audit trail."""
        rounds = self.get_all_rounds()
        total = self.contract.functions.totalRounds().call()

        print(f"\n{'='*60}")
        print(f"  FL Audit Trail — {total} rounds on-chain")
        print(f"  Contract: {self.deployment['contractAddress']}")
        print(f"{'='*60}")

        for r in rounds:
            flag = " [FLAGGED]" if r.flagged else ""
            ts = time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime(r.timestamp))
            print(f"\n  Round {r.round_number}{flag}")
            print(f"    Timestamp:    {ts}")
            print(f"    Model hash:   {r.model_hash[:20]}...")
            print(f"    Participants: {r.num_participants if hasattr(r, 'num_participants') else len(r.participants)}")
            print(f"    Accuracy:     {r.accuracy_pct:.2f}%")

        print(f"\n{'='*60}")
        print("  Hospital contribution counts:")
        for addr in self.deployment["hospitalAddresses"]:
            count = self.get_hospital_contributions(addr)
            hid = self.deployment["hospitalIds"][
                self.deployment["hospitalAddresses"].index(addr)
            ]
            print(f"    {hid} ({addr[:10]}...): {count} rounds")
        print(f"{'='*60}\n")


# ─────────────────────────────────────────────
# Lightweight Fallback (no Hardhat running)
# ─────────────────────────────────────────────

class MockBlockchainLogger:
    """
    Drop-in replacement when no Ethereum node is available.
    Logs to a local JSON file instead of the blockchain.

    Use this during development when you don't want to
    run Hardhat alongside the FL simulation.
    """

    def __init__(self, log_file: str = "mock_chain.json"):
        self.log_file = Path(log_file)
        self.rounds = []
        if self.log_file.exists():
            with open(self.log_file) as f:
                self.rounds = json.load(f)
        print(f"[MockChain] Using local log file: {log_file}")

    def log_round(self, round_num, weight_hash, participant_addresses, accuracy):
        entry = {
            "round": round_num,
            "hash": bytes_to_hex(weight_hash) if isinstance(weight_hash, bytes) else weight_hash,
            "participants": participant_addresses,
            "accuracy": round(accuracy * 100, 2),
            "timestamp": int(time.time()),
        }
        self.rounds.append(entry)
        with open(self.log_file, "w") as f:
            json.dump(self.rounds, f, indent=2)
        fake_tx = hashlib.sha256(json.dumps(entry).encode()).hexdigest()
        print(f"[MockChain] Round {round_num} logged (mock tx: {fake_tx[:20]}...)")
        return fake_tx

    def print_audit_report(self):
        print(f"\n[MockChain] {len(self.rounds)} rounds logged to {self.log_file}")
        for r in self.rounds:
            print(f"  Round {r['round']}: acc={r['accuracy']}%, hash={r['hash'][:20]}...")


# ─────────────────────────────────────────────
# Factory: pick real or mock automatically
# ─────────────────────────────────────────────

def get_logger(use_blockchain: bool = True) -> "FLBlockchainLogger | MockBlockchainLogger":
    """
    Return the best available logger.
    Falls back to MockBlockchainLogger if Hardhat isn't running.
    """
    if not use_blockchain:
        return MockBlockchainLogger()

    try:
        return FLBlockchainLogger()
    except Exception as e:
        print(f"[Blockchain] Real chain unavailable ({e}), falling back to mock logger")
        return MockBlockchainLogger()


# ─────────────────────────────────────────────
# CLI Entry Point
# ─────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="FLLogger blockchain interface")
    parser.add_argument("--test", action="store_true",
                        help="Log 3 dummy rounds and verify them")
    parser.add_argument("--query", action="store_true",
                        help="Print the full audit trail")
    parser.add_argument("--verify", type=int, metavar="ROUND",
                        help="Verify round N's model hash")
    parser.add_argument("--model-path", type=str,
                        help="Path to saved .pt file (used with --verify)")
    parser.add_argument("--mock", action="store_true",
                        help="Use mock logger (no Hardhat required)")
    args = parser.parse_args()

    logger = get_logger(use_blockchain=not args.mock)

    if args.test:
        print("\n[Test] Logging 3 dummy rounds...")
        deployment = json.load(open(DEPLOYMENT_FILE)) if DEPLOYMENT_FILE.exists() else {}
        participants = deployment.get("hospitalAddresses", ["0x" + "1" * 40] * 3)

        for i in range(1, 4):
            dummy_weights = [np.random.randn(784, 128), np.random.randn(128)]
            weight_hash = hash_numpy_weights(dummy_weights)
            logger.log_round(
                round_num=i,
                weight_hash=weight_hash,
                participant_addresses=participants[:3 + i % 2],
                accuracy=0.70 + i * 0.08,
            )

        logger.print_audit_report()

    elif args.query:
        logger.print_audit_report()

    elif args.verify:
        if not args.model_path:
            print("--model-path required with --verify")
            return
        match = logger.verify_model_hash(args.verify, args.model_path)
        print(f"Integrity check: {'PASSED' if match else 'FAILED'}")

    else:
        parser.print_help()


if __name__ == "__main__":
    main()
