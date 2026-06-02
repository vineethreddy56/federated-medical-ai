"""
server.py — Central Aggregator (Flower Server)
===============================================
The server NEVER sees raw data. It only handles model weights.

Responsibilities:
  1. Broadcast global model to all clients each round
  2. Collect updated weights from clients
  3. Aggregate using Federated Averaging (FedAvg)
  4. Evaluate the global model on a held-out test set
  5. Detect potentially malicious clients (gradient norm outliers)
  6. Log each round's contribution hashes to the blockchain

FedAvg Formula:
  w_global = Σ (n_k / N) * w_k
  where:
    w_k = weights from client k
    n_k = number of samples client k trained on
    N   = total samples across all clients

  Clients with MORE data have proportionally MORE influence.
  This is fair: a hospital with 10,000 patients should count more
  than a hospital with 100 patients.

Usage:
    python server.py --num-rounds 10 --num-clients 5
"""

import argparse
import warnings
warnings.filterwarnings("ignore")

import hashlib
import json
import numpy as np
import torch
import flwr as fl
from flwr.common import Metrics, Parameters, FitRes, EvaluateRes, Scalar
from flwr.server.client_proxy import ClientProxy
from typing import Dict, List, Optional, Tuple, Union

from model import MedicalCNN, set_model_parameters, get_model_parameters
from utils.data_utils import get_test_dataloader

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ─────────────────────────────────────────────
# Malicious Client Detection
# ─────────────────────────────────────────────

def detect_malicious_updates(
    results: List[Tuple[ClientProxy, FitRes]],
    z_threshold: float = 2.5,
) -> Tuple[List, List[int]]:
    """
    Detect potential model poisoning attacks using gradient norm analysis.

    Strategy: Compute the L2 norm of each client's weight update.
    Honest clients' norms cluster together.
    Attackers who inject backdoors or flip labels produce OUTLIER norms.

    We use Z-score to flag clients whose update norm is statistically unusual.

    Args:
        results: list of (client_proxy, fit_result) from Flower
        z_threshold: number of standard deviations to consider suspicious

    Returns:
        (filtered_results, flagged_client_indices)
    """
    if len(results) < 3:
        # Can't do meaningful outlier detection with fewer than 3 clients
        return results, []

    # Compute L2 norm of each client's full parameter vector
    norms = []
    for _, fit_res in results:
        params = fl.common.parameters_to_ndarrays(fit_res.parameters)
        flat = np.concatenate([p.flatten() for p in params])
        norms.append(np.linalg.norm(flat))

    norms = np.array(norms)
    mean_norm = np.mean(norms)
    std_norm = np.std(norms)

    if std_norm < 1e-8:
        # All norms identical — no outliers
        return results, []

    z_scores = np.abs((norms - mean_norm) / std_norm)

    # Flag clients with extreme z-scores
    flagged = [i for i, z in enumerate(z_scores) if z > z_threshold]
    clean_results = [r for i, r in enumerate(results) if i not in flagged]

    if flagged:
        print(f"\n⚠️  [Security] Flagged {len(flagged)} suspicious client(s):")
        for i in flagged:
            cid = results[i][1].metrics.get("client_id", i)
            print(f"   Client {cid}: norm={norms[i]:.4f}, z-score={z_scores[i]:.2f}")
        print(f"   Proceeding with {len(clean_results)} clean clients.\n")

    return clean_results, flagged


# ─────────────────────────────────────────────
# Weight Hashing (for Blockchain Logging)
# ─────────────────────────────────────────────

def hash_parameters(parameters: List[np.ndarray]) -> str:
    """
    Create a SHA-256 fingerprint of model weights.

    This hash is logged to the blockchain each round.
    It proves WHAT model was produced, WHEN, without revealing the weights.
    If anyone tampers with the logged weights, the hash won't match.
    """
    flat = np.concatenate([p.flatten() for p in parameters])
    # Convert to bytes and hash
    param_bytes = flat.tobytes()
    return hashlib.sha256(param_bytes).hexdigest()


# ─────────────────────────────────────────────
# Custom FedAvg Strategy
# ─────────────────────────────────────────────

class SecureFedAvg(fl.server.strategy.FedAvg):
    """
    Enhanced Federated Averaging with:
      - Malicious client detection
      - Per-round global model evaluation
      - Blockchain logging (connects to blockchain.py)
      - Detailed round metrics logging
    """

    def __init__(
        self,
        num_rounds: int,
        use_blockchain: bool = False,
        *args, **kwargs
    ):
        super().__init__(*args, **kwargs)
        self.num_rounds = num_rounds
        self.use_blockchain = use_blockchain
        self.round_metrics: List[Dict] = []

        # Test set for server-side global evaluation
        self.test_loader = get_test_dataloader()
        self.global_model = MedicalCNN(num_classes=10).to(DEVICE)

        print(f"[Server] SecureFedAvg initialized")
        print(f"         Rounds: {num_rounds}, Blockchain: {use_blockchain}")

    def aggregate_fit(
        self,
        server_round: int,
        results: List[Tuple[ClientProxy, FitRes]],
        failures: List[Union[Tuple[ClientProxy, FitRes], BaseException]],
    ) -> Tuple[Optional[Parameters], Dict[str, Scalar]]:
        """
        Called after all clients finish local training.
        This is where we:
          1. Screen for malicious updates
          2. Aggregate clean weights using FedAvg
          3. Log the result to blockchain
        """
        if not results:
            return None, {}

        print(f"\n{'='*50}")
        print(f"[Server] Round {server_round}/{self.num_rounds} aggregation")
        print(f"         Received updates from {len(results)} clients "
              f"({len(failures)} failures)")

        # ── Step 1: Malicious client detection ──────────────────────────
        clean_results, flagged = detect_malicious_updates(results)

        # ── Step 2: Standard FedAvg aggregation on clean results ────────
        aggregated_params, aggregated_metrics = super().aggregate_fit(
            server_round, clean_results, failures
        )

        # ── Step 3: Blockchain logging ───────────────────────────────────
        if aggregated_params is not None and self.use_blockchain:
            try:
                from blockchain import FLBlockchainLogger
                params_list = fl.common.parameters_to_ndarrays(aggregated_params)
                weight_hash = hash_parameters(params_list)

                # Collect per-client accuracy for logging
                client_accuracies = {
                    res.metrics.get("client_id", i): res.metrics.get("train_accuracy", 0)
                    for i, (_, res) in enumerate(results)
                }

                logger = FLBlockchainLogger()
                tx_hash = logger.log_round(
                    round_num=server_round,
                    weight_hash=weight_hash,
                    client_accuracies=client_accuracies,
                    num_participants=len(clean_results),
                )
                print(f"[Blockchain] Round {server_round} logged — tx: {tx_hash[:20]}...")

            except Exception as e:
                print(f"[Blockchain] Logging skipped: {e}")

        # ── Step 4: Log round summary ─────────────────────────────────────
        round_summary = {
            "round": server_round,
            "clients_participated": len(results),
            "clients_flagged": len(flagged),
            "clients_used": len(clean_results),
        }
        self.round_metrics.append(round_summary)
        print(f"[Server] Round {server_round} complete — "
              f"{len(clean_results)}/{len(results)} clients used")

        return aggregated_params, aggregated_metrics

    def evaluate(
        self,
        server_round: int,
        parameters: Parameters,
    ) -> Optional[Tuple[float, Dict[str, Scalar]]]:
        """
        Server-side evaluation: load aggregated weights, test on held-out set.
        This gives an unbiased accuracy measure after each round.
        """
        # Load aggregated weights into the server's model
        params_list = fl.common.parameters_to_ndarrays(parameters)
        set_model_parameters(self.global_model, params_list)
        self.global_model.eval()

        criterion = torch.nn.CrossEntropyLoss()
        total_loss = 0.0
        correct = 0
        total = 0

        with torch.no_grad():
            for images, labels in self.test_loader:
                images, labels = images.to(DEVICE), labels.to(DEVICE)
                outputs = self.global_model(images)
                loss = criterion(outputs, labels)
                total_loss += loss.item()
                _, predicted = outputs.max(1)
                total += labels.size(0)
                correct += predicted.eq(labels).sum().item()

        avg_loss = total_loss / len(self.test_loader)
        accuracy = correct / total

        print(f"\n[Server] ✅ Global model — Round {server_round}: "
              f"loss={avg_loss:.4f}, accuracy={accuracy:.4f} ({100*accuracy:.1f}%)")

        # Save model checkpoint every 5 rounds
        if server_round % 5 == 0:
            torch.save(self.global_model.state_dict(),
                       f"global_model_round_{server_round}.pt")
            print(f"[Server] Model checkpoint saved.")

        return avg_loss, {"accuracy": accuracy}


# ─────────────────────────────────────────────
# Metric Aggregation Helpers
# ─────────────────────────────────────────────

def weighted_average_metrics(metrics: List[Tuple[int, Metrics]]) -> Metrics:
    """
    Aggregate client metrics (accuracy, loss) weighted by dataset size.
    Flower calls this to summarize fit() metrics from all clients.
    """
    total_samples = sum(num_samples for num_samples, _ in metrics)

    weighted_acc = sum(
        num_samples * m.get("train_accuracy", 0)
        for num_samples, m in metrics
    ) / total_samples

    return {"train_accuracy": weighted_acc}


# ─────────────────────────────────────────────
# Entry Point
# ─────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Federated Learning Aggregation Server")
    parser.add_argument("--num-rounds", type=int, default=10,
                        help="Number of federated learning rounds")
    parser.add_argument("--num-clients", type=int, default=5,
                        help="Number of hospital clients to expect")
    parser.add_argument("--min-clients", type=int, default=3,
                        help="Minimum clients needed to start a round")
    parser.add_argument("--server-address", type=str, default="0.0.0.0:8080",
                        help="Address to listen on")
    parser.add_argument("--use-blockchain", action="store_true",
                        help="Log rounds to Ethereum blockchain")
    args = parser.parse_args()

    print(f"\n{'='*50}")
    print(f"  Decentralized Federated Learning Server")
    print(f"  Rounds: {args.num_rounds}, Clients: {args.num_clients}")
    print(f"{'='*50}\n")

    # Create the initial global model and get its parameters
    initial_model = MedicalCNN(num_classes=10)
    initial_params = fl.common.ndarrays_to_parameters(
        get_model_parameters(initial_model)
    )

    # Build the secure aggregation strategy
    strategy = SecureFedAvg(
        num_rounds=args.num_rounds,
        use_blockchain=args.use_blockchain,
        # FedAvg base config:
        fraction_fit=1.0,           # Use ALL available clients each round
        fraction_evaluate=1.0,      # Evaluate on ALL clients
        min_fit_clients=args.min_clients,
        min_evaluate_clients=args.min_clients,
        min_available_clients=args.min_clients,
        initial_parameters=initial_params,
        fit_metrics_aggregation_fn=weighted_average_metrics,
        # Send training config to clients each round:
        on_fit_config_fn=lambda rnd: {
            "server_round": rnd,
            "local_epochs": 1 if rnd <= 3 else 2,  # more epochs in later rounds
            "learning_rate": 0.001 if rnd <= 5 else 0.0005,  # LR decay
        },
        evaluate_metrics_aggregation_fn=weighted_average_metrics,
    )

    # Start the Flower server
    history = fl.server.start_server(
        server_address=args.server_address,
        config=fl.server.ServerConfig(num_rounds=args.num_rounds),
        strategy=strategy,
    )

    print(f"\n{'='*50}")
    print(f"  Training Complete!")
    print(f"  Final accuracy: {history.metrics_distributed.get('accuracy', [])[-1] if history.metrics_distributed.get('accuracy') else 'N/A'}")
    print(f"{'='*50}")


if __name__ == "__main__":
    main()
