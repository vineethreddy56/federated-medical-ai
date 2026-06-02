"""
main.py — End-to-End Federated Learning Simulation
====================================================
Single entry point that orchestrates the entire system:

  Phase 2: Federated Learning  (Flower + FedAvg)
  Phase 3: Privacy Layer       (Opacus DP)
  Phase 4: Blockchain Logging  (Web3.py + FLLogger.sol)

This script runs everything in a SINGLE PROCESS using Flower's
in-process simulation mode — no need to open 6 terminals.

For production deployment (separate machines), use:
  Terminal 1: python server.py
  Terminals 2-6: python client.py --client-id N

Usage:
    # Quickstart (no DP, no blockchain)
    python main.py

    # Full stack (DP + blockchain)
    python main.py --use-dp --use-blockchain --rounds 10

    # Non-IID data (harder, more realistic)
    python main.py --non-iid --use-dp --rounds 15

    # Strong privacy experiment
    python main.py --use-dp --dp-epsilon 1.0 --dp-noise 2.0 --rounds 5
"""

import argparse
import json
import time
import warnings
warnings.filterwarnings("ignore")

import torch
import numpy as np
import flwr as fl
from flwr.common import ndarrays_to_parameters, parameters_to_ndarrays

from model import MedicalCNN, get_model_parameters
from utils.data_utils import get_client_dataloader, get_test_dataloader
from privacy import DPConfig, train_with_dp, privacy_budget_planner
from blockchain import get_logger, hash_numpy_weights


# ─────────────────────────────────────────────
# Inline Client Factory (for simulation mode)
# ─────────────────────────────────────────────

def make_client_fn(num_clients: int, dp_config, iid: bool, device: str):
    """
    Returns a closure that Flower's simulation engine calls to
    instantiate each client on demand.

    In simulation mode, all clients run in the same process using
    virtual client IDs — no network sockets needed.
    """
    def client_fn(cid: str):
        """Create a hospital client for a given virtual client ID."""
        client_id = int(cid)
        model = MedicalCNN(num_classes=10).to(device)
        train_loader, val_loader = get_client_dataloader(
            client_id=client_id,
            num_clients=num_clients,
            batch_size=32,
            iid=iid,
        )

        class InlineClient(fl.client.NumPyClient):
            def get_parameters(self, config):
                return get_model_parameters(model)

            def fit(self, parameters, config):
                # Load global model weights
                from model import set_model_parameters
                set_model_parameters(model, parameters)

                epochs = config.get("local_epochs", 1)
                lr     = config.get("learning_rate", 0.001)
                rnd    = config.get("server_round", 1)

                if dp_config:
                    trained, metrics = train_with_dp(
                        model=model,
                        train_loader=train_loader,
                        config=dp_config,
                        epochs=epochs,
                        learning_rate=lr,
                        device=device,
                    )
                    # Re-bind model reference after Opacus wraps it
                    updated_params = get_model_parameters(trained)
                    eps = metrics.get("epsilon_spent", -1.0)
                else:
                    import torch.nn as nn
                    model.train()
                    opt = torch.optim.Adam(model.parameters(), lr=lr)
                    crit = nn.CrossEntropyLoss()
                    total_loss, correct, total = 0.0, 0, 0
                    for _ in range(epochs):
                        for imgs, labels in train_loader:
                            imgs, labels = imgs.to(device), labels.to(device)
                            opt.zero_grad()
                            out = model(imgs)
                            loss = crit(out, labels)
                            loss.backward()
                            opt.step()
                            total_loss += loss.item()
                            _, pred = out.max(1)
                            total += labels.size(0)
                            correct += pred.eq(labels).sum().item()
                    updated_params = get_model_parameters(model)
                    metrics = {
                        "train_loss": total_loss / (epochs * len(train_loader)),
                        "train_accuracy": correct / total,
                    }
                    eps = -1.0

                return (
                    updated_params,
                    len(train_loader.dataset),
                    {
                        "train_accuracy": float(metrics.get("train_accuracy", 0)),
                        "epsilon_spent": float(eps),
                        "client_id": client_id,
                    },
                )

            def evaluate(self, parameters, config):
                from model import set_model_parameters
                import torch.nn as nn
                set_model_parameters(model, parameters)
                model.eval()
                crit = nn.CrossEntropyLoss()
                loss, correct, total = 0.0, 0, 0
                with torch.no_grad():
                    for imgs, labels in val_loader:
                        imgs, labels = imgs.to(device), labels.to(device)
                        out = model(imgs)
                        loss += crit(out, labels).item()
                        _, pred = out.max(1)
                        total += labels.size(0)
                        correct += pred.eq(labels).sum().item()
                acc = correct / total
                return loss / len(val_loader), len(val_loader.dataset), {"accuracy": acc}

        return InlineClient()

    return client_fn


# ─────────────────────────────────────────────
# Blockchain-Aware Strategy Wrapper
# ─────────────────────────────────────────────

class IntegratedStrategy(fl.server.strategy.FedAvg):
    """
    FedAvg + per-round blockchain logging + malicious client detection.
    Wraps the base strategy from Phase 2's server.py.
    """

    def __init__(self, blockchain_logger, test_loader, num_rounds, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.logger       = blockchain_logger
        self.test_loader  = test_loader
        self.num_rounds   = num_rounds
        self.history      = []

        # Build a global model for server-side evaluation
        self.global_model = MedicalCNN(num_classes=10)
        self.device       = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.global_model.to(self.device)

    def aggregate_fit(self, server_round, results, failures):
        """Aggregate + log to blockchain every round."""
        if not results:
            return None, {}

        # ── Malicious client detection (z-score on gradient norms) ────────
        norms = []
        for _, fit_res in results:
            params = parameters_to_ndarrays(fit_res.parameters)
            flat   = np.concatenate([p.flatten() for p in params])
            norms.append(np.linalg.norm(flat))

        norms  = np.array(norms)
        z_scores = np.abs((norms - norms.mean()) / (norms.std() + 1e-8))
        clean  = [(c, r) for (c, r), z in zip(results, z_scores) if z <= 2.5]
        flagged = len(results) - len(clean)
        if flagged:
            print(f"  [Security] Flagged {flagged} client(s) with outlier norms")

        agg_params, agg_metrics = super().aggregate_fit(server_round, clean, failures)

        # ── Blockchain logging ────────────────────────────────────────────
        if agg_params is not None:
            params_list   = parameters_to_ndarrays(agg_params)
            weight_hash   = hash_numpy_weights(params_list)
            participant_accs = {
                r.metrics.get("client_id", i): r.metrics.get("train_accuracy", 0)
                for i, (_, r) in enumerate(results)
            }
            avg_acc = sum(participant_accs.values()) / max(len(participant_accs), 1)

            try:
                # Collect participant addresses if real blockchain is available
                deployment_path = __import__("pathlib").Path("deployment.json")
                if deployment_path.exists():
                    dep = json.loads(deployment_path.read_text())
                    participant_addrs = dep["hospitalAddresses"][:len(clean)]
                else:
                    participant_addrs = ["0x" + str(i) * 40 for i in range(len(clean))]

                tx = self.logger.log_round(
                    round_num=server_round,
                    weight_hash=weight_hash,
                    participant_addresses=participant_addrs,
                    accuracy=avg_acc,
                )
                print(f"  [Chain] Round {server_round} logged → {tx[:20]}...")
            except Exception as e:
                print(f"  [Chain] Logging skipped: {e}")

        return agg_params, agg_metrics

    def evaluate(self, server_round, parameters):
        """Server-side global evaluation on held-out test set."""
        from model import set_model_parameters
        import torch.nn as nn

        params_list = parameters_to_ndarrays(parameters)
        set_model_parameters(self.global_model, params_list)
        self.global_model.eval()

        crit = nn.CrossEntropyLoss()
        total_loss, correct, total = 0.0, 0, 0
        with torch.no_grad():
            for imgs, labels in self.test_loader:
                imgs, labels = imgs.to(self.device), labels.to(self.device)
                out = self.global_model(imgs)
                total_loss += crit(out, labels).item()
                _, pred = out.max(1)
                total += labels.size(0)
                correct += pred.eq(labels).sum().item()

        loss = total_loss / len(self.test_loader)
        acc  = correct / total

        record = {"round": server_round, "loss": round(loss, 4), "accuracy": round(acc, 4)}
        self.history.append(record)

        bar_len   = 20
        filled    = int(acc * bar_len)
        bar       = "█" * filled + "░" * (bar_len - filled)
        trend     = ""
        if len(self.history) > 1:
            delta = acc - self.history[-2]["accuracy"]
            trend = f" (+{delta:.3f})" if delta >= 0 else f" ({delta:.3f})"

        print(f"\n  Round {server_round:>2}/{self.num_rounds}  "
              f"[{bar}]  {100*acc:.1f}%{trend}  loss={loss:.4f}")

        # Save checkpoint every 5 rounds
        if server_round % 5 == 0 or server_round == self.num_rounds:
            path = f"global_model_round_{server_round}.pt"
            torch.save(self.global_model.state_dict(), path)
            print(f"  Checkpoint saved → {path}")

        return loss, {"accuracy": acc}


# ─────────────────────────────────────────────
# Main Orchestrator
# ─────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Federated Medical AI — Full Stack")
    parser.add_argument("--rounds",        type=int,   default=10)
    parser.add_argument("--num-clients",   type=int,   default=5)
    parser.add_argument("--use-dp",        action="store_true")
    parser.add_argument("--dp-epsilon",    type=float, default=10.0)
    parser.add_argument("--dp-noise",      type=float, default=1.1)
    parser.add_argument("--dp-clip",       type=float, default=1.0)
    parser.add_argument("--use-blockchain",action="store_true")
    parser.add_argument("--non-iid",       action="store_true")
    parser.add_argument("--plan-only",     action="store_true",
                        help="Show privacy plan and exit")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"

    print("=" * 58)
    print("  Decentralized Federated Learning — Medical AI")
    print(f"  Clients: {args.num_clients}  |  Rounds: {args.rounds}")
    print(f"  DP: {'ON (ε=' + str(args.dp_epsilon) + ')' if args.use_dp else 'OFF'}"
          f"  |  Blockchain: {'ON' if args.use_blockchain else 'OFF (mock)'}")
    print(f"  Data split: {'Non-IID' if args.non_iid else 'IID'}")
    print(f"  Device: {device.upper()}")
    print("=" * 58)

    # ── Privacy config ────────────────────────────────────────────────────
    dp_config = None
    if args.use_dp:
        dp_config = DPConfig(
            noise_multiplier=args.dp_noise,
            max_grad_norm=args.dp_clip,
            target_epsilon=args.dp_epsilon,
            target_delta=1e-5,
        )
        print("\n[Privacy] Running budget planner...")
        privacy_budget_planner(
            noise_multiplier=dp_config.noise_multiplier,
            max_grad_norm=dp_config.max_grad_norm,
            dataset_size=2400,   # approx per client (60k / 5 clients × 0.8 train)
            batch_size=32,
            target_epsilon=dp_config.target_epsilon,
        )
        if args.plan_only:
            return

    # ── Blockchain logger ─────────────────────────────────────────────────
    blockchain = get_logger(use_blockchain=args.use_blockchain)

    # ── Initial global model ──────────────────────────────────────────────
    init_model  = MedicalCNN(num_classes=10)
    init_params = ndarrays_to_parameters(get_model_parameters(init_model))

    # ── Test loader (held out — server only) ──────────────────────────────
    test_loader = get_test_dataloader()

    # ── Strategy ──────────────────────────────────────────────────────────
    strategy = IntegratedStrategy(
        blockchain_logger=blockchain,
        test_loader=test_loader,
        num_rounds=args.rounds,
        # FedAvg base params:
        fraction_fit=1.0,
        fraction_evaluate=1.0,
        min_fit_clients=max(2, args.num_clients - 1),
        min_evaluate_clients=max(2, args.num_clients - 1),
        min_available_clients=args.num_clients,
        initial_parameters=init_params,
        on_fit_config_fn=lambda rnd: {
            "server_round":  rnd,
            "local_epochs":  1 if rnd <= 3 else 2,
            "learning_rate": 0.001 if rnd <= 5 else 0.0005,
        },
    )

    # ── Client factory ────────────────────────────────────────────────────
    client_fn = make_client_fn(
        num_clients=args.num_clients,
        dp_config=dp_config,
        iid=not args.non_iid,
        device=device,
    )

    # ── Run simulation ────────────────────────────────────────────────────
    print(f"\nStarting simulation...\n")
    t0 = time.time()

    fl.simulation.start_simulation(
        client_fn=client_fn,
        num_clients=args.num_clients,
        config=fl.server.ServerConfig(num_rounds=args.rounds),
        strategy=strategy,
        client_resources={"num_cpus": 1, "num_gpus": 0.0},
    )

    elapsed = time.time() - t0

    # ── Final summary ─────────────────────────────────────────────────────
    print("\n" + "=" * 58)
    print("  Training Complete!")
    print(f"  Duration: {elapsed:.1f}s  ({elapsed/args.rounds:.1f}s/round)")

    if strategy.history:
        best = max(strategy.history, key=lambda x: x["accuracy"])
        final = strategy.history[-1]
        print(f"  Final accuracy:  {100*final['accuracy']:.2f}%")
        print(f"  Best accuracy:   {100*best['accuracy']:.2f}% (round {best['round']})")

    # ── Print blockchain audit trail ──────────────────────────────────────
    if args.use_blockchain or True:
        print()
        blockchain.print_audit_report()

    # ── Save training history to JSON ─────────────────────────────────────
    history_path = "training_history.json"
    with open(history_path, "w") as f:
        json.dump({
            "config": vars(args),
            "rounds": strategy.history,
            "duration_seconds": round(elapsed, 1),
        }, f, indent=2)
    print(f"\n  History saved → {history_path}")
    print("=" * 58)


if __name__ == "__main__":
    main()
