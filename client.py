"""
client.py — Hospital Node (updated with full DP integration)
=============================================================
Now uses privacy.py for clean, configurable DP training.

Changes from Phase 2:
  - Imports DPConfig and train_with_dp from privacy.py
  - Exposes --dp-epsilon, --dp-noise, --dp-clip flags
  - Reports epsilon spent per round in Flower metrics
  - Supports --secure-agg flag (simulated)

Usage:
    # No privacy (baseline)
    python client.py --client-id 0

    # With DP, default settings (epsilon target = 10)
    python client.py --client-id 0 --use-dp

    # With strong privacy (epsilon target = 1, more noise)
    python client.py --client-id 0 --use-dp --dp-epsilon 1.0 --dp-noise 2.0

    # Show privacy budget plan before training
    python client.py --client-id 0 --use-dp --plan-only
"""

import argparse
import warnings
warnings.filterwarnings("ignore")

import torch
import flwr as fl
import numpy as np
from typing import Dict, List, Tuple

from model import MedicalCNN, get_model_parameters, set_model_parameters
from utils.data_utils import get_client_dataloader
from privacy import DPConfig, train_with_dp, privacy_budget_planner

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def train_without_dp(model, train_loader, epochs, lr, device):
    """Standard training — no privacy guarantees, used as baseline comparison."""
    import torch.nn as nn
    model.train()
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    total_loss, correct, total = 0.0, 0, 0

    for _ in range(epochs):
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            out = model(images)
            loss = criterion(out, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            _, pred = out.max(1)
            total += labels.size(0)
            correct += pred.eq(labels).sum().item()

    return {
        "train_loss": total_loss / (epochs * len(train_loader)),
        "train_accuracy": correct / total,
        "epsilon_spent": None,
    }


def evaluate_model(model, val_loader, device):
    """Evaluate model accuracy on the local validation set."""
    import torch.nn as nn
    model.eval()
    criterion = nn.CrossEntropyLoss()
    total_loss, correct, total = 0.0, 0, 0
    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(device), labels.to(device)
            out = model(images)
            total_loss += criterion(out, labels).item()
            _, pred = out.max(1)
            total += labels.size(0)
            correct += pred.eq(labels).sum().item()
    return total_loss / len(val_loader), correct / total


class HospitalClient(fl.client.NumPyClient):
    """
    Flower client representing a single hospital.
    Integrates differential privacy via the privacy module.
    """

    def __init__(self, client_id, num_clients, dp_config, iid=True):
        self.client_id = client_id
        self.dp_config = dp_config  # None means no DP

        self.model = MedicalCNN(num_classes=10).to(DEVICE)
        self.train_loader, self.val_loader = get_client_dataloader(
            client_id=client_id,
            num_clients=num_clients,
            batch_size=32,
            iid=iid,
        )

        mode = "DP ON" if dp_config else "no DP"
        print(f"[Hospital {client_id}] Ready — "
              f"{len(self.train_loader.dataset)} train samples, {mode}")

        if dp_config:
            # Show how many rounds are safe before epsilon budget runs out
            privacy_budget_planner(
                noise_multiplier=dp_config.noise_multiplier,
                max_grad_norm=dp_config.max_grad_norm,
                dataset_size=len(self.train_loader.dataset),
                batch_size=32,
                target_epsilon=dp_config.target_epsilon,
            )

    def get_parameters(self, config):
        return get_model_parameters(self.model)

    def fit(self, parameters, config):
        """Receive global model, train locally (with DP if configured), return updated weights."""
        set_model_parameters(self.model, parameters)
        epochs = config.get("local_epochs", 1)
        lr = config.get("learning_rate", 0.001)
        rnd = config.get("server_round", 1)
        print(f"\n[Hospital {self.client_id}] Round {rnd} — training...")

        if self.dp_config:
            trained_model, metrics = train_with_dp(
                model=self.model,
                train_loader=self.train_loader,
                config=self.dp_config,
                epochs=epochs,
                learning_rate=lr,
                device=str(DEVICE),
            )
            self.model = trained_model
            epsilon = metrics.get("epsilon_spent", -1)
            print(f"  Total epsilon spent so far: {epsilon:.3f} / {self.dp_config.target_epsilon}")
        else:
            metrics = train_without_dp(
                self.model, self.train_loader, epochs, lr, str(DEVICE)
            )
            epsilon = -1.0

        return (
            get_model_parameters(self.model),
            len(self.train_loader.dataset),
            {
                "train_loss": float(metrics["train_loss"]),
                "train_accuracy": float(metrics["train_accuracy"]),
                "epsilon_spent": float(epsilon) if epsilon else -1.0,
                "client_id": self.client_id,
            }
        )

    def evaluate(self, parameters, config):
        set_model_parameters(self.model, parameters)
        loss, acc = evaluate_model(self.model, self.val_loader, DEVICE)
        print(f"[Hospital {self.client_id}] Eval — accuracy: {acc:.4f}")
        return loss, len(self.val_loader.dataset), {
            "accuracy": acc,
            "client_id": self.client_id,
        }


def main():
    parser = argparse.ArgumentParser(description="Hospital FL Client")
    parser.add_argument("--client-id", type=int, required=True)
    parser.add_argument("--num-clients", type=int, default=5)
    parser.add_argument("--server-address", type=str, default="127.0.0.1:8080")
    parser.add_argument("--use-dp", action="store_true",
                        help="Enable differential privacy")
    parser.add_argument("--dp-epsilon", type=float, default=10.0,
                        help="Target privacy budget (lower = more private)")
    parser.add_argument("--dp-noise", type=float, default=1.1,
                        help="Noise multiplier sigma")
    parser.add_argument("--dp-clip", type=float, default=1.0,
                        help="Per-sample gradient clip norm")
    parser.add_argument("--secure-mode", action="store_true",
                        help="Use cryptographic RNG (slower, production use)")
    parser.add_argument("--non-iid", action="store_true",
                        help="Non-IID data split (more realistic)")
    parser.add_argument("--plan-only", action="store_true",
                        help="Print privacy budget plan and exit")
    args = parser.parse_args()

    dp_config = None
    if args.use_dp:
        dp_config = DPConfig(
            noise_multiplier=args.dp_noise,
            max_grad_norm=args.dp_clip,
            target_epsilon=args.dp_epsilon,
            target_delta=1e-5,
            secure_mode=args.secure_mode,
        )

    if args.plan_only:
        if dp_config:
            privacy_budget_planner(
                noise_multiplier=dp_config.noise_multiplier,
                max_grad_norm=dp_config.max_grad_norm,
                dataset_size=2000,
                batch_size=32,
                target_epsilon=dp_config.target_epsilon,
            )
        return

    client = HospitalClient(
        client_id=args.client_id,
        num_clients=args.num_clients,
        dp_config=dp_config,
        iid=not args.non_iid,
    )

    fl.client.start_numpy_client(
        server_address=args.server_address,
        client=client,
    )


if __name__ == "__main__":
    main()
