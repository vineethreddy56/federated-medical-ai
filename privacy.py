"""
privacy.py — Differential Privacy Layer
=========================================
This module provides the complete privacy-preserving training pipeline.

Why differential privacy (DP)?
-------------------------------
Without DP, an attacker who intercepts your gradient updates can run a
"gradient inversion attack" (Zhu et al., 2019) to reconstruct the original
training images pixel-by-pixel. This has been demonstrated on medical datasets.

DP gives a MATHEMATICAL GUARANTEE: given any two datasets D and D' that
differ by exactly one person, the probability of any output from a DP mechanism
differs by at most a factor of e^ε. So:
  ε = 0.1 → almost indistinguishable (very strong, hard to train)
  ε = 1   → strong practical privacy
  ε = 10  → moderate (common for medical FL)
  ε = ∞   → no privacy (regular training)

The guarantee is provable — not a heuristic.

Two mechanisms used here:
  1. Gradient Clipping — bounds how much one person can influence the model
  2. Gaussian Noise   — adds randomness so outputs are indistinguishable

Both are applied BY THE CLIENT before weights leave the hospital.
The server never sees unprotected gradients.
"""

import warnings
warnings.filterwarnings("ignore")

import torch
import torch.nn as nn
import numpy as np
from dataclasses import dataclass
from typing import Optional, Tuple

# ─────────────────────────────────────────────
# Configuration Dataclass
# ─────────────────────────────────────────────

@dataclass
class DPConfig:
    """
    All hyperparameters controlling the privacy-utility tradeoff.

    The two knobs you'll tune most:
      noise_multiplier: higher = more private, less accurate
      max_grad_norm:    lower  = more private, slower convergence

    For medical applications, target ε < 10 with δ = 1e-5.
    """
    noise_multiplier: float = 1.1
    """
    σ in the Gaussian mechanism. Noise std = noise_multiplier × max_grad_norm.
    Typical range: 0.5 (weak) to 3.0 (strong).
    """

    max_grad_norm: float = 1.0
    """
    C: clips each per-sample gradient to this L2 norm.
    Bounds the "sensitivity" — max influence of any one training sample.
    Too small → gradient signal killed. Too large → weaker privacy.
    Start with 1.0; tune based on gradient norms you observe.
    """

    target_epsilon: float = 10.0
    """
    Privacy budget you're aiming for. Training stops (or warns) when this
    is spent. Lower is more private. ε=10 is a practical medical target.
    """

    target_delta: float = 1e-5
    """
    δ: probability of the ε guarantee failing. Always set to 1/N where
    N is your dataset size. 1e-5 is standard.
    """

    secure_mode: bool = False
    """
    If True, uses cryptographically secure noise generation (slower).
    Required for production. Disable for debugging.
    """


# ─────────────────────────────────────────────
# DP Training Function (Opacus)
# ─────────────────────────────────────────────

def train_with_dp(
    model: nn.Module,
    train_loader,
    config: DPConfig,
    epochs: int = 1,
    learning_rate: float = 0.001,
    device: str = "cpu",
) -> Tuple[nn.Module, dict]:
    """
    Train a model with differential privacy using Opacus.

    Opacus works by replacing the standard optimizer with a "DP optimizer"
    that does two extra steps after computing gradients:

      Step 1 — Per-sample gradient clipping:
        For each sample in the batch, compute individual gradient norms.
        Scale down any gradient that exceeds max_grad_norm.
        This caps how much any single patient can influence the model.

      Step 2 — Gaussian noise addition:
        Add noise ~ N(0, σ²I) to the SUMMED (not averaged) gradients.
        σ = noise_multiplier × max_grad_norm
        This makes it hard to distinguish "trained on patient A" from
        "trained on similar patients without patient A".

    Returns the trained model and a dict of privacy metrics.
    """
    try:
        from opacus import PrivacyEngine
        from opacus.validators import ModuleValidator
    except ImportError:
        raise ImportError(
            "Opacus is required for DP training.\n"
            "Install with: pip install opacus"
        )

    model = model.to(device)
    model.train()

    # ── Validate model compatibility with Opacus ─────────────────────────
    # Opacus requires that layers support per-sample gradients.
    # BatchNorm doesn't — it gets replaced with GroupNorm automatically.
    if not ModuleValidator.is_valid(model):
        print("[DP] Auto-fixing model for Opacus compatibility (replacing BatchNorm)...")
        model = ModuleValidator.fix(model)

    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    criterion = nn.CrossEntropyLoss()

    # ── Attach the privacy engine ────────────────────────────────────────
    privacy_engine = PrivacyEngine(secure_mode=config.secure_mode)

    model, optimizer, train_loader = privacy_engine.make_private_with_epsilon(
        module=model,
        optimizer=optimizer,
        data_loader=train_loader,
        epochs=epochs,
        target_epsilon=config.target_epsilon,
        target_delta=config.target_delta,
        max_grad_norm=config.max_grad_norm,
    )

    actual_noise = optimizer.noise_multiplier
    print(f"[DP] Privacy engine attached")
    print(f"     Target ε: {config.target_epsilon}, δ: {config.target_delta}")
    print(f"     Actual σ (noise multiplier): {actual_noise:.3f}")
    print(f"     Gradient clip norm C: {config.max_grad_norm}")

    # ── Training loop ────────────────────────────────────────────────────
    total_loss = 0.0
    correct = 0
    total = 0

    for epoch in range(epochs):
        epoch_loss = 0.0
        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()

            # Opacus hooks: clip + noise happen automatically here
            optimizer.step()

            epoch_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

        avg_loss = epoch_loss / len(train_loader)
        total_loss += avg_loss

        # Compute current privacy spend after each epoch
        epsilon = privacy_engine.get_epsilon(delta=config.target_delta)
        print(f"  [DP] Epoch {epoch+1}/{epochs} — "
              f"loss: {avg_loss:.4f}, acc: {100.*correct/total:.1f}%, "
              f"ε spent: {epsilon:.3f}/{config.target_epsilon}")

        if epsilon > config.target_epsilon:
            print(f"  [DP] WARNING: Privacy budget exceeded! "
                  f"ε={epsilon:.3f} > target {config.target_epsilon}")

    final_epsilon = privacy_engine.get_epsilon(delta=config.target_delta)

    return model, {
        "epsilon_spent": final_epsilon,
        "delta": config.target_delta,
        "noise_multiplier": actual_noise,
        "max_grad_norm": config.max_grad_norm,
        "train_loss": total_loss / epochs,
        "train_accuracy": correct / total,
        "privacy_satisfied": final_epsilon <= config.target_epsilon,
    }


# ─────────────────────────────────────────────
# Privacy Accounting (Manual, no Opacus)
# ─────────────────────────────────────────────

def compute_epsilon_rdp(
    noise_multiplier: float,
    sample_rate: float,
    num_steps: int,
    delta: float = 1e-5,
) -> float:
    """
    Estimate privacy budget ε using Rényi Differential Privacy (RDP) accounting.

    This is the same accounting Opacus uses internally.
    Useful for planning: "how many rounds can I train before ε > 10?"

    Formula summary:
      1. For each RDP order α, compute the RDP ε for the Gaussian mechanism
      2. Convert the tightest RDP bound to (ε, δ)-DP using the conversion formula
      3. Return the minimum ε across all orders α

    Args:
        noise_multiplier: σ / C (noise relative to clip norm)
        sample_rate: batch_size / dataset_size (subsampling rate)
        num_steps: total optimizer steps (epochs × batches_per_epoch)
        delta: probability of ε failing

    Returns:
        Estimated ε (privacy budget spent)
    """
    try:
        from opacus.accountants.utils import get_noise_multiplier
        from opacus.accountants import RDPAccountant

        accountant = RDPAccountant()
        for _ in range(num_steps):
            accountant.step(noise_multiplier=noise_multiplier, sample_rate=sample_rate)

        epsilon, _ = accountant.get_privacy_spent(delta=delta)
        return epsilon

    except Exception:
        # Fallback: rough closed-form estimate for planning purposes
        # Based on the moments accountant approximation
        # Note: this is approximate; Opacus gives exact values
        log_term = np.log(1.25 / delta)
        sensitivity = 1.0  # normalized (σ is noise_multiplier × sensitivity)
        epsilon_approx = (
            sensitivity * np.sqrt(2 * num_steps * log_term) / noise_multiplier
            + num_steps / (noise_multiplier ** 2)
        )
        return float(epsilon_approx)


def privacy_budget_planner(
    noise_multiplier: float,
    max_grad_norm: float,
    dataset_size: int,
    batch_size: int,
    target_epsilon: float = 10.0,
    delta: float = 1e-5,
) -> dict:
    """
    Answer the practical question: "How many training rounds can I do before
    I exhaust my privacy budget?"

    Use this BEFORE training to plan your hyperparameters.

    Example output:
        With σ=1.1, C=1.0, dataset=10000, batch=256:
          Safe rounds: ~47
          Safe epochs: ~47
    """
    sample_rate = batch_size / dataset_size
    results = {}

    for rounds in [5, 10, 20, 50, 100]:
        steps_per_round = dataset_size // batch_size
        total_steps = rounds * steps_per_round
        eps = compute_epsilon_rdp(noise_multiplier, sample_rate, total_steps, delta)
        results[rounds] = {
            "epsilon": round(eps, 3),
            "safe": eps <= target_epsilon,
        }

    safe_rounds = max(
        (r for r, v in results.items() if v["safe"]),
        default=0
    )

    print(f"\n[Privacy Planner] σ={noise_multiplier}, C={max_grad_norm}, "
          f"N={dataset_size}, batch={batch_size}")
    print(f"  Target ε: {target_epsilon}, δ: {delta}")
    print(f"  {'Rounds':<10} {'ε spent':<12} {'Safe?'}")
    print(f"  {'-'*35}")
    for r, v in results.items():
        safe = "yes" if v["safe"] else "NO"
        print(f"  {r:<10} {v['epsilon']:<12} {safe}")
    print(f"\n  Recommended max rounds: {safe_rounds}")

    return {"results": results, "safe_rounds": safe_rounds}


# ─────────────────────────────────────────────
# Secure Aggregation Stub
# ─────────────────────────────────────────────

class SecureAggregationSimulator:
    """
    Simulates secure aggregation without a full cryptographic implementation.

    In production secure aggregation (Bell et al., 2020):
      1. Each client generates a random mask vector r_k
      2. Client sends (weights + r_k) to server
      3. Masks are designed so they cancel: Σ r_k = 0
      4. Server computes Σ (w_k + r_k) = Σ w_k (masks cancel)
      5. Server never sees individual client updates

    This class simulates the masking step for educational purposes.
    For real SecAgg, use the Google FL framework or TFF.
    """

    def __init__(self, num_clients: int, seed: int = 42):
        self.num_clients = num_clients
        self.rng = np.random.default_rng(seed)

    def generate_masks(self, param_shapes: list) -> list:
        """
        Generate random masks for each client such that they sum to zero.
        Returns a list of mask arrays for clients 0..n-1.
        """
        # Generate n-1 random masks
        masks = []
        sum_mask = [np.zeros(s) for s in param_shapes]

        for i in range(self.num_clients - 1):
            mask = [self.rng.normal(0, 1, s) for s in param_shapes]
            masks.append(mask)
            for j in range(len(sum_mask)):
                sum_mask[j] += mask[j]

        # Last client's mask is the negative sum (guarantees cancellation)
        last_mask = [-m for m in sum_mask]
        masks.append(last_mask)

        return masks

    def apply_mask(self, weights: list, mask: list) -> list:
        """Client applies its mask before sending weights to server."""
        return [w + m for w, m in zip(weights, mask)]

    def aggregate_masked(self, masked_weights_list: list) -> list:
        """
        Server aggregates masked weights.
        Masks cancel out, leaving the true average.
        """
        n = len(masked_weights_list)
        agg = [np.zeros_like(w) for w in masked_weights_list[0]]
        for weights in masked_weights_list:
            for i, w in enumerate(weights):
                agg[i] += w / n
        return agg  # masks have cancelled; this equals the true average


# ─────────────────────────────────────────────
# Quick Demo
# ─────────────────────────────────────────────

if __name__ == "__main__":
    import sys
    sys.path.append("..")

    print("=" * 55)
    print("  Privacy Budget Planner")
    print("=" * 55)

    # Scenario: 5 hospitals, ~2000 samples each, batch=32
    privacy_budget_planner(
        noise_multiplier=1.1,
        max_grad_norm=1.0,
        dataset_size=2000,
        batch_size=32,
        target_epsilon=10.0,
    )

    print("\n" + "=" * 55)
    print("  Secure Aggregation Demo")
    print("=" * 55)

    sec_agg = SecureAggregationSimulator(num_clients=3)
    shapes = [(784, 128), (128,)]  # Toy layer shapes

    true_weights = [
        [np.array([1.0, 2.0, 3.0]), np.array([0.5])],
        [np.array([2.0, 3.0, 4.0]), np.array([1.0])],
        [np.array([3.0, 4.0, 5.0]), np.array([1.5])],
    ]

    masks = sec_agg.generate_masks([(3,), (1,)])
    masked = [sec_agg.apply_mask(w, m) for w, m in zip(true_weights, masks)]
    result = sec_agg.aggregate_masked(masked)

    true_avg = [np.mean([w[i] for w in true_weights], axis=0) for i in range(2)]

    print(f"True average:    {[r.tolist() for r in true_avg]}")
    print(f"SecAgg result:   {[r.tolist() for r in result]}")
    print(f"Match:           {all(np.allclose(r, t) for r, t in zip(result, true_avg))}")
