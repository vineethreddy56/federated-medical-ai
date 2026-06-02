"""
synth_data.py — Realistic Synthetic Medical Dataset
=====================================================
Generates 28x28 grayscale images with 10 classes that are genuinely
hard to classify — shows realistic learning curves (55% -> 85-92%).

Difficulty sources:
  - Overlapping sinusoidal textures (similar frequencies between classes)
  - Random Gaussian blobs at varying positions
  - Per-sample brightness jitter + noise
  - Non-IID: each hospital gets only 2 classes

Why 100% before? The old dataset had perfectly distinct block positions —
a CNN memorised it in round 1. This version has real class overlap.

Switch to real MNIST anytime by changing the import in run_demo.py:
    from utils.data_utils import get_client_dataloader, get_test_dataloader
"""

import torch
import numpy as np
from torch.utils.data import TensorDataset, DataLoader, Subset, random_split
from typing import Tuple

# Each class: (num_blobs, texture_frequency, phase_offset)
# Pairs (0,1), (2,3), (4,5), (8,9) are intentionally similar → realistic confusion
CLASS_PROFILES = [
    (2, 1.5, 0.00),  # class 0
    (2, 1.5, 0.30),  # class 1 — nearly identical freq to 0
    (3, 2.0, 0.00),  # class 2
    (3, 2.0, 0.50),  # class 3 — nearly identical freq to 2
    (4, 2.5, 0.10),  # class 4
    (4, 2.5, 0.60),  # class 5 — nearly identical freq to 4
    (2, 3.0, 0.20),  # class 6
    (3, 3.0, 0.70),  # class 7
    (5, 1.8, 0.00),  # class 8
    (5, 1.8, 0.40),  # class 9 — nearly identical freq to 8
]


def _make_image(c: int, rng: np.random.Generator) -> np.ndarray:
    """Generate one realistic 28x28 image for class c."""
    img = np.zeros((28, 28), dtype=np.float32)
    n_blobs, freq, phase = CLASS_PROFILES[c]

    xs = np.linspace(0, 1, 28)
    ys = np.linspace(0, 1, 28)
    xx, yy = np.meshgrid(xs, ys)

    # Sinusoidal texture — class-specific but overlapping
    texture = (np.sin(2 * np.pi * freq * xx + phase) *
               np.cos(2 * np.pi * freq * yy + phase * 0.7))
    img += (texture * 0.4).astype(np.float32)

    # Random Gaussian blobs
    for _ in range(n_blobs):
        cx    = rng.uniform(0.15, 0.85)
        cy    = rng.uniform(0.15, 0.85)
        sigma = rng.uniform(0.08, 0.18)
        strength = rng.uniform(0.4, 0.9)
        blob = strength * np.exp(-((xx-cx)**2 + (yy-cy)**2) / (2*sigma**2))
        img += blob.astype(np.float32)

    # Brightness jitter (different hospital scanners)
    img += rng.uniform(-0.15, 0.15)

    # Gaussian noise — primary difficulty source
    img += rng.normal(0, rng.uniform(0.12, 0.25), img.shape).astype(np.float32)

    # Normalise to [0, 1]
    img = np.clip(img, 0, 1)
    mn, mx = img.min(), img.max()
    if mx > mn:
        img = (img - mn) / (mx - mn)
    return img


def make_synthetic_mnist(n_train: int = 5000, n_test: int = 1000, seed: int = 42):
    """
    Build train + test TensorDatasets with realistic class difficulty.

    Expected accuracy over 10 FL rounds:
      Round 1:  ~55-65%   Round 5:  ~78-84%   Round 10: ~85-92%
    """
    rng = np.random.default_rng(seed)

    def make_batch(n):
        labels = rng.integers(0, 10, size=n)
        imgs   = np.zeros((n, 1, 28, 28), dtype=np.float32)
        for i, c in enumerate(labels):
            imgs[i, 0] = _make_image(int(c), rng)
        return torch.tensor(imgs), torch.tensor(labels, dtype=torch.long)

    print("  Generating training images...", flush=True)
    X_tr, y_tr = make_batch(n_train)
    print("  Generating test images...", flush=True)
    X_te, y_te = make_batch(n_test)
    return TensorDataset(X_tr, y_tr), TensorDataset(X_te, y_te)


def get_client_dataloader_synth(
    client_id: int,
    num_clients: int = 5,
    batch_size: int = 32,
    iid: bool = True,
) -> Tuple[DataLoader, DataLoader]:
    """
    Get train/val DataLoaders for one hospital client.

    IID:     random balanced split  -> easier, all hospitals see all classes
    Non-IID: each hospital gets 2 classes only -> harder, realistic specialisation
    """
    train_ds, _ = make_synthetic_mnist()
    targets = np.array([train_ds[i][1].item() for i in range(len(train_ds))])

    if iid:
        n     = len(train_ds)
        per   = n // num_clients
        sizes = [per] * num_clients
        sizes[-1] += n - sum(sizes)
        subsets = random_split(
            train_ds, sizes,
            generator=torch.Generator().manual_seed(42)
        )
        client_data = subsets[client_id]
    else:
        # Non-IID: 2 classes per hospital (round-robin assignment)
        assigned = [(client_id * 2 + i) % 10 for i in range(2)]
        indices  = np.where(np.isin(targets, assigned))[0].tolist()
        np.random.default_rng(42 + client_id).shuffle(indices)
        client_data = Subset(train_ds, indices)

    val_sz   = max(1, int(0.2 * len(client_data)))
    train_sz = len(client_data) - val_sz
    train_d, val_d = random_split(
        client_data, [train_sz, val_sz],
        generator=torch.Generator().manual_seed(42 + client_id)
    )

    return (
        DataLoader(train_d, batch_size=batch_size, shuffle=True),
        DataLoader(val_d,   batch_size=batch_size, shuffle=False),
    )


def get_test_dataloader_synth(batch_size: int = 64) -> DataLoader:
    """Global test set — only the server uses this for unbiased evaluation."""
    _, test_ds = make_synthetic_mnist()
    return DataLoader(test_ds, batch_size=batch_size, shuffle=False)


if __name__ == "__main__":
    print("Testing dataset generation...")
    tr, va = get_client_dataloader_synth(0, num_clients=5, iid=True)
    te     = get_test_dataloader_synth()
    print(f"Client 0 — train: {len(tr.dataset)}, val: {len(va.dataset)}")
    print(f"Test set — {len(te.dataset)} samples")
    imgs, labels = next(iter(tr))
    print(f"Batch shape: {imgs.shape}")
    print(f"Sample labels: {labels[:10].tolist()}")
    print("Done — dataset looks good!")
