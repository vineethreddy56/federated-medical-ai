"""
utils/data_utils.py — Dataset Partitioning
============================================
In real federated learning, each hospital has its OWN data that never moves.
Here we simulate that by splitting MNIST into non-overlapping partitions.

Two split strategies:
  - IID (independent and identically distributed): random shuffle, equal split
    → Easy case: all clients see similar data distributions
  - Non-IID: each client gets only 2-3 digit classes
    → Hard case: real hospitals specialize (e.g. one sees only chest scans,
      another only brain scans). Non-IID is much closer to reality.
"""

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset, random_split
from torchvision import datasets, transforms
from typing import List, Tuple


# Standard normalization for MNIST (mean=0.1307, std=0.3081 from dataset stats)
MNIST_TRANSFORM = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,))
])


def load_mnist(data_dir: str = "./data") -> Tuple:
    """Download and load MNIST train/test sets."""
    trainset = datasets.MNIST(
        root=data_dir, train=True, download=True, transform=MNIST_TRANSFORM
    )
    testset = datasets.MNIST(
        root=data_dir, train=False, download=True, transform=MNIST_TRANSFORM
    )
    return trainset, testset


def partition_iid(dataset, num_clients: int) -> List[Subset]:
    """
    IID Partition: randomly split dataset into equal-sized chunks.

    Like shuffling a deck of cards and dealing equal hands to each player.
    Each client ends up with a representative sample of all classes.
    """
    total = len(dataset)
    per_client = total // num_clients
    sizes = [per_client] * num_clients

    # Give remaining samples to the last client
    sizes[-1] += total - sum(sizes)

    subsets = random_split(dataset, sizes, generator=torch.Generator().manual_seed(42))
    return subsets


def partition_non_iid(dataset, num_clients: int, classes_per_client: int = 2) -> List[Subset]:
    """
    Non-IID Partition: each client gets data from only a few classes.

    This mimics real hospitals that specialize in certain conditions.
    For example:
      Hospital A: digits 0, 1  (perhaps: Normal, Pneumonia)
      Hospital B: digits 2, 3
      Hospital C: digits 4, 5
      etc.

    Non-IID makes federated learning HARDER and more realistic.
    The global model must generalize despite skewed local distributions.
    """
    targets = np.array(dataset.targets)
    num_classes = len(np.unique(targets))

    # Assign classes to each client in round-robin fashion
    class_assignments = {}
    for client_id in range(num_clients):
        assigned = [
            (client_id * classes_per_client + i) % num_classes
            for i in range(classes_per_client)
        ]
        class_assignments[client_id] = assigned

    # Build index lists for each client
    client_indices = []
    for client_id in range(num_clients):
        assigned_classes = class_assignments[client_id]
        indices = np.where(np.isin(targets, assigned_classes))[0].tolist()

        # Shuffle so training order is random
        np.random.shuffle(indices)
        client_indices.append(indices)

    subsets = [Subset(dataset, idxs) for idxs in client_indices]

    print(f"\nNon-IID partition summary:")
    for cid, (subset, classes) in enumerate(zip(subsets, class_assignments.values())):
        print(f"  Hospital {cid}: classes {classes}, samples: {len(subset)}")

    return subsets


def get_client_dataloader(
    client_id: int,
    num_clients: int = 5,
    batch_size: int = 32,
    iid: bool = True,
    data_dir: str = "./data"
) -> Tuple[DataLoader, DataLoader]:
    """
    Get train and validation DataLoaders for a specific client (hospital).

    This is called by each client process to get its local data.
    In real deployment, each hospital would only call this for client_id=0
    because they only have their own data.

    Args:
        client_id: which hospital (0 to num_clients-1)
        num_clients: total number of hospitals
        batch_size: samples per training step
        iid: True for random split, False for class-based split
        data_dir: where to cache the dataset

    Returns:
        (train_loader, val_loader) for the specified client
    """
    trainset, _ = load_mnist(data_dir)

    # Partition based on strategy
    if iid:
        client_subsets = partition_iid(trainset, num_clients)
    else:
        client_subsets = partition_non_iid(trainset, num_clients)

    client_data = client_subsets[client_id]

    # Split client's data into 80% train, 20% validation
    val_size = max(1, int(0.2 * len(client_data)))
    train_size = len(client_data) - val_size
    train_data, val_data = random_split(
        client_data,
        [train_size, val_size],
        generator=torch.Generator().manual_seed(42 + client_id)
    )

    train_loader = DataLoader(
        train_data,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0  # Keep 0 for compatibility across platforms
    )
    val_loader = DataLoader(
        val_data,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0
    )

    return train_loader, val_loader


def get_test_dataloader(batch_size: int = 64, data_dir: str = "./data") -> DataLoader:
    """
    Global test set used by the SERVER to evaluate the aggregated model.
    No client has access to this — it's held out for honest evaluation.
    """
    _, testset = load_mnist(data_dir)
    return DataLoader(testset, batch_size=batch_size, shuffle=False, num_workers=0)


# Quick test
if __name__ == "__main__":
    print("Testing IID partition...")
    train_loader, val_loader = get_client_dataloader(client_id=0, num_clients=5, iid=True)
    print(f"  Client 0 — Train batches: {len(train_loader)}, Val batches: {len(val_loader)}")

    print("\nTesting Non-IID partition...")
    train_loader, val_loader = get_client_dataloader(client_id=0, num_clients=5, iid=False)
    print(f"  Client 0 — Train batches: {len(train_loader)}, Val batches: {len(val_loader)}")

    test_loader = get_test_dataloader()
    print(f"\nGlobal test set — batches: {len(test_loader)}")
