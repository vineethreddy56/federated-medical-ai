"""
model.py — Shared CNN Architecture
===================================
This model is used by EVERY client (hospital) and the server.
All parties must agree on the same architecture so weights can be merged.

Think of it like a standardized form: every hospital fills in the same form,
and the aggregator averages the answers.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class MedicalCNN(nn.Module):
    """
    Lightweight CNN for image classification.

    Architecture:
        Conv1 (1→32 filters) → ReLU → MaxPool
        Conv2 (32→64 filters) → ReLU → MaxPool
        Dropout (regularization)
        FC1 (64*7*7 → 128) → ReLU
        FC2 (128 → 10 classes)

    For MNIST: input is (batch, 1, 28, 28), output is 10 class logits.
    For Chest X-ray: swap input channels to 3 and output to 2 (normal/pneumonia).
    """

    def __init__(self, num_classes: int = 10):
        super(MedicalCNN, self).__init__()

        # --- Convolutional Layers ---
        # Each conv layer learns spatial features (edges, textures, patterns)
        self.conv1 = nn.Conv2d(
            in_channels=1,   # grayscale images (use 3 for RGB X-rays)
            out_channels=32, # 32 different feature detectors
            kernel_size=3,   # 3x3 sliding window
            padding=1        # keep spatial dimensions intact
        )
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)

        # MaxPool reduces spatial size by 2x (28→14→7)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        # Dropout randomly zeros 25% of neurons during training
        # Prevents overfitting — important when local data is small
        self.dropout = nn.Dropout(p=0.25)

        # --- Fully Connected Layers ---
        # After 2 pooling ops: 28 → 14 → 7, so feature map is 64 * 7 * 7
        self.fc1 = nn.Linear(64 * 7 * 7, 128)
        self.fc2 = nn.Linear(128, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass: input image → class probabilities."""
        # Block 1: Conv → ReLU → Pool
        x = self.pool(F.relu(self.conv1(x)))  # (B,32,28,28) → (B,32,14,14)

        # Block 2: Conv → ReLU → Pool
        x = self.pool(F.relu(self.conv2(x)))  # (B,64,14,14) → (B,64,7,7)

        # Flatten for fully-connected layers
        x = x.view(-1, 64 * 7 * 7)           # (B,64,7,7) → (B,3136)

        # Apply dropout then FC layers
        x = self.dropout(x)
        x = F.relu(self.fc1(x))               # (B,3136) → (B,128)
        x = self.fc2(x)                        # (B,128)  → (B,10)

        return x  # Raw logits — apply softmax for probabilities


def get_model_parameters(model: nn.Module) -> list:
    """
    Extract model weights as a list of numpy arrays.
    Flower uses this format to send/receive weights between client and server.
    """
    return [val.cpu().numpy() for _, val in model.state_dict().items()]


def set_model_parameters(model: nn.Module, parameters: list) -> nn.Module:
    """
    Load weights (received from server) back into the model.
    This is how clients receive the updated global model each round.
    """
    import numpy as np
    params_dict = zip(model.state_dict().keys(), parameters)
    state_dict = {k: torch.tensor(v) for k, v in params_dict}
    model.load_state_dict(state_dict, strict=True)
    return model


def count_parameters(model: nn.Module) -> int:
    """Count trainable parameters — useful for logging."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# Quick sanity check
if __name__ == "__main__":
    model = MedicalCNN(num_classes=10)
    dummy_input = torch.randn(4, 1, 28, 28)  # batch of 4 grayscale images
    output = model(dummy_input)

    print(f"Model architecture:\n{model}")
    print(f"\nInput shape:  {dummy_input.shape}")
    print(f"Output shape: {output.shape}")
    print(f"Total trainable parameters: {count_parameters(model):,}")
