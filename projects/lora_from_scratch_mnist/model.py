"""A small MLP classifier for MNIST used to demonstrate LoRA."""
from __future__ import annotations

import torch.nn as nn


class MLP(nn.Module):
    """A deliberately over-sized MLP so LoRA adapters are a tiny fraction."""

    def __init__(self, in_features: int = 28 * 28, hidden1: int = 1000,
                 hidden2: int = 2000, num_classes: int = 10):
        super().__init__()
        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(in_features, hidden1)
        self.fc2 = nn.Linear(hidden1, hidden2)
        self.fc3 = nn.Linear(hidden2, num_classes)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.flatten(x)
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        return self.fc3(x)

    @property
    def linear_layers(self):
        return [self.fc1, self.fc2, self.fc3]
