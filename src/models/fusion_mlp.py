import torch.nn as nn


class FusionMLP(nn.Module):
    """
    Single-frame baseline for the ablation study: classifies the fused
    Eye+Mouth feature of the LAST frame in a window, with no temporal memory.
    """
    def __init__(self, input_dim=2560, hidden_dim=128, num_classes=2, dropout=0.3):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(p=dropout),
            nn.Linear(hidden_dim, num_classes)
        )

    def forward(self, x):
        """x: (batch_size, sequence_length, input_dim) -> logits (batch_size, num_classes)"""
        return self.fc(x[:, -1, :])
