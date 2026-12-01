import torch
import torch.nn as nn

class CNN_GRU(nn.Module):
    """
    GRU Temporal Sequence Model.
    Receives fused [Eye Features (1280) + Mouth Features (1280)] sequence tensor of shape (B, T, 2560).
    """
    def __init__(self, input_dim=2560, hidden_dim=256, num_layers=2, num_classes=2, dropout=0.3):
        super(CNN_GRU, self).__init__()
        
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        
        self.gru = nn.GRU(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=False
        )
        
        self.fc = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(hidden_dim, 128),
            nn.ReLU(),
            nn.Dropout(p=dropout),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        """
        Args:
            x: Tensor of shape (batch_size, sequence_length, 2560)
        Returns:
            logits: Tensor of shape (batch_size, num_classes)
        """
        # GRU output shape: (batch_size, sequence_length, hidden_dim)
        gru_out, _ = self.gru(x)
        
        # Take final time-step hidden representation out[:, -1, :]
        last_step = gru_out[:, -1, :]
        
        logits = self.fc(last_step)
        return logits
