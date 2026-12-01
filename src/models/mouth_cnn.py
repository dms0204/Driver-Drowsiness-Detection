import torch
import torch.nn as nn
from torchvision.models import mobilenet_v2, MobileNet_V2_Weights

class MouthCNN(nn.Module):
    """
    Mouth State Classification Model based on MobileNetV2.
    Supports intermediate feature vector extraction for temporal sequence modeling.
    """
    def __init__(self, num_classes=2, pretrained=True):
        super(MouthCNN, self).__init__()
        
        weights = MobileNet_V2_Weights.DEFAULT if pretrained else None
        backbone = mobilenet_v2(weights=weights)
        
        # Extract features encoder
        self.features = backbone.features
        self.pooling = nn.AdaptiveAvgPool2d((1, 1))
        
        # Intermediate feature dimension is 1280
        self.feature_dim = 1280
        
        # Classification Head
        self.classifier = nn.Sequential(
            nn.Dropout(p=0.2),
            nn.Linear(self.feature_dim, num_classes)
        )

    def extract_features(self, x):
        """
        Extracts 1280-dimensional feature vector.
        Args:
            x: Tensor of shape (batch_size, 3, H, W)
        Returns:
            Tensor of shape (batch_size, 1280)
        """
        x = self.features(x)
        x = self.pooling(x)
        x = torch.flatten(x, 1)
        return x

    def forward(self, x):
        feat = self.extract_features(x)
        logits = self.classifier(feat)
        return logits
