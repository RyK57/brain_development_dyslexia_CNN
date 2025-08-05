import torch
import torch.nn as nn
import torch.nn.functional as F

class AnatFHDBinary(nn.Module):
    def __init__(self, dropout_rate: float = 0.2):
        super().__init__()
        self.dropout_rate = dropout_rate

        self.conv1 = nn.Conv3d(1, 16, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm3d(16)
        self.pool1 = nn.MaxPool3d(2)  # (128 -> 64)

        self.conv2 = nn.Conv3d(16, 32, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm3d(32)
        self.pool2 = nn.MaxPool3d(2)  # (64 -> 32)

        self.conv3 = nn.Conv3d(32, 64, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm3d(64)
        self.pool3 = nn.MaxPool3d(2)  # (32 -> 16)

        self.conv4 = nn.Conv3d(64, 128, kernel_size=3, padding=1)
        self.bn4 = nn.BatchNorm3d(128)
        self.pool4 = nn.MaxPool3d(2)  # (16 -> 8)

        self.dropout = nn.Dropout3d(self.dropout_rate)
        self.global_pool = nn.AdaptiveAvgPool3d((1, 1, 1))

        self.classifier = nn.Sequential(
            nn.Linear(128, 32),
            nn.ReLU(inplace=True),
            nn.Dropout(self.dropout_rate),
            nn.Linear(32, 1)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pool1(F.relu(self.bn1(self.conv1(x))))
        x = self.pool2(F.relu(self.bn2(self.conv2(x))))
        x = self.pool3(F.relu(self.bn3(self.conv3(x))))
        x = self.pool4(F.relu(self.bn4(self.conv4(x))))
        x = self.dropout(x)
        x = self.global_pool(x)
        x = torch.flatten(x, 1) 
        x = self.classifier(x)
        return x

if __name__ == "__main__":
    model = AnatFHDBinary(dropout_rate=0.3)
    print(model)
    dummy = torch.randn(2, 1, 128, 128, 128)
    out = model(dummy)
    print("Output shape:", out.shape)
