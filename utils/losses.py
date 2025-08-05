import torch
import torch.nn as nn

class BinaryClassificationLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.bce_with_logits = nn.BCEWithLogitsLoss()

    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        targets = targets.float()
        loss = self.bce_with_logits(inputs, targets)
        return loss
