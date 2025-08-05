import torch
import torch.optim as optim

def get_adam_optimizer(model, learning_rate: float = 0.001, weight_decay: float = 1e-5):
    optimizer = optim.Adam(
        model.parameters(),
        lr=learning_rate,
        weight_decay=weight_decay
    )
    return optimizer
