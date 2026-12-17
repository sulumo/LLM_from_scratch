import torch
import torch.nn as nn

class GELU(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        # Approximate the GELU activation function using tanh.
        # GELU provides a smooth, nonlinear transformation of the input,
        # allowing the network to learn more complex relationships.
        return 0.5 * x * (1 + torch.tanh(
            torch.sqrt(torch.tensor(2.0 / torch.pi)) *
            (x + 0.044715 * torch.pow(x, 3))
        ))