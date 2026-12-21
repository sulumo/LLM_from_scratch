import torch
import torch.nn as nn

from .GELU import GELU

class FeedForward(nn.Module):
    def __init__(self, cfg):
         super().__init__()

         self.layers = nn.Sequential(
              # Expand the embedding dimension from emb_dim to 4 * emb_dim.
              nn.Linear(cfg["emb_dim"], 4 * cfg["emb_dim"]),

              # Introduce nonlinearity after the expansion.
              GELU(),

              # Project the expanded representation back to the original
              # embedding dimension so it can be passed to subsequent layers.
              nn.Linear(4 * cfg["emb_dim"], cfg["emb_dim"]),
         )

    def forward(self, x):
         # Apply the linear transformation, GELU activation, and projection
         # in sequence. The output has the same shape as the input.
         return self.layers(x)
