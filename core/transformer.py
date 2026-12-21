
import torch
import torch.nn as nn

from .GELU import GELU
from .layer_norm import LayerNorm
from .feedforward import FeedForward
from attention.multi_attn import MultiHeadAttention


class TransformerBlock(nn.Module):
    def __init__(self, cfg):
        super().__init__()

        self.att = MultiHeadAttention(
            d_in=cfg["emb_dim"],
            d_out=cfg["emb_dim"],
            context_length=cfg["context_length"],
            num_heads=cfg["n_heads"],
            dropout=cfg["drop_rate"],
            qkv_bias=cfg["qkv_bias"]
        )

        self.ff = FeedForward(cfg)  # Pass the configuration dictionary.

        self.norm1 = LayerNorm(cfg["emb_dim"])
        self.norm2 = LayerNorm(cfg["emb_dim"])

        # Dropout is applied to the outputs of both sublayers
        # before adding them to their respective residual connections.
        self.drop_shortcut = nn.Dropout(cfg["drop_rate"])

    def forward(self, x):

        # First sublayer: Multi-head self-attention
        shortcut = x  # Preserve the input for the residual connection.

        x = self.norm1(x)  # Normalize before attention (Pre-LN).
        x = self.att(x)    # Incorporate information from other tokens.
        x = self.drop_shortcut(x)

        # Add the original input to the attention output.
        x = x + shortcut

        # Second sublayer: Feed-forward network
        shortcut = x  # Preserve the output of the first residual connection.

        x = self.norm2(x)  # Normalize before the feed-forward network.
        x = self.ff(x)     # Apply nonlinear transformations independently
                           # to each token's representation.
        x = self.drop_shortcut(x)

        # Add the previous residual output to the feed-forward output.
        x = x + shortcut

        return x
