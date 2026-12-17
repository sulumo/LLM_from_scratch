import torch 
import torch.nn as nn


class LayerNorm(nn.Module):
    def __init__(self, emb_dim):
        super().__init__()
        self.eps = 1e-5  # Small constant added to variance for numerical stability.

        # Learnable parameters that allow the model to adjust the normalized values.
        self.scale = nn.Parameter(torch.ones(emb_dim))   # Initially scales values by 1.
        self.shift = nn.Parameter(torch.zeros(emb_dim))  # Initially shifts values by 0.

    def forward(self, x):
        # Calculate the mean and variance across the embedding dimension
        # independently for each token.
        mean = x.mean(dim=-1, keepdim=True)
        var = x.var(dim=-1, keepdim=True, unbiased=False)

        # Normalize each token's embedding so that it has approximately
        # zero mean and unit variance.
        norm_x = (x - mean) / torch.sqrt(var + self.eps)

        # Apply learnable scaling and shifting to the normalized values.
        # These parameters let the model adjust the normalized representation
        # rather than being restricted to zero mean and unit variance.
        return self.scale * norm_x + self.shift
