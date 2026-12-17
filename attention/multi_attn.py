
import torch
import torch.nn as nn


class MultiHeadAttention(nn.Module):

    def __init__(self, d_in, d_out, context_length, dropout,
                 num_heads, qkv_bias=False):
        super().__init__()

        # Ensure the output dimension can be divided equally among heads.
        assert (d_out % num_heads == 0), \
            "d_out must be divisible by num_heads"

        self.d_out = d_out
        self.num_heads = num_heads

        # Determine the number of features assigned to each attention head.
        #
        # For example, if d_out = 12 and num_heads = 3:
        # head_dim = 12 / 3 = 4
        #
        # Each head will therefore produce a 4-dimensional context vector.

        self.head_dim = d_out // num_heads


        # Learnable projections for generating Query, Key, and Value.
        #
        # Each projection produces d_out features, which will subsequently
        # be divided among the individual attention heads.

        self.W_query = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_key = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_value = nn.Linear(d_in, d_out, bias=qkv_bias)


        # Output projection applied after concatenating all attention heads.
        #
        # It learns to combine information from the different heads
        # through an additional linear transformation.
        #
        # Input dimension:  d_out
        # Output dimension: d_out

        self.out_proj = nn.Linear(d_out, d_out)


        # Dropout applied to the attention weights.

        self.dropout = nn.Dropout(dropout)


        # Upper-triangular causal mask for preventing access to future tokens.

        self.register_buffer(
            "mask",
            torch.triu(
                torch.ones(context_length, context_length),
                diagonal=1
            )
        )


    def forward(self, x):

        # Extract input dimensions.
        # x shape: (batch_size, num_tokens, d_in)

        b, num_tokens, d_in = x.shape


        # Generate Query, Key, and Value representations.

        keys = self.W_key(x)
        queries = self.W_query(x)
        values = self.W_value(x)


        # Separate the projected features into individual attention heads.
        #
        # Initially, each projection has shape:
        # (b, num_tokens, d_out)
        #
        # We divide the last dimension into:
        # (num_heads, head_dim)
        #
        # Resulting shape:
        # (b, num_tokens, num_heads, head_dim)
        #
        # Each head now has its own portion of the projected representation.

        keys = keys.view(
            b, num_tokens, self.num_heads, self.head_dim
        )
        values = values.view(
            b, num_tokens, self.num_heads, self.head_dim
        )
        queries = queries.view(
            b, num_tokens, self.num_heads, self.head_dim
        )


        # Rearrange dimensions so that the attention heads come before
        # the sequence length.
        #
        # Before: (b, num_tokens, num_heads, head_dim)
        # After:  (b, num_heads, num_tokens, head_dim)
        #
        # This allows the subsequent matrix multiplication to calculate
        # attention independently for each head.

        keys = keys.transpose(1, 2)
        queries = queries.transpose(1, 2)
        values = values.transpose(1, 2)


        # Calculate attention scores independently for each head.

        attn_scores = queries @ keys.transpose(2, 3)


        # Apply the causal mask to prevent attention to future tokens.

        mask_bool = self.mask.bool()[:num_tokens, :num_tokens]

        attn_scores.masked_fill_(mask_bool, -torch.inf)


        # Scale attention scores and convert them into attention weights.

        attn_weights = torch.softmax(
            attn_scores / keys.shape[-1]**0.5,
            dim=-1
        )

        attn_weights = self.dropout(attn_weights)


        # Calculate context vectors for all attention heads.
        #
        # Before transpose:
        # (b, num_heads, num_tokens, head_dim)
        #
        # After transpose:
        # (b, num_tokens, num_heads, head_dim)
        #
        # Moving num_tokens before num_heads places the individual
        # head representations next to each other for concatenation.

        context_vec = (attn_weights @ values).transpose(1, 2)


        # Make the tensor contiguous in memory before reshaping.
        #
        # transpose() changes the dimension order but generally does not
        # rearrange the underlying memory layout.
        #
        # contiguous() creates a compatible memory layout for the new
        # dimension order, allowing us to safely use view().
        #
        # Flatten the num_heads and head_dim dimensions into one dimension,
        # effectively concatenating the outputs of all attention heads.
        #
        # Before: (b, num_tokens, num_heads, head_dim)
        # After:  (b, num_tokens, d_out)
        #
        # Since num_heads * head_dim = d_out, the original output
        # feature dimension is restored.

        context_vec = context_vec.contiguous().view(
            b, num_tokens, self.d_out
        )


        # Apply the output projection to the concatenated context vectors.
        #
        # This learnable linear layer allows information from different
        # attention heads to be combined through a shared transformation.
        #
        # The output shape remains:
        # (b, num_tokens, d_out)

        context_vec = self.out_proj(context_vec)


        return context_vec
