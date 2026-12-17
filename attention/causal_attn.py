
import torch
import torch.nn as nn


class CausalAttention(nn.Module):

    def __init__(self, d_in, d_out, context_length, dropout, qkv_bias=False):
        super().__init__()

        self.d_out = d_out

        # Linear projections for generating Query, Key, and Value representations.
        self.W_query = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_key = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_value = nn.Linear(d_in, d_out, bias=qkv_bias)
        

        # Dropout randomly sets a proportion of attention weights to zero
        # during training to prevent the model from relying too heavily
        # on particular attention connections.
        #
        # dropout specifies the probability of dropping an attention weight.
        # For example, dropout=0.1 means approximately 10% of the weights
        # will be dropped during each training pass.
        #
        # PyTorch automatically scales the remaining weights to compensate
        # for the dropped values. **(1/(1-p))**
        #
        # Dropout is disabled automatically when the model is in evaluation
        # mode (.eval()).

        self.dropout = nn.Dropout(dropout)


        # Create an upper-triangular matrix that identifies future-token
        # positions that must be excluded from attention.
        #
        # torch.ones() initially creates a matrix containing only ones.
        #
        # torch.triu(..., diagonal=1) retains elements ABOVE the main diagonal
        # and sets all other elements to zero.
        #
        # For context_length = 6:
        #
        # [[0, 1, 1, 1, 1, 1],
        #  [0, 0, 1, 1, 1, 1],
        #  [0, 0, 0, 1, 1, 1],
        #  [0, 0, 0, 0, 1, 1],
        #  [0, 0, 0, 0, 0, 1],
        #  [0, 0, 0, 0, 0, 0]]
        #
        # A value of 1 indicates a future-token position that must be masked.
        # A value of 0 indicates a position that remains accessible.
        #
        # register_buffer() registers the mask as a non-trainable part
        # of the module.
        #
        # Unlike nn.Parameter, a buffer is not updated through backpropagation.
        # However, it is included in the model's state_dict and automatically
        # moves between devices alongside the model (e.g., CPU to GPU).
        #
        # This allows us to create the mask once during initialization
        # instead of recreating it during every forward pass.

        self.register_buffer(
            'mask',
            torch.triu(
                torch.ones(context_length, context_length),
                diagonal=1
            )
        )


    def forward(self, x):

        # Extract the dimensions of the input tensor.
        #
        # x shape: (batch_size, num_tokens, d_in)
        #
        # b:          Number of sequences processed simultaneously.
        # num_tokens: Number of tokens in each sequence.
        # d_in:       Number of features per input token.

        b, num_tokens, d_in = x.shape


        # Generate the Query, Key, and Value representations.
        #
        # Each tensor has shape: (b, num_tokens, d_out)

        keys = self.W_key(x)
        queries = self.W_query(x)
        values = self.W_value(x)


        # Compute attention scores for every query-key pair.
        #
        # transpose(1, 2) swaps the token and feature dimensions of keys,
        # while preserving the batch dimension.
        #
        # This is necessary because we want to calculate attention scores
        # independently for each sequence in the batch.
        #
        # queries:                  (b, num_tokens, d_out)
        # keys.transpose(1, 2):     (b, d_out, num_tokens)
        # attn_scores:              (b, num_tokens, num_tokens)

        attn_scores = queries @ keys.transpose(1, 2)


        # Apply the causal mask to prevent tokens from attending to future tokens.
        #
        # self.mask.bool() converts the mask from numerical values (0 and 1)
        # into Boolean values (False and True).
        #
        # [:num_tokens, :num_tokens] selects the portion of the mask
        # corresponding to the actual input sequence length.
        #
        # This is useful when the input sequence is shorter than the
        # context_length specified during initialization.
        #
        # masked_fill_() modifies attn_scores directly:
        # - True positions are replaced with negative infinity (-inf).
        # - False positions remain unchanged.
        #
        # Using -inf is important because:
        # exp(-inf) = 0
        #
        # Consequently, when softmax is applied, masked positions receive
        # exactly zero attention weight and cannot contribute to the
        # resulting context vectors.

        attn_scores.masked_fill_(
            self.mask.bool()[:num_tokens, :num_tokens],
            -torch.inf
        )


        # Scale the attention scores and apply softmax.
        #
        # Since future-token scores have already been replaced with -inf,
        # their corresponding attention weights become zero.
        #
        # dim=-1 applies softmax across the last dimension (columns),
        # normalizing the attention distribution independently for
        # each query token.
        #
        # Before dropout, each row sums to 1.

        attn_weights = torch.softmax(
            attn_scores / keys.shape[-1]**0.5,
            dim=-1
        )


        # Apply dropout to the normalized attention weights.
        #
        # During training, randomly selected attention weights are dropped.
        # This prevents the model from becoming overly dependent on specific
        # attention connections.
        #
        # Note that after dropout, each row does not necessarily sum to 1.
        # This is expected because dropout rescales the remaining weights.
        #
        # During evaluation, dropout is automatically disabled.

        attn_weights = self.dropout(attn_weights)


        # Compute the context vectors using the attention weights and
        # the Value representations.
        #
        # Because future-token positions have zero attention weights,
        # they cannot contribute information to the current token.
        #
        # Output shape: (b, num_tokens, d_out)

        context_vec = attn_weights @ values

        return context_vec
