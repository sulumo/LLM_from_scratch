
import torch
import torch.nn as nn



# SELF-ATTENTION WITH LEARNABLE QUERY, KEY, AND VALUE MATRICES

class SelfAttention(nn.Module):

    def __init__(self, d_in, d_out, qkv_bias=False):
        super().__init__()

        # Unlike simple attention, where the input embeddings themselves
        # are directly used to calculate attention scores and context vectors,
        # three learnable linear transformations are introduced.
        #
        # Each input embedding is projected into three separate representations:
        #
        # Query: Determines what information a token is looking for.
        # Key:   Determines how a token can be matched against other queries.
        # Value: Contains the information that will be aggregated to form
        #        the final context vector.
        #
        # d_in:  Original input embedding dimension.
        # d_out: Dimension of each projected Query, Key, and Value vector.
        #
        # The weights of these linear layers are randomly initialized
        # and subsequently learned during model training.
        #
        # qkv_bias determines whether the linear transformations include
        # learnable bias terms.

        self.W_query = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_key = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_value = nn.Linear(d_in, d_out, bias=qkv_bias)


    def forward(self, x):

        # x contains the input embeddings of all tokens.
        # Shape: (sequence_length, d_in)
        #
        # For our example: (6, 3)


        # STEP 1: PROJECT INPUT EMBEDDINGS INTO QUERY, KEY, AND VALUE
        #
        # Apply the three learnable linear transformations to the input.
        #
        # Unlike simple attention, where we directly compared input embeddings
        # with one another, we now compare their learned Query and Key
        # representations instead.
        #
        # This allows the model to learn which features are useful for
        # determining token relationships, rather than relying directly
        # on the original embedding dimensions.
        #
        # Each projection is applied independently to every input token.
        #
        # Original input: (6, 3)
        # Queries:        (6, 8)
        # Keys:           (6, 8)
        # Values:         (6, 8)

        keys = self.W_key(x)
        queries = self.W_query(x)
        values = self.W_value(x)


        # STEP 2: COMPUTE ATTENTION SCORES USING QUERIES AND KEYS
        #
        # Calculate the dot product between every query vector and
        # every key vector.
        #
        # This is conceptually similar to the attention score calculation
        # in previous implementation.
        #
        # However, instead of comparing the original input embeddings,
        # we now compare their learned Query and Key representations.
        #
        # queries:   (6, 8)
        # keys.T:    (8, 6)
        # Result:    (6, 6)
        #
        # Each row represents one query token, while each column
        # represents the key of a token being compared against it.

        attn_scores = queries @ keys.T


        # STEP 3: SCALE THE ATTENTION SCORES
        #
        # Divide the attention scores by the square root of the key
        # dimension (d_k).
        #
        # This is called scaled dot-product attention.
        #
        # As the dimensionality of the key vectors increases, their
        # dot products can become larger in magnitude.
        #
        # Large scores can cause softmax to produce very peaked
        # distributions, resulting in small gradients during training.
        #
        # Scaling helps keep the scores at a more suitable magnitude.
        #
        # keys.shape[-1] retrieves the dimension of each key vector.
        # In this example, d_k = 8.

        attn_weights = torch.softmax(
            attn_scores / keys.shape[-1]**0.5,
            dim=-1
        )


        # STEP 4: COMPUTE CONTEXT VECTORS USING THE VALUE REPRESENTATIONS
        #
        # Use the attention weights to calculate weighted combinations
        # of the Value vectors.
        #
        # Notice the difference from simple attention:
        # Previously, we multiplied attention weights directly by inputs.
        # Now, we multiply them by the projected Value representations.
        #
        # This separates two functions:
        # - Queries and Keys determine how information is selected.
        # - Values determine what information is actually aggregated.
        #
        # attn_weights: (6, 6)
        # values:       (6, 8)
        # context_vec:  (6, 8)

        context_vec = attn_weights @ values

        return context_vec


# TESTING THE SELF-ATTENTION IMPLEMENTATION

# Set random seed to make the randomly initialized weights reproducible.
torch.manual_seed(123)

# Initialize the self-attention layer.
#
# d_in  = 3: Each input token has 3 features.
# d_out = 8: Each projected Query, Key, and Value has 8 features.

sa = SelfAttention(3, 8)


# Six input tokens, each represented by a 3-dimensional embedding.
inputs = torch.tensor(
    [[0.43, 0.15, 0.89],  # Your   (x^1)
     [0.55, 0.87, 0.66],  # journey (x^2)
     [0.57, 0.85, 0.64],  # starts  (x^3)
     [0.22, 0.58, 0.33],  # with    (x^4)
     [0.77, 0.25, 0.10],  # one     (x^5)
     [0.05, 0.80, 0.55]]  # step    (x^6)
)


# Pass the input embeddings through the self-attention layer.
# Returns one context vector for each input token.

context_vec = sa(inputs)

print(context_vec)
