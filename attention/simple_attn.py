import torch


# Each row represents the embedding vector of a token in the input sequence.
# For illustration, each token embedding has 3 dimensions.
#
# Token sequence:
# "Your journey starts with one step"
#
# x^1 = embedding of "Your"
# x^2 = embedding of "journey"
# ...
# x^6 = embedding of "step"

inputs = torch.tensor(
    [[0.43, 0.15, 0.89],  # Your   (x^1)
     [0.55, 0.87, 0.66],  # journey (x^2)
     [0.57, 0.85, 0.64],  # starts  (x^3)
     [0.22, 0.58, 0.33],  # with    (x^4)
     [0.77, 0.25, 0.10],  # one     (x^5)
     [0.05, 0.80, 0.55]]  # step    (x^6)
)


# PART 1: COMPUTING THE CONTEXT VECTOR FOR A SINGLE TOKEN

# Select the second token's embedding ("journey") as the query.
# This token will determine how much attention it pays to every
# token in the input sequence.
query = inputs[1]


# STEP 1: COMPUTE ATTENTION SCORES
#
# Calculate the dot product between the query vector and each
# token embedding in the input sequence.
#
# The resulting score indicates how strongly the query token
# relates to each token based on their embedding vectors.
#
# Higher scores produce higher attention weights after softmax.

attn_scores_2 = torch.empty(inputs.shape[0])

for i, x_i in enumerate(inputs):
    attn_scores_2[i] = torch.dot(x_i, query)

print(attn_scores_2)


# STEP 2: NORMALIZE ATTENTION SCORES INTO ATTENTION WEIGHTS
#
# A simple normalization approach is to divide each score
# by the sum of all scores.
#
# However, this approach is not ideal because scores can be
# negative or the sum can be close to zero.

attn_weights_2_temp = attn_scores_2 / attn_scores_2.sum()

print("Attention weights:", attn_weights_2_temp)
print("Sum:", attn_weights_2_temp.sum())


# A better approach is to use softmax.
#
# Softmax converts the attention scores into positive values
# between 0 and 1, with all attention weights summing to 1.
#
# This allows the weights to represent the relative importance
# of each token when computing the context vector.

attn_weights_2 = torch.softmax(attn_scores_2, dim=0)

print("Attention weights:", attn_weights_2)
print("Sum:", attn_weights_2.sum())


# STEP 3: COMPUTE THE CONTEXT VECTOR
#
# Multiply each token embedding by its corresponding attention weight,
# then sum the weighted embeddings.
#
# The resulting context vector represents the information gathered
# from the entire sequence, weighted according to the query token's
# attention distribution.

context_vec_2 = torch.zeros(query.shape)

for i, x_i in enumerate(inputs):
    context_vec_2 += attn_weights_2[i] * x_i

print(context_vec_2)


# ============================================================
# PART 2: COMPUTING CONTEXT VECTORS FOR ALL TOKENS
# ============================================================

# Instead of selecting only the second token as the query,
# we now let every token take its turn as the query.
#
# This produces one context vector for each input token.


# STEP 1: COMPUTE ATTENTION SCORES FOR ALL TOKENS
#
# Compare every token embedding with every other token embedding
# using dot products.
#
# Each ROW represents one query token.
# Each COLUMN represents the token being compared against that query.
#
# For example:
# attn_scores[1, 2] represents the attention score between:
# - Query: second token ("journey")
# - Compared token: third token ("starts")
#
# Since there are 6 tokens, the resulting attention score matrix
# has dimensions (6, 6).

attn_scores = torch.empty(6, 6)

for i, x_i in enumerate(inputs):
    for j, x_j in enumerate(inputs):
        attn_scores[i, j] = torch.dot(x_i, x_j)

print(attn_scores)


# STEP 2: NORMALIZE ATTENTION SCORES INTO ATTENTION WEIGHTS
#
# Apply softmax to convert each row of attention scores into
# a probability distribution.
#
# dim=-1 means softmax operates along the last dimension (columns).
# Therefore, each row is normalized independently, and its weights
# sum to 1.
#
# Each row represents the attention distribution of one query token
# across all tokens in the sequence.

attn_weights = torch.softmax(attn_scores, dim=-1)

print(attn_weights)


# STEP 3: COMPUTE CONTEXT VECTORS FOR ALL TOKENS
#
# Multiply the attention weight matrix by the input embedding matrix.
#
# Each row of the attention weight matrix contains the attention
# distribution for one query token.
#
# Matrix multiplication computes the weighted sum of input embeddings
# for every query token simultaneously.
#
# The resulting matrix contains one context vector per input token.

all_context_vecs = attn_weights @ inputs

print(all_context_vecs)