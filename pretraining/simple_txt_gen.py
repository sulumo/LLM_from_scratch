import torch
import tiktoken

from core.GPT import GPTModel

def generate(model, idx, max_new_tokens, context_size,
             temperature=0.0, top_k=None, eos_id=None):

    # Autoregressively generate one token at a time.
    # Each iteration predicts the next token based on the preceding context.
    for _ in range(max_new_tokens):

        # Keep only the most recent context_size tokens.
        # This ensures the input does not exceed the model's context window.
        idx_cond = idx[:, -context_size:]

        # Generate logits without tracking gradients since we are only
        # performing inference, not training.
        with torch.no_grad():
            logits = model(idx_cond)

        # Extract logits corresponding to the final sequence position.
        # These represent the predicted scores for the next token.
        logits = logits[:, -1, :]

        # TOP-K SAMPLING
        if top_k is not None:

            # Identify the top_k highest-scoring token logits.
            # The returned indices are not needed, so we use _.
            top_logits, _ = torch.topk(logits, top_k)

            # Obtain the smallest logit among the selected top_k tokens.
            # This becomes the threshold for filtering out other tokens.
            min_val = top_logits[:, -1]

            # Replace logits below the threshold with negative infinity.
            # After softmax, these tokens receive zero probability,
            # ensuring that only the top_k tokens can be selected.
            logits = torch.where(
                logits < min_val,
                torch.tensor(float('-inf')).to(logits.device),
                logits
            )

        # TEMPERATURE SAMPLING
        if temperature > 0.0:

            # Scale logits by temperature before applying softmax.
            # Lower temperatures make the probability distribution sharper,
            # favoring higher-probability tokens.
            # Higher temperatures produce a flatter distribution,
            # allowing less probable tokens to be selected more often.
            logits = logits / temperature

            # Convert the filtered and temperature-scaled logits
            # into a probability distribution.
            probs = torch.softmax(logits, dim=-1)

            # Randomly sample one token according to its probability.
            # Unlike argmax, this allows tokens other than the most probable
            # one to be selected.
            idx_next = torch.multinomial(probs, num_samples=1)

        else:
            # Greedy decoding: select the token with the highest logit.
            # This is deterministic and does not involve random sampling.
            idx_next = torch.argmax(logits, dim=-1, keepdim=True)

        # END-OF-SEQUENCE (EOS) CHECK
        # Stop generation if the newly predicted token is the EOS token.
        # This allows generation to finish before max_new_tokens is reached.
        if eos_id is not None and idx_next.item() == eos_id:
            break

        # Append the newly generated token to the existing sequence.
        # The updated sequence becomes the context for the next iteration.
        idx = torch.cat((idx, idx_next), dim=-1)

    # Return the original input sequence together with all generated tokens.
    return idx


def generate_text_simple(model, idx, max_new_tokens, context_size):
    # Autoregressive generation: generate one new token at a time.
    # Repeat until the requested number of new tokens has been generated.
    for _ in range(max_new_tokens):

        # Keep only the most recent context_size tokens as model input.
        # This ensures the input does not exceed the model's context window.
        idx_cond = idx[:, -context_size:]

        # Disable gradient calculation because we are generating text,
        # not training the model. This saves memory and computation.
        with torch.no_grad():
            # Forward pass: obtain logits for every position in the input.
            logits = model(idx_cond)

        # Extract logits from the last sequence position only.
        # These logits represent the predictions for the next token.
        logits = logits[:, -1, :]

        # Convert logits into probabilities over the entire vocabulary.
        probas = torch.softmax(logits, dim=-1)

        # Greedy decoding: select the token with the highest probability.
        # keepdim=True preserves the shape as (batch_size, 1).
        idx_next = torch.argmax(probas, dim=-1, keepdim=True)

        # Append the newly predicted token to the existing sequence.
        # The updated sequence becomes the input for the next iteration.
        idx = torch.cat((idx, idx_next), dim=1)

    # Return the original tokens together with all newly generated tokens.
    return idx


def text_to_token_ids(text, tokenizer):
    # Convert input text into a list of integer token IDs.
    # allowed_special permits the tokenizer to recognize special tokens
    # such as the end-of-text token.
    encoded = tokenizer.encode(
        text,
        allowed_special={'<|endoftext|>'}
    )

    # Convert token IDs into a PyTorch tensor.
    # unsqueeze(0) adds a batch dimension:
    # (sequence_length,) -> (1, sequence_length).
    encoded_tensor = torch.tensor(encoded).unsqueeze(0)

    return encoded_tensor


def token_ids_to_text(token_ids, tokenizer):
    # Remove the batch dimension:
    # (1, sequence_length) -> (sequence_length,).
    flat = token_ids.squeeze(0)

    # Convert the tensor into a Python list and decode token IDs into text.
    return tokenizer.decode(flat.tolist())


# Initial text that the model will use as its generation prompt.
start_context = "Every effort moves you"

# Load the GPT-2 tokenizer, which maps text to token IDs and vice versa.
tokenizer = tiktoken.get_encoding("gpt2")


# Configuration for a GPT model with approximately 124 million parameters.
GPT_CONFIG_124M = {
    "vocab_size": 50257,       # Number of tokens in the GPT-2 vocabulary.
    "context_length": 256,     # Maximum number of input tokens considered.
    "emb_dim": 768,             # Dimensionality of token embeddings.
    "n_heads": 12,              # Number of attention heads per transformer block.
    "n_layers": 12,              # Number of transformer blocks.
    "drop_rate": 0.1,            # Dropout probability.
    "qkv_bias": False            # Whether to use bias in Q, K, and V projections.
}


# Set the random seed to make random initialization reproducible.
torch.manual_seed(123)

# Instantiate the GPT model using the configuration above.
model = GPTModel(GPT_CONFIG_124M)

# Switch the model to evaluation mode.
# This disables training-specific behavior, such as dropout.
model.eval()


# Generate 10 new tokens, starting from the provided text.
token_ids = generate_text_simple(
    model=model,
    idx=text_to_token_ids(start_context, tokenizer),
    max_new_tokens=10,
    context_size=GPT_CONFIG_124M["context_length"]
)


# Decode the generated token IDs back into readable text.
print("Output text:\n", token_ids_to_text(token_ids, tokenizer))