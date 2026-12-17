import torch, sys

from dataset import GPTDatasetV1, create_dataloader_v1
from pathlib import Path

# Add the parent directory of the current file to Python's module search path.
# This allows us to import shared configuration files from that directory.
sys.path.append(str(Path(__file__).resolve().parent.parent))

from config import DATA_FILE, load_text


# GPT-2 vocabulary contains 50,257 unique tokens.
vocab_size = 50257

# Dimension of the embedding vector representing each token.
output_dim = 256


# Set a random seed to make the randomly initialized embedding weights reproducible.
torch.manual_seed(123)

# Create an embedding layer that maps each token ID to a learnable vector
# of size output_dim (256).
token_embedding_layer = torch.nn.Embedding(vocab_size, output_dim)

# Print the embedding layer's weight matrix if needed.
# Each row corresponds to one token in the vocabulary.
print(token_embedding_layer.weight)


# Maximum number of tokens in each input sequence.
max_length = 4

# Load the raw text from the configured data file.
text = load_text()


# Create a DataLoader that generates batches of input-target pairs.
dataloader = create_dataloader_v1(
    text,
    batch_size=8,       # Process 8 input-target pairs together.
    max_length=max_length,  # Each input-target sequence contains 4 tokens.
    stride=max_length,  # Move forward by 4 tokens when creating the next pair.
    shuffle=False       # Preserve the original order of the dataset samples.
)


# Create an iterator to retrieve batches from the DataLoader.
data_iter = iter(dataloader)

# Retrieve the first batch:
# inputs contains the input token IDs.
# targets contains the corresponding next-token prediction targets.
inputs, targets = next(data_iter)


# Display the token IDs and the shape of the input batch.
print("Token IDs: \n", inputs)
print("\nInput shape:\n", inputs.shape)


# Convert the input token IDs into their corresponding embedding vectors.
# Shape changes from (batch_size, sequence_length)
# to (batch_size, sequence_length, embedding_dimension).
token_embeddings = token_embedding_layer(inputs)

print(token_embeddings.shape)


# Set the context length to match the number of tokens in each input sequence.
context_len = max_length

# Create an embedding layer for positional information.
# Each position in the sequence has its own learnable embedding vector.
pos_embedding_layer = torch.nn.Embedding(context_len, output_dim)

# Generate position IDs: [0, 1, 2, ..., context_len - 1].
# Look up the corresponding positional embedding for each position.
pos_embeddings = pos_embedding_layer(torch.arange(context_len))

# Display the shape of the positional embeddings.
print(pos_embeddings.shape)