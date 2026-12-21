
import torch
import torch.nn as nn

from .transformer import TransformerBlock
from .layer_norm import LayerNorm


class GPTModel(nn.Module):
    def __init__(self, cfg):
        super().__init__()

        # Convert token IDs into learnable embedding vectors.
        # Each token in the vocabulary has an embedding of size emb_dim.
        self.tok_emb = nn.Embedding(cfg["vocab_size"], cfg["emb_dim"])

        # Assign a learnable embedding vector to each possible token position.
        # This provides positional information to the token embeddings.
        self.pos_emb = nn.Embedding(cfg["context_length"], cfg["emb_dim"])

        # Apply dropout to the combined token and positional embeddings.
        self.drop_emb = nn.Dropout(cfg["drop_rate"])

        # Create and stack n_layers independent Transformer blocks.
        # nn.Sequential passes the output of each block to the next one.
        # The * operator unpacks the list of TransformerBlock instances.
        self.trf_blocks = nn.Sequential(
            *[TransformerBlock(cfg) for _ in range(cfg["n_layers"])]
        )

        # Normalize the output after all Transformer blocks have processed it.
        self.final_norm = LayerNorm(cfg["emb_dim"])

        # Project each token's representation into vocabulary-sized logits.
        # Each output dimension corresponds to one possible vocabulary token.
        # bias=False means this linear layer has no learnable bias parameter.
        self.out_head = nn.Linear(
            cfg["emb_dim"], cfg["vocab_size"], bias=False
        )

    def forward(self, in_idx):
        # Extract batch size and sequence length from the input token IDs.
        batch_size, seq_len = in_idx.shape

        # Look up the embedding vector for each input token.
        # Shape: (batch_size, seq_len, emb_dim)
        tok_embeds = self.tok_emb(in_idx)

        # Generate position indices (0, 1, ..., seq_len - 1)
        # and look up their corresponding positional embeddings.
        # device=in_idx.device ensures indices are on the same device as input.
        # Shape: (seq_len, emb_dim)
        pos_embeds = self.pos_emb(
            torch.arange(seq_len, device=in_idx.device)
        )

        # Combine token identity and positional information.
        # Broadcasting adds the same positional embeddings to each sequence
        # in the batch.
        x = tok_embeds + pos_embeds

        # Apply dropout to the combined embeddings.
        x = self.drop_emb(x)

        # Pass the embeddings sequentially through all Transformer blocks.
        x = self.trf_blocks(x)

        # Normalize the final token representations.
        x = self.final_norm(x)

        # Project each token representation into vocabulary-sized logits.
        # Shape: (batch_size, seq_len, vocab_size)
        logits = self.out_head(x)

        return logits
