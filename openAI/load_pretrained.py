
import os
import json
import torch
import tensorflow as tf
import numpy as np
import tiktoken

from .gpt_download import load_gpt2_params_from_tf_ckpt

from pretraining.simple_txt_gen import (
    generate,
    token_ids_to_text,
    text_to_token_ids,
    GPT_CONFIG_124M
)

from core.GPT import GPTModel


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

MODEL_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "gpt2",
    "124M"
)


# Read the original GPT-2 hyperparameters
with open(os.path.join(MODEL_DIR, "hparams.json"), "r") as f:
    settings = json.load(f)

# Locate the locally downloaded TensorFlow checkpoint
ckpt_path = tf.train.latest_checkpoint(MODEL_DIR)

if ckpt_path is None:
    raise FileNotFoundError(
        f"No TensorFlow checkpoint found in {MODEL_DIR}"
    )

# Extract pretrained weights into a nested dictionary
params = load_gpt2_params_from_tf_ckpt(ckpt_path, settings)

print("GPT-2 settings:", settings)
print("Number of Transformer blocks:", len(params["blocks"]))


NEW_CONFIG = GPT_CONFIG_124M.copy()

# Use the actual hyperparameters from the GPT-2 checkpoint
NEW_CONFIG.update({
    "vocab_size": settings["n_vocab"],
    "context_length": settings["n_ctx"],
    "emb_dim": settings["n_embd"],
    "n_heads": settings["n_head"],
    "n_layers": settings["n_layer"],
    "qkv_bias": True,
    "drop_rate": 0.0
})


gpt = GPTModel(NEW_CONFIG)


def assign(left, right):

    if left.shape != right.shape:
        raise ValueError(
            f"Shape mismatch. Left: {left.shape}, "
            f"Right: {right.shape}"
        )

    return torch.nn.Parameter(
        torch.as_tensor(
            right,
            dtype=left.dtype,
            device=left.device
        ).clone()
    )


def load_weights_into_gpt(gpt, params):

    # Token and positional embeddings
    gpt.pos_emb.weight = assign(
        gpt.pos_emb.weight,
        params["wpe"]
    )

    gpt.tok_emb.weight = assign(
        gpt.tok_emb.weight,
        params["wte"]
    )

    # Transfer weights for every Transformer block
    for b in range(len(params["blocks"])):

        # Multi-head attention: Query, Key, Value

        q_w, k_w, v_w = np.split(
            params["blocks"][b]["attn"]["c_attn"]["w"],
            3,
            axis=-1
        )

        gpt.trf_blocks[b].att.W_query.weight = assign(
            gpt.trf_blocks[b].att.W_query.weight,
            q_w.T
        )

        gpt.trf_blocks[b].att.W_key.weight = assign(
            gpt.trf_blocks[b].att.W_key.weight,
            k_w.T
        )

        gpt.trf_blocks[b].att.W_value.weight = assign(
            gpt.trf_blocks[b].att.W_value.weight,
            v_w.T
        )

        # Query, Key, Value biases
        q_b, k_b, v_b = np.split(
            params["blocks"][b]["attn"]["c_attn"]["b"],
            3,
            axis=-1
        )

        gpt.trf_blocks[b].att.W_query.bias = assign(
            gpt.trf_blocks[b].att.W_query.bias,
            q_b
        )

        gpt.trf_blocks[b].att.W_key.bias = assign(
            gpt.trf_blocks[b].att.W_key.bias,
            k_b
        )

        gpt.trf_blocks[b].att.W_value.bias = assign(
            gpt.trf_blocks[b].att.W_value.bias,
            v_b
        )

        # Attention output projection

        gpt.trf_blocks[b].att.out_proj.weight = assign(
            gpt.trf_blocks[b].att.out_proj.weight,
            params["blocks"][b]["attn"]["c_proj"]["w"].T
        )

        gpt.trf_blocks[b].att.out_proj.bias = assign(
            gpt.trf_blocks[b].att.out_proj.bias,
            params["blocks"][b]["attn"]["c_proj"]["b"]
        )

        # Feed-forward network

        gpt.trf_blocks[b].ff.layers[0].weight = assign(
            gpt.trf_blocks[b].ff.layers[0].weight,
            params["blocks"][b]["mlp"]["c_fc"]["w"].T
        )

        gpt.trf_blocks[b].ff.layers[0].bias = assign(
            gpt.trf_blocks[b].ff.layers[0].bias,
            params["blocks"][b]["mlp"]["c_fc"]["b"]
        )

        gpt.trf_blocks[b].ff.layers[2].weight = assign(
            gpt.trf_blocks[b].ff.layers[2].weight,
            params["blocks"][b]["mlp"]["c_proj"]["w"].T
        )

        gpt.trf_blocks[b].ff.layers[2].bias = assign(
            gpt.trf_blocks[b].ff.layers[2].bias,
            params["blocks"][b]["mlp"]["c_proj"]["b"]
        )

        # LayerNorm 1

        gpt.trf_blocks[b].norm1.scale = assign(
            gpt.trf_blocks[b].norm1.scale,
            params["blocks"][b]["ln_1"]["g"]
        )

        gpt.trf_blocks[b].norm1.shift = assign(
            gpt.trf_blocks[b].norm1.shift,
            params["blocks"][b]["ln_1"]["b"]
        )

        # LayerNorm 2

        gpt.trf_blocks[b].norm2.scale = assign(
            gpt.trf_blocks[b].norm2.scale,
            params["blocks"][b]["ln_2"]["g"]
        )

        gpt.trf_blocks[b].norm2.shift = assign(
            gpt.trf_blocks[b].norm2.shift,
            params["blocks"][b]["ln_2"]["b"]
        )

    # Final LayerNorm

    gpt.final_norm.scale = assign(
        gpt.final_norm.scale,
        params["g"]
    )

    gpt.final_norm.shift = assign(
        gpt.final_norm.shift,
        params["b"]
    )

    # Output head
    # GPT-2 shares token embedding and output weights

    gpt.out_head.weight = assign(
        gpt.out_head.weight,
        params["wte"]
    )


# Transfer pretrained weights into GPTModel

load_weights_into_gpt(gpt, params)

# Move the model to GPU or CPU
gpt.to(device)

# Disable training-specific behavior such as dropout
gpt.eval()

print("\nPretrained GPT-2 weights loaded successfully!")

print(
    "Total parameters:",
    sum(p.numel() for p in gpt.parameters())
)


# Load GPT-2 tokenizer

tokenizer = tiktoken.get_encoding("gpt2")

# Generate text

torch.manual_seed(123)

token_ids = generate(
    model=gpt,
    idx=text_to_token_ids(
        "It is a truth universally acknowledged",
        tokenizer
    ).to(device),
    max_new_tokens=50,
    context_size=NEW_CONFIG["context_length"],
    top_k=50,
    temperature=1.5
)

print("\nOutput text:\n")
print(token_ids_to_text(token_ids, tokenizer))
