import json
import os

import numpy as np
import tensorflow as tf
import tiktoken
import torch

from core.GPT import GPTModel
from pretraining.simple_txt_gen import (
    GPT_CONFIG_124M,
    generate,
    text_to_token_ids,
    token_ids_to_text,
)

from .gpt_download import load_gpt2_params_from_tf_ckpt


MODEL_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "gpt2", "124M"
)


def assign(left, right):
    if left.shape != right.shape:
        raise ValueError(
            f"Shape mismatch. Left: {left.shape}, Right: {right.shape}"
        )

    return torch.nn.Parameter(
        torch.as_tensor(right, dtype=left.dtype, device=left.device).clone()
    )


def load_weights_into_gpt(gpt, params):
    # Token and positional embeddings
    gpt.pos_emb.weight = assign(gpt.pos_emb.weight, params["wpe"])
    gpt.tok_emb.weight = assign(gpt.tok_emb.weight, params["wte"])

    for b in range(len(params["blocks"])):
        weights = params["blocks"][b]
        block = gpt.trf_blocks[b]
        att = block.att

        # Query, key and value weights and biases
        q_w, k_w, v_w = np.split(weights["attn"]["c_attn"]["w"], 3, axis=-1)
        att.W_query.weight = assign(att.W_query.weight, q_w.T)
        att.W_key.weight = assign(att.W_key.weight, k_w.T)
        att.W_value.weight = assign(att.W_value.weight, v_w.T)

        q_b, k_b, v_b = np.split(weights["attn"]["c_attn"]["b"], 3, axis=-1)
        att.W_query.bias = assign(att.W_query.bias, q_b)
        att.W_key.bias = assign(att.W_key.bias, k_b)
        att.W_value.bias = assign(att.W_value.bias, v_b)

        # Attention output projection
        att.out_proj.weight = assign(
            att.out_proj.weight, weights["attn"]["c_proj"]["w"].T
        )
        att.out_proj.bias = assign(
            att.out_proj.bias, weights["attn"]["c_proj"]["b"]
        )

        # Feed-forward network
        for index, name in ((0, "c_fc"), (2, "c_proj")):
            layer = block.ff.layers[index]
            layer.weight = assign(layer.weight, weights["mlp"][name]["w"].T)
            layer.bias = assign(layer.bias, weights["mlp"][name]["b"])

        # Layer norms
        for norm, name in ((block.norm1, "ln_1"), (block.norm2, "ln_2")):
            norm.scale = assign(norm.scale, weights[name]["g"])
            norm.shift = assign(norm.shift, weights[name]["b"])

    # Final layer norm
    gpt.final_norm.scale = assign(gpt.final_norm.scale, params["g"])
    gpt.final_norm.shift = assign(gpt.final_norm.shift, params["b"])

    # GPT-2 reuses the token embedding weights for the output head
    gpt.out_head.weight = assign(gpt.out_head.weight, params["wte"])


def load_pretrained_gpt2(device=None, model_dir=MODEL_DIR):
    """Return (model, config) with the pretrained GPT-2 weights loaded."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    with open(os.path.join(model_dir, "hparams.json"), "r") as f:
        settings = json.load(f)

    ckpt_path = tf.train.latest_checkpoint(model_dir)
    if ckpt_path is None:
        raise FileNotFoundError(
            f"No TensorFlow checkpoint found in {model_dir}"
        )

    params = load_gpt2_params_from_tf_ckpt(ckpt_path, settings)

    config = GPT_CONFIG_124M.copy()
    config.update({
        "vocab_size": settings["n_vocab"],
        "context_length": settings["n_ctx"],
        "emb_dim": settings["n_embd"],
        "n_heads": settings["n_head"],
        "n_layers": settings["n_layer"],
        "qkv_bias": True,
        "drop_rate": 0.0,
    })

    model = GPTModel(config)
    load_weights_into_gpt(model, params)
    model.to(device)
    model.eval()

    return model, config


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, config = load_pretrained_gpt2(device)

    print("Pretrained GPT-2 weights loaded successfully!")
    print("Total parameters:", sum(p.numel() for p in model.parameters()))

    tokenizer = tiktoken.get_encoding("gpt2")
    torch.manual_seed(123)

    token_ids = generate(
        model=model,
        idx=text_to_token_ids(
            "It is a truth universally acknowledged", tokenizer
        ).to(device),
        max_new_tokens=50,
        context_size=config["context_length"],
        top_k=50,
        temperature=1.5,
    )

    print("\nOutput text:\n")
    print(token_ids_to_text(token_ids, tokenizer))


if __name__ == "__main__":
    main()