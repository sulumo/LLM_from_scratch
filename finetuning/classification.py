import torch
import torch.nn as nn


def prepare_classifier(model, cfg, num_classes=2):
    # Freeze the pretrained GPT parameters so that they retain their
    # language-model representations during task-specific fine-tuning.
    for param in model.parameters():
        param.requires_grad = False

    # Replace the vocabulary prediction layer with a classification head.
    # Each output dimension now represents one class rather than one token.
    model.out_head = nn.Linear(
        in_features=cfg["emb_dim"],
        out_features=num_classes
    )

    # Unfreeze the final Transformer block so its representations can adapt
    # to the classification task while earlier blocks remain fixed.
    for param in model.trf_blocks[-1].parameters():
        param.requires_grad = True

    # Also allow the final normalization layer to adapt to the new task.
    for param in model.final_norm.parameters():
        param.requires_grad = True

    return model


def classify_review(
    text,
    model,
    tokenizer,
    device,
    max_length,
    pad_token_id=50256
):
    model.eval()

    # Convert the review into GPT token IDs.
    input_ids = tokenizer.encode(text)

    # Limit the sequence length to the smaller of the requested length
    # and the context length supported by GPT's positional embeddings.
    supported_context_length = model.pos_emb.weight.shape[0]
    max_length = min(max_length, supported_context_length)
    input_ids = input_ids[:max_length]

    # Pad shorter reviews so the input has the fixed length expected here.
    input_ids += [pad_token_id] * (max_length - len(input_ids))

    # Add a batch dimension: (sequence_length,) -> (1, sequence_length).
    input_tensor = torch.tensor(input_ids, device=device).unsqueeze(0)

    # Classification uses the logits at the final sequence position.
    # The model output has shape (batch_size, sequence_length, num_classes);
    # selecting [:, -1, :] gives (batch_size, num_classes).
    with torch.no_grad():
        logits = model(input_tensor)[:, -1, :]

    # Select the class with the highest logit.
    predicted_label = torch.argmax(logits, dim=-1).item()

    return "spam" if predicted_label == 1 else "not spam"
