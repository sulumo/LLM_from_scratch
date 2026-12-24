import torch
from torch.utils.data import Dataset, DataLoader
from functools import partial



def format_input(entry):
    # Build the instruction portion of the prompt using the template
    # expected by the fine-tuning dataset.
    instruction_text = (
        "Below is an instruction that describes a task. "
        "Write a response that appropriately completes the request."
        f"\n\n### Instruction:\n{entry['instruction']}"
    )

    # Include the optional input section only when the example provides it.
    # This allows the same prompt format to represent tasks with or without
    # additional context.
    input_text = (
        f"\n\n### Input:\n{entry['input']}"
        if entry["input"] else ""
    )

    return instruction_text + input_text


class InstructionDataset(Dataset):
    def __init__(self, data, tokenizer):
        self.data = data
        self.encoded_text = []

        # Format each instruction-response example and tokenize the complete
        # sequence once during dataset initialization.
        for entry in data:
            instruction_plus_input = format_input(entry)
            response_text = f"\n\n### Response:\n{entry['output']}"
            full_text = instruction_plus_input + response_text

            self.encoded_text.append(
                tokenizer.encode(full_text)
            )

    def __getitem__(self, index):
        # Return the tokenized sequence at the requested dataset index.
        # Sequences remain variable-length; padding is handled by collate_fn.
        return self.encoded_text[index]

    def __len__(self):
        # Return the total number of examples in the dataset.
        return len(self.data)


def custom_collate(
    batch,
    pad_token_id=50256,
    ignore_index=-100,
    allowed_max_length=None,
    device="cpu"
):
    # Find the longest sequence in the batch and reserve one extra position
    # for shifting inputs and targets during next-token prediction.
    batch_max_length = max(len(item) + 1 for item in batch)
    inputs_list, targets_list = [], []

    for item in batch:
        # Append a padding token and extend the sequence to the batch's
        # maximum length so all examples have the same dimensions.
        new_item = item.copy()
        new_item += [pad_token_id]

        padded = (
            new_item + [pad_token_id] *
            (batch_max_length - len(new_item))
        )

        # Create inputs and targets by shifting the sequence one position.
        # The model receives the current tokens and learns to predict
        # the next token at each position.
        inputs = torch.tensor(padded[:-1])
        targets = torch.tensor(padded[1:])

        # Identify padding positions in the targets.
        mask = targets == pad_token_id
        indices = torch.nonzero(mask).squeeze()

        # Preserve the first padding target as the sequence-ending target,
        # but replace subsequent padding targets with ignore_index.
        # PyTorch's CrossEntropyLoss ignores targets set to -100, preventing
        # additional padding positions from contributing to the loss.
        if indices.numel() > 1:
            targets[indices[1:]] = ignore_index

        # Optionally truncate sequences to the model's supported context length.
        if allowed_max_length is not None:
            inputs = inputs[:allowed_max_length]
            targets = targets[:allowed_max_length]

        inputs_list.append(inputs)
        targets_list.append(targets)

    # Stack individual sequences into batch tensors and move them to the
    # specified device (CPU or GPU).
    inputs_tensor = torch.stack(inputs_list).to(device)
    targets_tensor = torch.stack(targets_list).to(device)

    return inputs_tensor, targets_tensor

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

customized_collate = partial(
    custom_collate,
    device=device,
    allowed_max_length=1024
)

