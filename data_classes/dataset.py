import torch
import tiktoken

from torch.utils.data import Dataset,DataLoader


# A custom PyTorch Dataset that prepares text data for training a GPT-style LLM.
#
# The dataset creates input-target pairs for next-token prediction:
# - Input: a sequence of tokens given to the model.
# - Target: the same sequence shifted one position to the right.
#
# The model learns to predict the next token at each position in the input.
#
# max_length: The number of tokens in each input sequence.
# stride: The number of positions to move forward before creating the next pair.
#         A smaller stride creates more overlapping sequences, while a larger
#         stride creates less overlap.


class GPTDatasetV1(Dataset):
    def __init__(self, txt, tokenizer, max_length, stride):
        self.input_ids = []
        self.target_ids = []

        # Convert the entire text into a sequence of token IDs.
        token_ids = tokenizer.encode(txt)

        # Slide a window across the token sequence to create input-target pairs.
        for i in range(0, len(token_ids) - max_length, stride):

            # Extract max_length tokens to form the model's input sequence.
            input_chunk = token_ids[i:i + max_length]

            # Extract the corresponding target sequence.
            # It starts one position later than the input sequence,
            # so each input token is paired with the next token as its target.
            target_chunk = token_ids[i + 1:i + max_length + 1]

            # Convert the input and target sequences into PyTorch tensors.
            self.input_ids.append(torch.tensor(input_chunk))
            self.target_ids.append(torch.tensor(target_chunk))

    # Return the total number of input-target pairs in the dataset.
    def __len__(self):
        return len(self.input_ids)

    # Return the input-target pair at the specified dataset index.
    def __getitem__(self, idx):
        return self.input_ids[idx], self.target_ids[idx]


def create_dataloader_v1(
    txt,
    batch_size=4,
    max_length=256,
    stride=128,
    shuffle=True,
    drop_last=True,
    num_workers=0
):
    # Initialize the GPT-2 tokenizer to convert text into token IDs.
    tokenizer = tiktoken.get_encoding("gpt2")

    # Create a dataset containing input-target pairs for next-token prediction.
    dataset = GPTDatasetV1(txt, tokenizer, max_length, stride)

    # Wrap the dataset in a PyTorch DataLoader to load samples in batches.
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,  # Number of input-target pairs in each batch.
        shuffle=shuffle,        # Randomize the order of samples at each epoch.
        drop_last=drop_last,    # Drop the final batch if it contains fewer samples than batch_size.
        num_workers=num_workers # Number of subprocesses used to load the data.
    )

    # Return the DataLoader, which provides batches during model training.
    return dataloader
