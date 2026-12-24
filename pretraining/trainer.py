import torch
import tiktoken

from core.GPT import GPTModel
from .simple_txt_gen import generate_text_simple, token_ids_to_text, text_to_token_ids, GPT_CONFIG_124M
from data_classes.dataset import create_dataloader_v1
from config import load_text


def train_model_simple(model, train_loader, val_loader, optimizer,
                       device, num_epochs, eval_freq, eval_iter,
                       start_context, tokenizer):

    # Lists for recording training progress.
    # Each entry corresponds to an evaluation point during training.
    train_losses, val_losses, track_tokens_seen = [], [], []

    # tokens_seen tracks the total number of input tokens processed.
    # global_step tracks the number of training batches processed.
    # Start at -1 because the counter is incremented before evaluation,
    # making the first batch correspond to step 0.
    tokens_seen, global_step = 0, -1

    # An epoch represents one complete pass through the training dataset.
    for epoch in range(num_epochs):

        # Enable training mode (e.g., dropout is active).
        model.train()

        # Iterate over the training dataset one batch at a time.
        for input_batch, target_batch in train_loader:

            # Clear gradients accumulated during the previous batch.
            optimizer.zero_grad()

            # Forward pass and calculation of cross-entropy loss
            # for all next-token predictions in the current batch.
            loss = calc_loss_batch(
                input_batch, target_batch, model, device
            )

            # Backpropagation: calculate gradients of the loss
            # with respect to the model's trainable parameters.
            loss.backward()

            # Update model parameters using the calculated gradients.
            optimizer.step()

            # Count the number of input tokens processed in this batch.
            # numel() returns the total number of elements in the tensor.
            tokens_seen += input_batch.numel()

            # Increment the global training step after processing a batch.
            global_step += 1

            # Evaluate the model every eval_freq training steps.
            # The first evaluation happens at step 0.
            if global_step % eval_freq == 0:

                # Calculate training and validation losses without
                # updating the model parameters during evaluation.
                train_loss, val_loss = evaluate_model(
                    model, train_loader, val_loader, device, eval_iter
                )

                # Record the losses and corresponding token count
                # so they can later be used to visualize training progress.
                train_losses.append(train_loss)
                val_losses.append(val_loss)
                track_tokens_seen.append(tokens_seen)

                # Print the current epoch, global step, and evaluation losses.
                print(f"Ep {epoch+1}  (Step {global_step:06d}) : "
                    f"Train loss {train_loss:.3f}, "
                    f"Val loss {val_loss:.3f}"
                )

        # After completing all batches in the current epoch,
        # generate sample text to qualitatively inspect the model's progress.
        generate_and_print_sample(
            model, tokenizer, device, start_context
        )

    # Return the recorded metrics for further analysis or visualization.
    return train_losses, val_losses, track_tokens_seen


def evaluate_model(model, train_loader, val_loader, device, eval_iter):

    # Switch to evaluation mode (e.g., dropout is disabled).
    model.eval()

    # Disable gradient tracking because evaluation does not update weights.
    # This reduces memory usage and computational overhead.
    with torch.no_grad():

        # Calculate average training loss using eval_iter batches.
        # Training data is evaluated without updating model parameters.
        train_loss = calc_loss_loader(
            train_loader, model, device, num_batches=eval_iter
        )

        # Calculate average validation loss using eval_iter batches.
        # Validation data is never used for parameter updates.
        val_loss = calc_loss_loader(
            val_loader, model, device, num_batches=eval_iter
        )

    # Restore training mode so subsequent batches continue training normally.
    model.train()

    return train_loss, val_loss


def generate_and_print_sample(model, tokenizer, device, start_context):

    # Switch to evaluation mode so dropout is disabled during generation.
    model.eval()

    # Retrieve the model's maximum context length from its positional
    # embedding matrix: (context_length, embedding_dimension).
    context_size = model.pos_emb.weight.shape[0]

    # Convert the starting prompt into token IDs and move them to the
    # same computational device as the model (CPU or GPU).
    encoded = text_to_token_ids(start_context, tokenizer).to(device)

    # Generate text without calculating gradients.
    with torch.no_grad():

        # Autoregressively generate 50 additional tokens using the
        # model's current parameters and the provided starting prompt.
        token_ids = generate_text_simple(
            model=model, idx=encoded, max_new_tokens=50, context_size=context_size
        )

    # Convert the generated token IDs back into readable text.
    decoded_text = token_ids_to_text(token_ids, tokenizer)

    # Replace newline characters with spaces for cleaner terminal output.
    print(decoded_text.replace("\n", " "))

    # Restore training mode before continuing model training.
    model.train()


def calc_loss_batch(input_batch, target_batch, model, device):

    # Move input and target tensors to the same device as the model.
    input_batch = input_batch.to(device)
    target_batch = target_batch.to(device)

    # Forward pass: obtain logits for every token position.
    # Shape: (batch_size, sequence_length, vocabulary_size).
    logits = model(input_batch)

    # Flatten the batch and sequence dimensions of the logits:
    # (B, S, V) -> (B*S, V).
    # Flatten the targets as well: (B, S) -> (B*S).
    # This allows cross_entropy to calculate the loss for every
    # next-token prediction in the batch.
    loss = torch.nn.functional.cross_entropy(
        logits.flatten(0, 1), target_batch.flatten()
    )

    return loss


def calc_loss_loader(data_loader, model, device, num_batches=None):

    # Accumulator for the sum of individual batch losses.
    total_loss = 0

    # If the DataLoader contains no batches, an average loss cannot
    # be calculated. Return NaN to indicate an unavailable result.
    if len(data_loader) == 0:
        return float("nan")

    # If num_batches is not specified, evaluate every available batch.
    elif num_batches is None:
        num_batches = len(data_loader)

    # If a specific number of batches is requested, ensure it does not
    # exceed the number of batches actually available.
    else:
        num_batches = min(num_batches, len(data_loader))

    # Iterate over the DataLoader while keeping track of the batch index.
    for i, (input_batch, target_batch) in enumerate(data_loader):

        # Process only the requested number of batches.
        if i < num_batches:

            # Calculate the cross-entropy loss for the current batch.
            loss = calc_loss_batch(
                input_batch, target_batch, model, device
            )

            # item() extracts the scalar value from the loss tensor
            # as a standard Python number, allowing numerical accumulation.
            total_loss += loss.item()

        else:
            # Stop iterating once the requested number of batches is reached.
            break

    # Return the average loss across all evaluated batches.
    return total_loss / num_batches

if __name__ == "__main__":

    # DATA PREPARATION


    # Load the raw text corpus that will be used for pretraining.
    text_data = load_text()

    # Initialize the GPT-2 tokenizer to convert text into token IDs.
    tokenizer = tiktoken.get_encoding("gpt2")

    # Divide the original text corpus into training and validation portions.
    # The first 90% is used for training; the remaining 10% is used for validation.
    train_ratio = 0.90
    split_idx = int(train_ratio * len(text_data))

    train_data = text_data[:split_idx]
    val_data = text_data[split_idx:]



    # CONFIGURATIONS


    # Automatically select an NVIDIA GPU if CUDA is available;
    # otherwise, use the CPU.
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


    # Create the training DataLoader.
    train_loader = create_dataloader_v1(
        train_data,
        batch_size=2,                              # Two sequences per batch.
        max_length=GPT_CONFIG_124M["context_length"], # Maximum tokens per sequence.
        stride=GPT_CONFIG_124M["context_length"],     # No overlap between consecutive windows.
        drop_last=True,                            # Discard an incomplete final batch.
        shuffle=True,                              # Randomize training sample order.
        num_workers=0                              # Load data in the main process.
    )

    # Create the validation DataLoader.
    val_loader = create_dataloader_v1(
        val_data,
        batch_size=2,
        max_length=GPT_CONFIG_124M["context_length"],
        stride=GPT_CONFIG_124M["context_length"],
        drop_last=False,                           # Keep an incomplete final batch.
        shuffle=False,                             # Preserve validation sample order.
        num_workers=0
    )



    # MODEL AND OPTIMIZER CONFIGURATION


    # Set the random seed to make random initialization reproducible.
    torch.manual_seed(123)

    # Initialize GPT-2 architecture with randomly initialized parameters.
    model = GPTModel(GPT_CONFIG_124M)

    # Move the model's parameters and buffers to the selected device.
    model.to(device)

    # Initialize AdamW optimizer.
    # It uses adaptive gradient updates and decoupled weight decay.
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=0.0004,       # Learning rate: controls the scale of parameter updates.
        weight_decay=0.1 # Regularization: discourages excessively large weights.
    )

    # Number of complete passes through the training dataset.
    num_epochs = 10


    # RUNNING THE TRAINING PIPELINE


    # Start pretraining and collect the training metrics.
    train_losses, val_losses, tokens_seen = train_model_simple(
        model,
        train_loader,
        val_loader,
        optimizer,
        device,
        num_epochs=num_epochs,
        eval_freq=5,                        # Evaluate every 5 training steps.
        eval_iter=5,                         # Use 5 batches for each evaluation.
        start_context="Every effort moves you", # Prompt for sample text generation.
        tokenizer=tokenizer
    )

    # Save the trained model and optimizer states
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
        },
        "gpt_model.pth"
    )