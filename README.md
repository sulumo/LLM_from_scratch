# Building a Large Language Model from Scratch

This repository documents my hands-on implementation of a GPT-style Large Language Model (LLM), following the book [_Build a Large Language Model (From Scratch)_](https://www.manning.com/books/build-a-large-language-model-from-scratch) by Sebastian Raschka.

The project focuses on understanding the internal components of GPT architectures by implementing them step by step using Python and PyTorch. It covers the progression from text tokenization and attention mechanisms to GPT architecture, local model pretraining, pretrained GPT-2 weight loading, and fine-tuning.

## Repository Structure

```text
LLM_from_scratch/
│
├── attention/          # Attention mechanisms and their components
│
├── core/               # Core GPT architecture and model components
│
├── data_classes/       # Dataset and data-loading implementations
│
├── tokenizers/         # Text tokenization utilities
│
├── pretraining/        # Pretraining the locally implemented GPT model
│
├── openAI/             # Downloading pretrained GPT-2 and loading its weights
│
├── finetuning/         # Classification and instruction fine-tuning
│
└── the-verdict.txt     # Text corpus used for local model pretraining
```

## Implementation Overview

### 1. Tokenization and Data Preparation

- Working with text tokenization using `tiktoken`.
- Converting raw text into token IDs.
- Preparing token sequences for model training.

### 2. Attention Mechanisms

- Implementing self-attention.
- Exploring causal attention and multi-head attention.
- Understanding how attention mechanisms process contextual information.

### 3. GPT Architecture

- Implementing the building blocks of a GPT-style Transformer.
- Developing Transformer blocks with feed-forward networks, normalization, and shortcut connections.
- Combining the components into a GPT model.

### 4. Local Model Pretraining

- Pretraining the locally implemented GPT model using `the-verdict.txt`.
- Implementing the training process for next-token prediction.
- Monitoring training progress and examining how training improves the model's text-generation capabilities.

### 5. Pretrained GPT-2 Weights

- Downloading pretrained GPT-2 model parameters.
- Loading the pretrained weights into the locally implemented GPT architecture.
- Verifying that the loaded parameters are correctly assigned.

### 6. Fine-Tuning

- **Classification fine-tuning:** Adapting the pretrained GPT model for text classification by introducing a task-specific classification head.
- **Instruction fine-tuning:** Preparing instruction-response datasets and adapting the model to generate responses to user instructions.

## Technologies

- **Python**
- **PyTorch**
- **tiktoken**

## Reference

This project follows the concepts and implementation approach presented in:

- Sebastian Raschka, [_Build a Large Language Model (From Scratch)_](https://www.manning.com/books/build-a-large-language-model-from-scratch).
- [Official book repository](https://github.com/rasbt/LLMs-from-scratch).

---

This repository is a learning project intended to strengthen my understanding of LLM architecture, pretraining, pretrained model integration, and fine-tuning through practical implementation.
