import re
from tokenizer_v1 import SimpleTokenizerV1, TOKEN_PATTERN


class SimpleTokenizerV2(SimpleTokenizerV1):
    # __init__ and decode are inherited from SimpleTokenizerV1
    def encode(self, text): 
        # Split text into individual tokens
        preprocessed = re.split(TOKEN_PATTERN, text)

        # Remove whitespace and empty strings
        preprocessed = [
            item.strip()
            for item in preprocessed
            if item.strip()
        ]

        # Replace unknown words with <|unk|>
        preprocessed = [
            item if item in self.str_to_int else "<|unk|>"
            for item in preprocessed
        ]

        # Convert tokens into their corresponding IDs
        ids = [
            self.str_to_int[token]
            for token in preprocessed
        ]

        return ids


if __name__ == "__main__":

    # Read the text
    with open("the-verdict.txt", "r", encoding="utf-8") as f:
        raw_text = f.read()

    # Build vocabulary
    preprocessed = re.split(TOKEN_PATTERN, raw_text)

    preprocessed = [
        item.strip()
        for item in preprocessed
        if item.strip()
    ]

    all_words = sorted(set(preprocessed))

    # Add special tokens
    all_words.extend(["<|unk|>", "<|endoftext|>"])

    vocab = {
        token: integer
        for integer, token in enumerate(all_words)
    }

    # Initialize V2 tokenizer
    tokenizer = SimpleTokenizerV2(vocab)

    # Test with two sentences
    text = (
        '"It\'s the last he painted, you know," Mrs. Gisburn said. '
        '<|endoftext|> "I\'m not sure," said Mr. Humm.'
    )

    encoded = tokenizer.encode(text)
    decoded = tokenizer.decode(encoded)

    print(encoded)
    print(decoded)