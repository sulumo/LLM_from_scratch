import re
import urllib.request


# Tokenization pattern shared by both versions of tokenizers (V1 and V2)
TOKEN_PATTERN = r'([,.:;?!"()\']|--|\s)'


class SimpleTokenizerV1:
    def __init__(self, vocab):
        self.str_to_int = vocab # encoding
        self.int_to_str = {
            integer: token
            for token, integer in vocab.items()
        } # decoding

    def encode(self, text):
        # Split text into individual tokens
        preprocessed = re.split(TOKEN_PATTERN, text)

        # Remove whitespace and empty strings
        preprocessed = [
            item.strip()
            for item in preprocessed
            if item.strip()
        ]

        # Convert tokens into their corresponding IDs
        ids = [
            self.str_to_int[token]
            for token in preprocessed
        ]

        return ids

    def decode(self, ids):
        # Convert IDs back into tokens
        text = " ".join(
            self.int_to_str[id]
            for id in ids
        )

        # Remove spaces before punctuation
        text = re.sub(r'\s+([,.?!":;])', r'\1', text)

        return text


if __name__ == "__main__":

    # Download the text
    url = (
        "https://raw.githubusercontent.com/rasbt/"
        "LLMs-from-scratch/main/ch02/01_main-chapter-code/"
        "the-verdict.txt"
    )

    file_path = "the-verdict.txt"

    urllib.request.urlretrieve(url, file_path)

    # Read the text
    with open(file_path, "r", encoding="utf-8") as f:
        raw_text = f.read()

    # Tokenize the text
    preprocessed = re.split(TOKEN_PATTERN, raw_text)

    preprocessed = [
        item.strip()
        for item in preprocessed
        if item.strip()
    ]

    # Build vocabulary
    all_words = sorted(set(preprocessed))

    # dictionary of tokens and corresponding IDs
    vocab = {
        token: integer
        for integer, token in enumerate(all_words)
    }

    # Initialize tokenizer
    tokenizer = SimpleTokenizerV1(vocab)

    # Test
    text = '"It\'s the last he painted, you know," Mrs. Gisburn said.'

    encoded = tokenizer.encode(text)
    decoded = tokenizer.decode(encoded)

    print(encoded)
    print(decoded)