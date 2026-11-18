import numpy as np


class ByteTokenizer:
    vocab_size = 256

    def encode(self, text):
        return np.frombuffer(text.encode("utf-8"), dtype=np.uint8).astype(np.int64)

    def decode(self, token_ids):
        return bytes(int(token_id) for token_id in token_ids).decode("utf-8", errors="replace")
