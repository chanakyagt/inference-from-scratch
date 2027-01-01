import codecs

import numpy as np


class ByteTokenizer:
    vocab_size = 256

    def encode(self, text):
        return np.frombuffer(text.encode("utf-8"), dtype=np.uint8).astype(np.int64)

    def decode(self, token_ids):
        return bytes(int(token_id) for token_id in token_ids).decode("utf-8", errors="replace")

    def decode_stream(self, token_ids):
        decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        for token_id in token_ids:
            yield token_id, decoder.decode(bytes([token_id]))
        yield None, decoder.decode(b"", final=True)
