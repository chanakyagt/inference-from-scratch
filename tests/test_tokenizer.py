from infer.config import ModelConfig
from infer.tokenizer import ByteTokenizer


def test_byte_tokenizer_round_trips_utf8():
    tokenizer = ByteTokenizer()
    text = "héllo, 世界!"
    token_ids = tokenizer.encode(text)
    assert len(token_ids) == len(text.encode("utf-8"))
    assert token_ids.max() < ModelConfig().vocab_size == tokenizer.vocab_size
    assert tokenizer.decode(token_ids) == text
    assert tokenizer.decode([0xE4]) == "�"
