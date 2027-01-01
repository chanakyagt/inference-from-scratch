import json
import threading
from http.client import HTTPConnection

from infer.config import ModelConfig
from infer.engine import Engine
from infer.generate import greedy_decode
from infer.model import init_weights
from infer.server import make_server, stream_events, write_events
from infer.tokenizer import ByteTokenizer


def post(port, path, body):
    connection = HTTPConnection("127.0.0.1", port, timeout=30)
    connection.request("POST", path, body)
    response = connection.getresponse()
    return response.status, json.loads(response.read())


def test_generate_endpoint_matches_greedy_decode_and_rejects_bad_requests():
    config = ModelConfig()
    weights = init_weights(config, seed=8, std=0.2)
    tokenizer = ByteTokenizer()
    server = make_server(Engine(weights, config, n_blocks=6, block_size=4, max_batch_tokens=8), tokenizer, port=0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        expected = greedy_decode(list(b"hello"), weights, config, 3)
        status, reply = post(server.server_port, "/generate", json.dumps({"prompt": "hello", "max_new_tokens": 3}))
        assert (status, reply) == (200, {"text": tokenizer.decode(expected), "tokens": expected})
        assert post(server.server_port, "/missing", "{}")[0] == 404
        for body in ["not json", "[]", "{}", '{"prompt": ""}', '{"prompt": "hi", "max_new_tokens": 0}', '{"prompt": "hello world"}']:
            assert post(server.server_port, "/generate", body)[0] == 400
    finally:
        server.shutdown()
        server.server_close()


def test_streamed_events_match_greedy_decode_and_free_blocks_on_disconnect():
    config = ModelConfig()
    weights = init_weights(config, seed=8, std=0.2)
    tokenizer = ByteTokenizer()
    engine = Engine(weights, config, n_blocks=6, block_size=4, max_batch_tokens=8)
    server = make_server(engine, tokenizer, port=0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        connection = HTTPConnection("127.0.0.1", server.server_port, timeout=30)
        connection.request("POST", "/generate", json.dumps({"prompt": "hello", "max_new_tokens": 3, "stream": True}))
        response = connection.getresponse()
        assert response.getheader("Content-Type") == "text/event-stream"
        events = [json.loads(line.removeprefix("data: ")) for line in response.read().decode().split("\n\n")[:-1]]
    finally:
        server.shutdown()
        server.server_close()
    expected = greedy_decode(list(b"hello"), weights, config, 3)
    assert [event["token"] for event in events[:-1]] == expected and events[-1]["done"]
    assert "".join(event["text"] for event in events) == tokenizer.decode(expected)

    class DisconnectedClient:
        def write(self, data):
            assert engine.scheduler.allocator.n_free < 6
            raise BrokenPipeError

    write_events(DisconnectedClient(), stream_events(engine, tokenizer, list(b"hello"), 3))
    assert engine.scheduler.allocator.n_free == 6
