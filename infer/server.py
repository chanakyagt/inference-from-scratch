import json
from contextlib import closing
from http.server import BaseHTTPRequestHandler, HTTPServer


def parse_request(engine, tokenizer, request):
    prompt, max_new_tokens = request["prompt"], request.get("max_new_tokens", 16)
    if not isinstance(prompt, str) or not prompt or type(max_new_tokens) is not int or max_new_tokens < 1:
        raise ValueError("prompt must be a non-empty string and max_new_tokens a positive integer")
    tokens = tokenizer.encode(prompt).tolist()
    if len(tokens) + max_new_tokens > engine.max_sequence_tokens:
        raise ValueError(f"prompt plus max_new_tokens exceeds {engine.max_sequence_tokens} tokens")
    return tokens, max_new_tokens


def generate_text(engine, tokenizer, tokens, max_new_tokens):
    output = engine.generate([tokens], max_new_tokens)[0]
    return {"text": tokenizer.decode(output), "tokens": output}


def stream_events(engine, tokenizer, tokens, max_new_tokens):
    with closing(engine.stream(tokens, max_new_tokens)) as stream:
        for token, text in tokenizer.decode_stream(stream):
            yield {"text": text, "done": True} if token is None else {"text": text, "token": token}


def write_events(wfile, events):
    with closing(events):
        try:
            for event in events:
                wfile.write(f"data: {json.dumps(event)}\n\n".encode())
        except ConnectionError:
            pass


def make_server(engine, tokenizer, host="127.0.0.1", port=8000):
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
            if self.path != "/generate":
                return self.reply(404, {"error": "not found"})
            try:
                request = json.loads(body)
                tokens, max_new_tokens = parse_request(engine, tokenizer, request)
            except (KeyError, TypeError, AttributeError, ValueError) as error:
                return self.reply(400, {"error": str(error)})
            if request.get("stream") is not True:
                return self.reply(200, generate_text(engine, tokenizer, tokens, max_new_tokens))
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            write_events(self.wfile, stream_events(engine, tokenizer, tokens, max_new_tokens))

        def reply(self, status, payload):
            body = json.dumps(payload).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    return HTTPServer((host, port), Handler)
