import json
from http.server import BaseHTTPRequestHandler, HTTPServer


def generate_text(engine, tokenizer, request):
    prompt, max_new_tokens = request["prompt"], request.get("max_new_tokens", 16)
    if not isinstance(prompt, str) or not prompt or type(max_new_tokens) is not int or max_new_tokens < 1:
        raise ValueError("prompt must be a non-empty string and max_new_tokens a positive integer")
    tokens = tokenizer.encode(prompt).tolist()
    if len(tokens) + max_new_tokens > engine.max_sequence_tokens:
        raise ValueError(f"prompt plus max_new_tokens exceeds {engine.max_sequence_tokens} tokens")
    output = engine.generate([tokens], max_new_tokens)[0]
    return {"text": tokenizer.decode(output), "tokens": output}


def make_server(engine, tokenizer, host="127.0.0.1", port=8000):
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
            if self.path != "/generate":
                return self.reply(404, {"error": "not found"})
            try:
                status, payload = 200, generate_text(engine, tokenizer, json.loads(body))
            except (KeyError, TypeError, AttributeError, ValueError) as error:
                status, payload = 400, {"error": str(error)}
            self.reply(status, payload)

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
