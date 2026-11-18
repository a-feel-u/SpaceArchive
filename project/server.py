import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from rag import ROOT, ask


class Handler(BaseHTTPRequestHandler):
    def send(self, content, mime):
        self.send_response(200)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(content)))
        self.end_headers()
        self.wfile.write(content)

    def do_GET(self):
        files = {"/": ("index.html", "text/html"), "/styles.css": ("styles.css", "text/css"), "/app.js": ("app.js", "text/javascript")}
        if self.path not in files:
            return self.send_error(404)
        name, mime = files[self.path]
        self.send((ROOT / name).read_bytes(), mime + "; charset=utf-8")

    def do_POST(self):
        if self.path != "/api/ask":
            return self.send_error(404)
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= 16000:
                raise ValueError
            question = json.loads(self.rfile.read(size))["question"]
            if not isinstance(question, str) or not 1 <= len(question.strip()) <= 500:
                raise ValueError
        except (ValueError, KeyError, TypeError):
            return self.send_error(400, "Expected question of 1 to 500 characters")
        self.send(json.dumps(ask(question.strip()), ensure_ascii=False).encode(), "application/json")


if __name__ == "__main__":
    print("Космический архив: http://127.0.0.1:8000", flush=True)
    ThreadingHTTPServer(("127.0.0.1", 8000), Handler).serve_forever()
