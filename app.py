"""Run the VeriMind frontend and JSON API on localhost."""
import argparse
import json
import mimetypes
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit

from verimind import Deberta, LinearModel, ROOT, Retriever, Verifier, generate_answer, load

ASSETS = {"/": "index.html", "/styles.css": "styles.css", "/app.js": "app.js"}

def make_handler(verifier, cards, ollama_model):
    metadata = {
        "model": verifier.transformer.name if verifier.transformer else "Local ML baseline",
        "generator": f"Ollama · {ollama_model}" if ollama_model else "Local evidence draft",
        "metrics": load("artifacts/metrics.json"),
        "demos": load("data/demos.json"),
        "sources": [{key: card[key] for key in ("id", "source", "url", "topic", "passage", "quality")}
                    for card in cards],
    }

    class Handler(BaseHTTPRequestHandler):
        def send(self, code, body, kind):
            self.send_response(code)
            self.send_header("Content-Type", kind + "; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Security-Policy",
                             "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; base-uri 'none'; frame-ancestors 'none'")
            self.end_headers()
            self.wfile.write(body)

        def send_json(self, code, data):
            self.send(code, json.dumps(data, ensure_ascii=False).encode(), "application/json")

        def do_GET(self):
            path = urlsplit(self.path).path
            if path == "/api/meta":
                self.send_json(200, metadata)
            elif path in ASSETS:
                asset = ROOT / "static" / ASSETS[path]
                self.send(200, asset.read_bytes(), mimetypes.guess_type(asset.name)[0])
            else:
                self.send_json(404, {"error": "This page was not found."})

        def do_POST(self):
            if urlsplit(self.path).path != "/api/analyze":
                self.send_json(404, {"error": "This endpoint was not found."})
                return
            if self.headers.get_content_type() != "application/json":
                self.send_json(415, {"error": "Send the request as application/json."})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= 32000:
                    raise ValueError("Request size must be between 1 and 32,000 bytes.")
                data = json.loads(self.rfile.read(length))
                if not isinstance(data, dict):
                    raise ValueError("Request must be a JSON object.")
                question, answer = data.get("question", ""), data.get("answer", "")
                if not isinstance(question, str) or not isinstance(answer, str):
                    raise ValueError("The question and answer must be text.")
                question, answer = question.strip(), answer.strip()
                if len(question) > 400 or len(answer) > 6000:
                    raise ValueError("Use up to 400 characters for a question and 6,000 characters for an answer.")
                if not (question or answer):
                    raise ValueError("Enter a question or paste an AI-generated answer.")
                generator = "Pasted answer"
                if not answer:
                    answer, generator = generate_answer(question, verifier.retriever, ollama_model)
                result = verifier.analyze(answer, question)
                result["generator"] = generator
                self.send_json(200, result)
            except (UnicodeError, json.JSONDecodeError):
                self.send_json(400, {"error": "The request contained invalid JSON."})
            except ValueError as error:
                self.send_json(400, {"error": str(error)})
            except Exception as error:
                self.log_error("Analysis failed: %s", error)
                self.send_json(500, {"error": "Analysis failed. Check the terminal for details."})
    return Handler

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--nli", choices=["local", "deberta"], default="local")
    parser.add_argument("--ollama-model", help="Name of an installed model in local Ollama.")
    args = parser.parse_args()
    cards = load("data/corpus.json")
    model = load("artifacts/model.json")
    try:
        transformer = Deberta() if args.nli == "deberta" else None
    except (ImportError, OSError) as error:
        parser.exit(1, f"Could not load DeBERTa. Install requirements-transformer.txt and allow the checkpoint download.\n{error}\n")
    verifier = Verifier(Retriever(cards), LinearModel(model["nli"]), LinearModel(model["reliability"]), transformer)
    with ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(verifier, cards, args.ollama_model)) as server:
        print(f"VeriMind is ready at http://127.0.0.1:{server.server_port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass

if __name__ == "__main__":
    main()
