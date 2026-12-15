"""Server locale per rileggere main.pdf e salvare le note di revisione.

Uso (dalla radice del repo o da qualunque cartella):
    python latex-thesis/review/serve.py            # apre il browser su http://127.0.0.1:8765
    python latex-thesis/review/serve.py --port 9000 --no-browser

Serve la cartella latex-thesis/ solo su 127.0.0.1. Le note vengono salvate in
review/notes.json (dati) e review/notes.md (versione leggibile, comoda da passare
a Claude per applicare le modifiche ai .tex).

Collegamento con una sessione di Claude Code: il pulsante "Invia a Claude" aggiunge una
riga a review/inbox.log (e la stampa su stdout), che la sessione tiene sotto controllo;
Claude risponde nota per nota in review/replies.json, che la pagina rilegge ogni 4 secondi.
"""
from __future__ import annotations

import argparse
import json
import os
import tempfile
import threading
import webbrowser
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

REVIEW_DIR = Path(__file__).resolve().parent
ROOT = REVIEW_DIR.parent
PDF = ROOT / "main.pdf"
NOTES_JSON = REVIEW_DIR / "notes.json"
NOTES_MD = REVIEW_DIR / "notes.md"
INBOX = REVIEW_DIR / "inbox.log"
REPLIES = REVIEW_DIR / "replies.json"
MAX_BODY = 20 * 1024 * 1024


def atomic_write(path: Path, text: str) -> None:
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name, suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
            f.write(text)
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


class Handler(SimpleHTTPRequestHandler):
    def end_headers(self) -> None:
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def log_request(self, code="-", size="-") -> None:  # registra solo gli errori
        if str(getattr(code, "value", code)).startswith(("4", "5")):
            super().log_request(code, size)

    def _json(self, obj, code: int = 200) -> None:
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        path = self.path.split("?", 1)[0]
        if path in ("/", "/review", "/review/"):
            self.send_response(302)
            self.send_header("Location", "/review/reader.html")
            self.end_headers()
            return
        if path == "/api/notes":
            if NOTES_JSON.exists():
                data = json.loads(NOTES_JSON.read_text(encoding="utf-8"))
            else:
                data = {"notes": []}
            self._json(data)
            return
        if path == "/api/replies":
            data = {"replies": {}}
            if REPLIES.exists():
                try:
                    data = json.loads(REPLIES.read_text(encoding="utf-8"))
                except ValueError:  # file in scrittura: riprova al giro dopo
                    self.send_error(503)
                    return
            self._json(data)
            return
        if path == "/api/pdfinfo":
            self._json({"mtime": PDF.stat().st_mtime if PDF.exists() else None})
            return
        super().do_GET()

    def _read_json(self):
        # Content-Type JSON obbligatorio: un sito esterno non può inviarlo senza preflight CORS.
        if not self.headers.get("Content-Type", "").startswith("application/json"):
            self.send_error(415)
            return None
        length = int(self.headers.get("Content-Length") or 0)
        if length <= 0 or length > MAX_BODY:
            self.send_error(413)
            return None
        try:
            return json.loads(self.rfile.read(length).decode("utf-8"))
        except (ValueError, UnicodeDecodeError):
            self.send_error(400)
            return None

    def do_POST(self) -> None:
        if self.path.split("?", 1)[0] != "/api/send":
            self.send_error(404)
            return
        payload = self._read_json()
        if not isinstance(payload, dict):
            return
        ids = [str(i) for i in payload.get("ids", []) if isinstance(i, (str, int))][:1000]
        line = json.dumps({"event": "send", "at": str(payload.get("at", "")), "open": len(ids), "ids": ids})
        with INBOX.open("a", encoding="utf-8", newline="\n") as f:
            f.write(line + "\n")
        print(f"INVIO A CLAUDE: {len(ids)} note aperte", flush=True)
        self._json({"ok": True})

    def do_PUT(self) -> None:
        if self.path.split("?", 1)[0] != "/api/notes":
            self.send_error(404)
            return
        payload = self._read_json()
        if not isinstance(payload, dict):
            return
        markdown = payload.pop("markdown", None)
        atomic_write(NOTES_JSON, json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
        if isinstance(markdown, str):
            atomic_write(NOTES_MD, markdown)
        self._json({"ok": True})


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args()

    handler = partial(Handler, directory=str(ROOT))
    server = ThreadingHTTPServer(("127.0.0.1", args.port), handler)
    url = f"http://127.0.0.1:{args.port}/review/reader.html"
    print(f"Revisione tesi: {url}")
    print(f"Note salvate in: {NOTES_JSON}  (+ notes.md)")
    print("Ctrl+C per fermare.")
    if not args.no_browser:
        threading.Timer(0.6, webbrowser.open, args=(url,)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
