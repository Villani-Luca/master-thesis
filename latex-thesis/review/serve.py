"""Server locale per rileggere main.pdf e salvare le note di revisione.

Uso (dalla radice del repo o da qualunque cartella):
    python latex-thesis/review/serve.py            # apre il browser su http://127.0.0.1:8765
    python latex-thesis/review/serve.py --port 9000 --no-browser

Serve la cartella latex-thesis/ solo su 127.0.0.1. Le note vengono salvate in
review/notes.json (dati) e review/notes.md (versione leggibile, comoda da passare
a Claude per applicare le modifiche ai .tex).

Collegamento con gli agenti: il pulsante "Invia a …" aggiunge una riga a review/inbox.log con il
destinatario scelto ("to": "claude" o "codex"); l'agente indicato la vede (review/agent.py wait) e
risponde nota per nota in review/replies.json, che la pagina rilegge ogni 4 secondi.

File allegati: ogni nota può portare dei file (appunti .md/.txt, PDF, immagini, tabelle...).
"Allega file…" li carica in review/attachments/ e la nota ne registra il percorso
(campo "files" in notes.json, riga "Allegati" in notes.md), così Claude li legge mentre lavora.
"""
from __future__ import annotations

import argparse
import base64
import binascii
import json
import re
import os
import tempfile
import threading
import time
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
ATTACH_DIR = REVIEW_DIR / "attachments"
MAX_FILE = 25 * 1024 * 1024
MAX_BODY = MAX_FILE * 4 // 3 + 64 * 1024  # file in base64 dentro il JSON


def safe_name(name: str) -> str:
    """Nome del file senza cartelle né caratteri strani, con la sua estensione."""
    name = Path(str(name).replace("\\", "/")).name
    stem, dot, ext = name.rpartition(".")
    if not dot:
        stem, ext = name, ""
    stem = re.sub(r"[^\w\-]+", "-", stem, flags=re.UNICODE).strip("-.")[:80] or "file"
    ext = re.sub(r"[^A-Za-z0-9]+", "", ext)[:10]
    return f"{stem}.{ext}" if ext else stem


def store_attachment(name: str, data: bytes) -> Path:
    ATTACH_DIR.mkdir(exist_ok=True)
    base = safe_name(name)
    stem, dot, ext = base.rpartition(".")
    if not dot:
        stem, ext = base, ""
    target = ATTACH_DIR / base
    i = 2
    while target.exists():
        if target.read_bytes() == data:  # stesso file già caricato: riusalo
            return target
        target = ATTACH_DIR / (f"{stem}-{i}.{ext}" if ext else f"{stem}-{i}")
        i += 1
    target.write_bytes(data)
    return target


def atomic_write(path: Path, text: str) -> None:
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name, suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
            f.write(text)
        for attempt in range(40):  # on Windows the rename fails while another process is reading the file
            try:
                os.replace(tmp, path)
                break
            except PermissionError:
                if attempt == 39:
                    raise
                time.sleep(0.05)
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
            reader = REVIEW_DIR / "reader.html"
            self._json({
                "mtime": PDF.stat().st_mtime if PDF.exists() else None,
                "reader": reader.stat().st_mtime if reader.exists() else None,
            })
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
        route = self.path.split("?", 1)[0]
        if route == "/api/attach":
            self._attach()
            return
        if route != "/api/send":
            self.send_error(404)
            return
        payload = self._read_json()
        if not isinstance(payload, dict):
            return
        ids = [str(i) for i in payload.get("ids", []) if isinstance(i, (str, int))][:1000]
        to = re.sub(r"[^a-z0-9_-]", "", str(payload.get("to") or "claude").lower())[:20] or "claude"
        line = json.dumps({"event": "send", "to": to, "at": str(payload.get("at", "")), "open": len(ids), "ids": ids})
        with INBOX.open("a", encoding="utf-8", newline="\n") as f:
            f.write(line + "\n")
        print(f"INVIO A {to.upper()}: {len(ids)} note aperte", flush=True)
        self._json({"ok": True})

    def _attach(self) -> None:
        payload = self._read_json()
        if not isinstance(payload, dict):
            return
        try:
            data = base64.b64decode(str(payload.get("data", "")), validate=True)
        except (binascii.Error, ValueError):
            self.send_error(400)
            return
        if not data or len(data) > MAX_FILE:
            self.send_error(413)
            return
        target = store_attachment(str(payload.get("name") or "file"), data)
        rel = target.relative_to(ROOT).as_posix()
        print(f"ALLEGATO: {rel} ({len(data) // 1024} KB)", flush=True)
        self._json({"ok": True, "path": rel, "name": str(payload.get("name") or target.name), "size": len(data)})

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
