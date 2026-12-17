"""Comandi per l'agente (Codex, Claude, ...) che applica le note di revisione della tesi.

Le note le scrive il lettore (reader.html) in review/notes.json: l'agente NON deve modificarlo.
L'agente risponde nota per nota in review/replies.json, che il lettore rilegge ogni 4 secondi:
una risposta "done" chiude la nota, una "open" la lascia aperta con la domanda o la proposta.

Più agenti: nel lettore si sceglie a chi inviare ("Invia a Claude" / "Invia a Codex"); l'invio finisce in
review/inbox.log con "to": "<agente>". Ogni agente lavora solo gli invii indirizzati a lui (--agent,
default: variabile REVIEW_AGENT oppure "codex").

Uso (da qualunque cartella):
    python latex-thesis/review/agent.py wait              # aspetta il prossimo invio indirizzato a questo agente
    python latex-thesis/review/agent.py list --sent       # le note di quell'invio, con id, pagina, testo citato, commento
    python latex-thesis/review/agent.py list              # tutte le note aperte
    python latex-thesis/review/agent.py list --all        # anche le risolte
    python latex-thesis/review/agent.py show ID
    python latex-thesis/review/agent.py reply ID --done "Cosa è stato cambiato e dove"
    python latex-thesis/review/agent.py reply ID --open "Domanda o proposta per l'autore"
    python latex-thesis/review/agent.py status            # quante note aperte, con e senza risposta

Per `reply` il testo si può passare anche da stdin con "-" (utile per testi lunghi).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

REVIEW_DIR = Path(__file__).resolve().parent
ROOT = REVIEW_DIR.parent
NOTES = REVIEW_DIR / "notes.json"
REPLIES = REVIEW_DIR / "replies.json"
INBOX = REVIEW_DIR / "inbox.log"

CATS = {
    "correzione": "Correzione", "riformulare": "Riformulare", "verificare": "Verificare",
    "aggiungere": "Aggiungere", "tagliare": "Tagliare", "domanda": "Domanda",
}


def load_json(path: Path, default):
    for _ in range(5):  # il lettore riscrive notes.json in modo atomico, ma riprova se lo trova a metà
        try:
            return json.loads(path.read_text(encoding="utf-8")) if path.exists() else default
        except ValueError:
            time.sleep(0.2)
    raise SystemExit(f"{path.name} non è un JSON valido")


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


def notes() -> list[dict]:
    return load_json(NOTES, {"notes": []}).get("notes", [])


def replies() -> dict:
    data = load_json(REPLIES, {"replies": {}})
    data.setdefault("replies", {})
    return data


DEFAULT_AGENT = (os.environ.get("REVIEW_AGENT") or "codex").lower()


def event_to(ev: dict) -> str:
    return str(ev.get("to") or "claude").lower()  # gli invii vecchi, senza destinatario, erano per Claude


def last_sent_ids(agent: str) -> list[str]:
    if not INBOX.exists():
        return []
    for line in reversed(INBOX.read_text(encoding="utf-8").splitlines()):
        try:
            ev = json.loads(line)
        except ValueError:
            continue
        if ev.get("event") == "send" and event_to(ev) == agent:
            return [str(i) for i in ev.get("ids", [])]
    return []


def describe(n: dict, k: int, total: int, rep: dict | None) -> str:
    head = f"## [{k}/{total}] id={n['id']} · p. {n.get('page')} · {CATS.get(n.get('cat'), n.get('cat'))}"
    if n.get("status") == "done":
        head += " · risolta"
    out = [head]
    if n.get("section"):
        out.append(f"Sezione: {n['section']}")
    if n.get("quote"):
        out.append("Testo citato: " + " ".join(n["quote"].split()))
    elif n.get("point"):
        x, y = n["point"]
        out.append(f"Nota su un punto della pagina ({round(x * 100)}% da sinistra, {round(y * 100)}% dall'alto)")
    out.append("Commento:\n" + ((n.get("text") or "").strip() or "(nessun commento)"))
    for f in n.get("files") or []:
        out.append(f"Allegato: latex-thesis/{f.get('path')} ({f.get('name')})")
    if rep:
        out.append(f"Risposta attuale [{rep.get('status')}, {rep.get('by', '?')}]: {rep.get('text', '')}")
    return "\n".join(out)


def cmd_list(args) -> None:
    ns = notes()
    if args.sent:
        ids = last_sent_ids(args.agent)
        by_id = {n["id"]: n for n in ns}
        ns = [by_id[i] for i in ids if i in by_id]
    if not args.all:
        ns = [n for n in ns if n.get("status") != "done"]
    reps = replies()["replies"]
    if args.json:
        print(json.dumps([{**n, "reply": reps.get(n["id"])} for n in ns], ensure_ascii=False, indent=2))
        return
    if not ns:
        print("Nessuna nota da lavorare.")
        return
    print(f"{len(ns)} note. Le pagine sono quelle del PDF su cui è stata scritta la nota: "
          "ritrova il punto nei .tex dal testo citato.\n")
    for k, n in enumerate(ns, 1):
        print(describe(n, k, len(ns), reps.get(n["id"])) + "\n")


def cmd_show(args) -> None:
    n = next((x for x in notes() if x["id"] == args.id), None)
    if not n:
        raise SystemExit(f"Nota {args.id} non trovata")
    print(describe(n, 1, 1, replies()["replies"].get(args.id)))


def cmd_reply(args) -> None:
    text = sys.stdin.read() if args.text == "-" else args.text
    text = text.strip()
    if not text:
        raise SystemExit("Testo della risposta vuoto")
    ids = {n["id"] for n in notes()}
    if args.id not in ids:
        raise SystemExit(f"Nota {args.id} non trovata in notes.json")
    data = replies()
    data["replies"][args.id] = {
        "status": "open" if args.open else "done",
        "text": text,
        "by": args.by,
        "at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z",
    }
    atomic_write(REPLIES, json.dumps(data, ensure_ascii=False, indent=2) + "\n")
    print(f"Risposta salvata per {args.id} ({'open' if args.open else 'done'})")


def cmd_status(args) -> None:
    ns = [n for n in notes() if n.get("status") != "done"]
    reps = replies()["replies"]
    answered = [n for n in ns if n["id"] in reps]
    print(f"Note aperte: {len(ns)}; con risposta dell'agente: {len(answered)}; senza risposta: {len(ns) - len(answered)}")
    sent = last_sent_ids(args.agent)
    if sent:
        missing = [i for i in sent if i not in reps]
        print(f"Ultimo invio a {args.agent}: {len(sent)} note, {len(sent) - len(missing)} con risposta")


def cmd_wait(args) -> None:
    start = INBOX.stat().st_size if INBOX.exists() else 0
    deadline = time.time() + args.timeout if args.timeout else None
    while deadline is None or time.time() < deadline:
        if INBOX.exists() and INBOX.stat().st_size > start:
            with INBOX.open(encoding="utf-8") as f:
                f.seek(start)
                chunk = f.read()
            start += len(chunk.encode("utf-8"))
            for line in chunk.splitlines():
                try:
                    ev = json.loads(line)
                except ValueError:
                    continue
                if ev.get("event") == "send" and event_to(ev) == args.agent:
                    print(f"Invio dal lettore a {args.agent}: {ev.get('open')} note ({ev.get('at')}). "
                          f"Elencale con: python latex-thesis/review/agent.py list --sent")
                    return
        time.sleep(1)
    raise SystemExit("Nessun invio entro il tempo indicato")


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("list", help="elenca le note da lavorare")
    p.add_argument("--sent", action="store_true", help="solo le note dell'ultimo invio dal lettore")
    p.add_argument("--all", action="store_true", help="anche le note risolte")
    p.add_argument("--json", action="store_true", help="uscita in JSON")
    p.add_argument("--agent", default=DEFAULT_AGENT, help="destinatario degli invii (default: %(default)s)")
    p.set_defaults(func=cmd_list)
    p = sub.add_parser("show", help="mostra una nota")
    p.add_argument("id")
    p.set_defaults(func=cmd_show)
    p = sub.add_parser("reply", help="risponde a una nota (scrive replies.json)")
    p.add_argument("id")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--done", dest="text_done", metavar="TESTO", help="modifica applicata: la nota si chiude")
    g.add_argument("--open", dest="text_open", metavar="TESTO", help="serve una decisione dell'autore: la nota resta aperta")
    p.add_argument("--by", default=DEFAULT_AGENT.capitalize(), help="nome mostrato nel lettore (default: %(default)s)")
    p.set_defaults(func=cmd_reply)
    p = sub.add_parser("status", help="riepilogo")
    p.add_argument("--agent", default=DEFAULT_AGENT, help="destinatario degli invii (default: %(default)s)")
    p.set_defaults(func=cmd_status)
    p = sub.add_parser("wait", help="aspetta il prossimo invio dal lettore indirizzato a questo agente")
    p.add_argument("--agent", default=DEFAULT_AGENT, help="destinatario degli invii (default: %(default)s)")
    p.add_argument("--timeout", type=float, default=0, help="secondi (0 = senza limite)")
    p.set_defaults(func=cmd_wait)
    args = ap.parse_args()
    if args.cmd == "reply":
        args.open = args.text_open is not None
        args.text = args.text_open if args.open else args.text_done
    args.func(args)


if __name__ == "__main__":
    main()
