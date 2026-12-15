"""Crea lo zip da mandare a chi rilegge la tesi (es. la relatrice).

Uso:
    python latex-thesis/review/build_share.py

Lo zip contiene:
  - Revisione_tesi.html: il lettore con il PDF incorporato. Si apre con un doppio clic, senza server,
    senza il pulsante "Invia a Claude" e senza le note già scritte (le note vivono nel browser di chi apre il file);
  - il PDF della tesi, per leggerlo o stamparlo a parte;
  - ISTRUZIONI.txt.
Serve una connessione a Internet: la libreria che disegna il PDF (pdf.js) viene caricata da cdn.jsdelivr.net.
Le note tornano indietro come file .json (Esporta -> Scarica backup), da importare nel lettore con
Esporta -> Importa backup, oppure come .md.
"""
from __future__ import annotations

import argparse
import base64
import json
import zipfile
from datetime import date
from pathlib import Path

REVIEW_DIR = Path(__file__).resolve().parent
ROOT = REVIEW_DIR.parent
OUT_DIR = REVIEW_DIR / "share"

INSTRUCTIONS = """Revisione della tesi di Luca Villani
====================================

1. Estrarre tutti i file dallo zip.
2. Aprire "Revisione_tesi.html" con un doppio clic (Chrome, Edge, Firefox o Safari).
   Serve la connessione a Internet: la pagina carica la libreria che visualizza il PDF.

Commentare
- Su una frase: selezionarla col mouse, premere "Commenta" (o il tasto N), scrivere il commento
  nel riquadro che compare e salvare con "Commenta" (o Ctrl+Invio).
- Su un punto qualsiasi (figure, tabelle, formule): premere "Nota in un punto" (o il tasto P)
  e fare clic sul punto della pagina.
- I commenti compaiono nel pannello a destra, dove si possono modificare, classificare
  (correzione, riformulare, verificare, ...), segnare come risolti o eliminare.
  Un clic su un passaggio evidenziato riapre il suo commento.

I commenti restano salvati nel browser anche chiudendo la pagina, purché si riapra lo stesso
file con lo stesso browser.

Inviare i commenti
- Menu "Esporta" -> "Scarica backup (.json)" e inviare il file ottenuto.
  (In alternativa "Scarica note (.md)", una versione leggibile.)
"""


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pdf", type=Path, default=ROOT / "main.pdf")
    ap.add_argument("--name", default="Tesi_Luca_Villani.pdf", help="nome del PDF nello zip e nelle note")
    args = ap.parse_args()

    html = (REVIEW_DIR / "reader.html").read_text(encoding="utf-8")
    pdf = args.pdf.read_bytes()
    share = {"name": args.name, "pdf": base64.b64encode(pdf).decode("ascii")}
    marker = '<script type="module">'
    assert html.count(marker) == 1, "reader.html: script del lettore non trovato"
    html = html.replace(marker, f"<script>window.REVIEW_SHARE = {json.dumps(share)};</script>\n{marker}", 1)

    OUT_DIR.mkdir(exist_ok=True)
    out = OUT_DIR / f"Revisione_tesi_Villani_{date.today():%Y-%m-%d}.zip"
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED) as z:
        z.writestr("Revisione_tesi.html", html)
        z.writestr(args.name, pdf)
        z.writestr("ISTRUZIONI.txt", INSTRUCTIONS.replace("\n", "\r\n"))
    print(f"{out}  ({out.stat().st_size / 1e6:.1f} MB, PDF di {len(pdf) / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
