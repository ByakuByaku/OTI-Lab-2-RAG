"""Стадия 1 — Ingestion: PDF/DOCX -> текст -> реестр documents в Postgres."""
import argparse
import hashlib
import re
from pathlib import Path
from pypdf import PdfReader

from common import connect

import pytesseract
from pdf2image import convert_from_path

def read_pdf(path):
    pages = []
    for i, p in enumerate(PdfReader(path).pages):
        text = (p.extract_text() or "").strip()
        if len(text) < 50:                       # страница-скан -> OCR
            img = convert_from_path(path, dpi=200, first_page=i + 1, last_page=i + 1)[0]
            text = pytesseract.image_to_string(img, lang="rus").strip()
        if len(text) >= 50:                      # страницы с одними штампами пропускаем
            pages.append(text)
    return "\n".join(pages)


def clean(text):
    text = text.replace("\r", "").replace("\u00a0", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--folder", default="/app/docs")
    args = ap.parse_args()

    with connect() as conn, conn.cursor() as cur:
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS documents (
                doc_id    int PRIMARY KEY,
                filename  text NOT NULL,
                title     text,
                doc_type  text,
                n_chars   int,
                sha256    text,
                loaded_at timestamptz DEFAULT now(),
                text      text
            )
            """
        )
        loaded = skipped = 0
        for path in sorted(Path(args.folder).iterdir()):
            ext = path.suffix.lower().lstrip(".")
            head = path.name.split("-", 1)[0]
            if ext not in ("pdf") or not head.isdigit():
                continue                      # пропускаем всё, что не NN-название.pdf|docx
            doc_id = int(head)
            sha = hashlib.sha256(path.read_bytes()).hexdigest()
            cur.execute("SELECT sha256 FROM documents WHERE doc_id = %s", (doc_id,))
            row = cur.fetchone()
            if row and row[0] == sha:
                skipped += 1
                print(f"[ingest] {path.name}: не изменился, пропуск")
                continue
            if ext=="pdf":
                text = clean(read_pdf(path))
            title = text.split("\n")[0][:100]
            cur.execute(
                """
                INSERT INTO documents (doc_id, filename, title, doc_type, n_chars, sha256, text)
                VALUES (%s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (doc_id) DO UPDATE SET
                    filename = EXCLUDED.filename, title = EXCLUDED.title,
                    doc_type = EXCLUDED.doc_type, n_chars = EXCLUDED.n_chars,
                    sha256 = EXCLUDED.sha256, text = EXCLUDED.text, loaded_at = now()
                """,
                (doc_id, path.name, title, ext, len(text), sha, text),
            )
            loaded += 1
            print(f"[ingest] {path.name}: {ext}, {len(text)} символов")
        print(f"[ingest] готово: загружено {loaded}, пропущено {skipped}")


if __name__ == "__main__":
    main()