"""Стадия 5 — Генерация ответа по документам (Ollama), с RAG и без.

  python ask.py "сколько дней отпуска?"              # с RAG (гибридный поиск)
  python ask.py "сколько дней отпуска?" --no-rag     # чистая модель
"""
import argparse

import requests

from common import SEARCH, connect

OLLAMA_URL = "http://ollama:11434"


def chat(model, prompt):
    r = requests.post(
        f"{OLLAMA_URL}/api/chat",
        json={"model": model, "stream": False,
              "messages": [{"role": "user", "content": prompt}]},
        timeout=600,
    )
    r.raise_for_status()
    return r.json()["message"]["content"]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("question")
    ap.add_argument("--model", default="qwen2.5:1.5b")
    ap.add_argument("--mode", choices=list(SEARCH), default="hybrid")
    ap.add_argument("--size", type=int, default=500)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--no-rag", action="store_true")
    args = ap.parse_args()

    if args.no_rag:
        print(f"=== БЕЗ RAG ({args.model}) ===\n")
        print(chat(args.model, args.question))
        return

    with connect() as conn, conn.cursor() as cur:
        hits = SEARCH[args.mode](cur, args.question, args.size, args.k)
        cur.execute("SELECT doc_id, title FROM documents")
        titles = dict(cur.fetchall())

    context = "\n\n".join(
        f"[{i}] ({titles[h['doc_id']]}) {h['text']}" for i, h in enumerate(hits, 1)
    )
    prompt = (
        "Ты помощник по внутренним регламентам компании. Отвечай ТОЛЬКО по контексту ниже, "
        "коротко, и в конце укажи номера источников вида [1]. "
        "Если в контексте нет ответа — напиши «В документах ответа нет».\n\n"
        f"Контекст:\n{context}\n\nВопрос: {args.question}"
    )
    print(f"=== С RAG ({args.model}, {args.mode}, chunks_{args.size}) ===\n")
    print(chat(args.model, prompt))
    print("\n--- источники ---")
    for i, h in enumerate(hits, 1):
        print(f"[{i}] doc_id={h['doc_id']}  {titles[h['doc_id']]}  score={h['score']:.4f}")


if __name__ == "__main__":
    main()