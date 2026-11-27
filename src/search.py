"""Поиск по чанкам. Пример:
  python search.py "как часто менять пароль" --mode hybrid --size 500 --k 3
"""
import argparse

from common import SEARCH, connect


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("query")
    ap.add_argument("--mode", choices=list(SEARCH), default="hybrid")
    ap.add_argument("--size", type=int, default=500)
    ap.add_argument("--k", type=int, default=3)
    args = ap.parse_args()

    with connect() as conn, conn.cursor() as cur:
        hits = SEARCH[args.mode](cur, args.query, args.size, args.k)

    print(f"Запрос: «{args.query}»  (режим: {args.mode}, chunks_{args.size})\n")
    for h in hits:
        print(f"doc_id={h['doc_id']}  chunk={h['id']}  score={h['score']:.4f}")
        print("   " + h["text"][:160].replace("\n", " "))
    if not hits:
        print("(ничего не найдено)")


if __name__ == "__main__":
    main()