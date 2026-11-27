"""Оценка retrieval: recall@1, recall@3, MRR по gold.csv для разных chunk size и режимов."""
import argparse
import csv

from common import SEARCH, connect


def doc_ranking(hits):
    seen, order = set(), []
    for h in hits:                      # чанки -> документы (порядок первого появления)
        if h["doc_id"] not in seen:
            seen.add(h["doc_id"])
            order.append(h["doc_id"])
    return order


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--gold", default="/app/gold.csv")
    ap.add_argument("--sizes", type=int, nargs="+", default=[200, 500, 1000])
    ap.add_argument("--modes", nargs="+", default=["vector", "text", "hybrid"])
    ap.add_argument("--k", type=int, default=10, help="сколько чанков брать из поиска")
    ap.add_argument("--verbose", action="store_true", help="печатать промахи")
    ap.add_argument("--out", default="/app/report/metrics.md")
    args = ap.parse_args()

    with open(args.gold, encoding="utf-8-sig") as f:
        gold = list(csv.DictReader(f))
    n = len(gold)

    lines = ["| chunk_size | режим | recall@1 | recall@3 | MRR |", "|---|---|---|---|---|"]
    with connect() as conn, conn.cursor() as cur:
        for size in args.sizes:
            for mode in args.modes:
                r1 = r3 = 0
                mrr = 0.0
                for g in gold:
                    want = int(g["doc_id"])
                    order = doc_ranking(SEARCH[mode](cur, g["question"], size, args.k))
                    if order[:1] == [want]:
                        r1 += 1
                    if want in order[:3]:
                        r3 += 1
                    if want in order:
                        mrr += 1.0 / (order.index(want) + 1)
                    if args.verbose and order[:1] != [want]:
                        print(f"  промах [{size}/{mode}]: {g['question'][:55]} "
                              f"gold={want} got={order[:3]}")
                lines.append(f"| {size} | {mode} | {r1 / n:.2f} | {r3 / n:.2f} | {mrr / n:.3f} |")

    table_md = "\n".join(lines)
    print(f"\nВопросов в gold: {n}\n")
    print(table_md)
    with open(args.out, "w", encoding="utf-8") as f:
        f.write(table_md + "\n")
    print(f"\n[eval] сохранено в {args.out}")


if __name__ == "__main__":
    main()