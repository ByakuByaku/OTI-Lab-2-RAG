"""Стадии 2-3 — Chunking + Embedding + индексы (HNSW, GIN) в Postgres.

Запуск: python index.py --chunk-size 500 --overlap 80
Создаёт таблицу chunks_<size>; запускайте с 200, 500, 1000 для сравнения.
"""
import argparse
import re
import time

from common import DIM, connect, embed, table, vec_str


def split_sentences(text):
    parts = re.split(r"(?<=[.!?])\s+|\n+", text)
    return [p.strip() for p in parts if p.strip()]


def chunk_text(text, size, overlap):
    """Предложения -> чанки <= size символов, с перекрытием ~overlap символов."""
    units = []
    for s in split_sentences(text):
        while len(s) > size:                  # слишком длинное предложение режем окном
            units.append(s[:size])
            s = s[size - overlap:]
        units.append(s)

    chunks, cur = [], []
    for u in units:
        if cur and len(" ".join(cur)) + 1 + len(u) > size:
            chunks.append(" ".join(cur))
            tail, total = [], 0
            for x in reversed(cur):           # хвост предыдущего чанка = overlap
                if total + len(x) > overlap:
                    break
                tail.insert(0, x)
                total += len(x) + 1
            if tail and len(" ".join(tail)) + 1 + len(u) > size:
                tail = []
            cur = tail
        cur.append(u)
    if cur:
        chunks.append(" ".join(cur))
    return chunks


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--chunk-size", type=int, required=True)
    ap.add_argument("--overlap", type=int, default=80)
    args = ap.parse_args()
    tbl = table(args.chunk_size)

    with connect() as conn, conn.cursor() as cur:
        cur.execute("SELECT doc_id, text FROM documents ORDER BY doc_id")
        docs = cur.fetchall()
        if not docs:
            print("[index] таблица documents пуста — сначала запустите ingest.py")
            return

        t0 = time.perf_counter()
        rows = []
        for doc_id, text in docs:
            for i, piece in enumerate(chunk_text(text, args.chunk_size, args.overlap)):
                rows.append((doc_id, i, piece))
        print(f"[index] чанкинг: {len(rows)} чанков "
              f"(size={args.chunk_size}, overlap={args.overlap})")

        embs = embed([r[2] for r in rows])
        print(f"[index] эмбеддинги посчитаны за {time.perf_counter() - t0:.1f} с")

        cur.execute(f"DROP TABLE IF EXISTS {tbl}")
        cur.execute(
            f"""
            CREATE TABLE {tbl} (
                id          serial PRIMARY KEY,
                doc_id      int REFERENCES documents(doc_id),
                chunk_index int,
                text        text NOT NULL,
                num_chars   int,
                embedding   vector({DIM}),
                tsv         tsvector
            )
            """
        )
        cur.executemany(
            f"INSERT INTO {tbl} (doc_id, chunk_index, text, num_chars, embedding, tsv) "
            f"VALUES (%s, %s, %s, %s, %s::vector, to_tsvector('russian', %s))",
            [(d, i, p, len(p), vec_str(e), p) for (d, i, p), e in zip(rows, embs)],
        )

        t1 = time.perf_counter()
        cur.execute(
            f"CREATE INDEX {tbl}_hnsw ON {tbl} "
            f"USING hnsw (embedding vector_cosine_ops) WITH (m = 16, ef_construction = 64)"
        )
        cur.execute(f"CREATE INDEX {tbl}_gin ON {tbl} USING gin (tsv)")
        cur.execute(f"ANALYZE {tbl}")
        print(f"[index] индексы HNSW + GIN построены за {time.perf_counter() - t1:.2f} с")

        cur.execute(f"SELECT count(*), round(avg(num_chars)), max(num_chars) FROM {tbl}")
        n, avg, mx = cur.fetchone()
        print(f"[index] {tbl}: {n} чанков, средняя длина {avg}, максимум {mx} символов")


if __name__ == "__main__":
    main()