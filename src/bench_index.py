"""Бенчмарк индексов pgvector на синтетических кластерных векторах: seqscan vs HNSW vs IVFFlat."""
import argparse
import time

import numpy as np

from common import DIM, connect, vec_str


def run(cur, vec, k, setup=None):
    if setup:
        cur.execute(setup)
    t0 = time.perf_counter()
    cur.execute("SELECT id FROM bench ORDER BY embedding <=> %s::vector LIMIT %s", (vec, k))
    ids = [r[0] for r in cur.fetchall()]
    return (time.perf_counter() - t0) * 1000, ids


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n", type=int, default=30000)
    ap.add_argument("--nq", type=int, default=30)
    ap.add_argument("--k", type=int, default=20)
    args = ap.parse_args()

    rng = np.random.default_rng(42)
    nc = max(20, args.n // 100)
    cent = rng.standard_normal((nc, DIM)).astype(np.float32)
    cent /= np.linalg.norm(cent, axis=1, keepdims=True)

    def around(base):
        noise = rng.standard_normal(base.shape).astype(np.float32)
        noise /= np.linalg.norm(noise, axis=1, keepdims=True)
        pts = base + 0.5 * noise
        return pts / np.linalg.norm(pts, axis=1, keepdims=True)

    arr = around(cent[rng.integers(0, nc, args.n)])
    queries = [vec_str(r) for r in around(cent[rng.integers(0, nc, args.nq)])]

    with connect() as conn, conn.cursor() as cur:
        cur.execute("DROP TABLE IF EXISTS bench")
        cur.execute(f"CREATE TABLE bench (id serial PRIMARY KEY, embedding vector({DIM}))")
        with cur.copy("COPY bench (embedding) FROM STDIN") as cp:
            for r in arr:
                cp.write_row((vec_str(r),))
        cur.execute("ANALYZE bench")

        rows = []
        gold, times = [], []
        for v in queries:
            ms, ids = run(cur, v, args.k)
            times.append(ms)
            gold.append(ids)
        rows.append(("точный перебор (seqscan)", "-", sum(times) / len(times), 1.0))

        t0 = time.perf_counter()
        cur.execute("CREATE INDEX bench_hnsw ON bench USING hnsw "
                    "(embedding vector_cosine_ops) WITH (m = 16, ef_construction = 64)")
        print(f"[bench] HNSW построен за {time.perf_counter() - t0:.1f} с")
        for ef in (10, 40, 100):
            t, rec = [], []
            for v, g in zip(queries, gold):
                ms, ids = run(cur, v, args.k, f"SET hnsw.ef_search = {ef}")
                t.append(ms)
                rec.append(len(set(ids) & set(g)) / len(g))
            rows.append(("HNSW", f"ef_search={ef}", sum(t) / len(t), sum(rec) / len(rec)))
        cur.execute("DROP INDEX bench_hnsw")

        t0 = time.perf_counter()
        cur.execute("CREATE INDEX bench_ivf ON bench USING ivfflat "
                    "(embedding vector_cosine_ops) WITH (lists = 100)")
        print(f"[bench] IVFFlat построен за {time.perf_counter() - t0:.1f} с")
        for probes in (1, 10):
            t, rec = [], []
            for v, g in zip(queries, gold):
                ms, ids = run(cur, v, args.k, f"SET ivfflat.probes = {probes}")
                t.append(ms)
                rec.append(len(set(ids) & set(g)) / len(g))
            rows.append(("IVFFlat", f"probes={probes}", sum(t) / len(t), sum(rec) / len(rec)))
        cur.execute("DROP INDEX bench_ivf")

    print(f"\n| метод | параметр | время, мс | recall@{args.k} |\n|---|---|---|---|")
    for name, par, ms, rec in rows:
        print(f"| {name} | {par} | {ms:.2f} | {rec:.3f} |")


if __name__ == "__main__":
    main()