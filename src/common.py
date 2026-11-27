"""Общий код: подключение, эмбеддер, векторный / полнотекстовый / гибридный поиск."""
import os

import psycopg
from sentence_transformers import SentenceTransformer

DSN = os.getenv("DSN", "postgresql://postgres:postgres@db:5432/rag")
MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
DIM = 384
RRF_K = 60
_model = None

# plainto_tsquery даёт 'a & b'; меняем & на |, чтобы достаточно было ЛЮБОГО слова запроса
TSQ = "replace(plainto_tsquery('russian', %s)::text, ' & ', ' | ')::tsquery"


def connect():
    return psycopg.connect(DSN, autocommit=True)


def get_model():
    global _model
    if _model is None:
        _model = SentenceTransformer(MODEL_NAME)
    return _model


def embed(texts):
    return get_model().encode(texts, normalize_embeddings=True,
                              batch_size=32, show_progress_bar=False)


def vec_str(v):
    return "[" + ",".join(f"{x:.6f}" for x in v) + "]"


def table(size):
    return f"chunks_{int(size)}"


def _rows(cur):
    return [dict(id=r[0], doc_id=r[1], idx=r[2], text=r[3], score=float(r[4]))
            for r in cur.fetchall()]


def vector_search(cur, q, size, k=10):
    v = vec_str(embed([q])[0])
    cur.execute(
        f"SELECT id, doc_id, chunk_index, text, 1 - (embedding <=> %s::vector) "
        f"FROM {table(size)} ORDER BY embedding <=> %s::vector LIMIT %s",
        (v, v, k),
    )
    return _rows(cur)


def text_search(cur, q, size, k=10):
    cur.execute(
        f"SELECT id, doc_id, chunk_index, text, ts_rank(tsv, s.tq) "
        f"FROM {table(size)}, (SELECT {TSQ} AS tq) s "
        f"WHERE tsv @@ s.tq ORDER BY 5 DESC LIMIT %s",
        (q, k),
    )
    return _rows(cur)


def hybrid_search(cur, q, size, k=10, top_n=20):
    """dense (вектор) + sparse (полнотекст), слияние Reciprocal Rank Fusion."""
    dense = vector_search(cur, q, size, top_n)
    sparse = text_search(cur, q, size, top_n)
    scores, items = {}, {}
    for lst in (dense, sparse):
        for rank, r in enumerate(lst, 1):
            scores[r["id"]] = scores.get(r["id"], 0.0) + 1.0 / (RRF_K + rank)
            items[r["id"]] = r
    top = sorted(scores, key=scores.get, reverse=True)[:k]
    return [dict(items[i], score=scores[i]) for i in top]


SEARCH = {"vector": vector_search, "text": text_search, "hybrid": hybrid_search}