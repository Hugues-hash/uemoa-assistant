# Search over the passages of the public BCEAO documents.
# TF-IDF (word and character n-grams) merged with a multilingual Transformer, then a cross-encoder re-ranks the best passages.
import json, unicodedata
import numpy as np
from functools import lru_cache
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel
from scipy.sparse import hstack

CHUNKS = Path(__file__).resolve().parents[1] / "data" / "chunks.json"


def norm(t):
    # lower case and remove accents so "inflation", "Inflation" and "inflatión" match
    t = unicodedata.normalize("NFKD", t.lower())
    return "".join(c for c in t if not unicodedata.combining(c))


@lru_cache(maxsize=1)
def index():
    chunks = json.loads(CHUNKS.read_text(encoding="utf-8"))
    texts = [norm(c["title"] + " " + c["text"]) for c in chunks]
    words = TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True)
    chars = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, sublinear_tf=True)
    X = hstack([words.fit_transform(texts), chars.fit_transform(texts)]).tocsr()
    return chunks, words, chars, X


def tfidf_scores(query):
    # one TF-IDF similarity score per passage
    chunks, words, chars, X = index()
    q = norm(query)
    qv = hstack([words.transform([q]), chars.transform([q])]).tocsr()
    return linear_kernel(qv, X).ravel()


def rrf(score_lists, k=60):
    # reciprocal rank fusion: adds 1 / (k + rank) from each method, a standard way to merge two rankings
    n = len(score_lists[0])
    total = np.zeros(n)
    for sc in score_lists:
        ranks = np.empty(n); ranks[np.argsort(-sc)] = np.arange(1, n + 1)
        total += 1 / (k + ranks)
    return total


def search(query, k=5, doc=None, top=12, use_transformers=True):
    # 1) TF-IDF and the Transformer embeddings each score every passage, 2) the two rankings are merged,
    # 3) a multilingual cross-encoder re-orders the 12 best. See eval/ for the comparison of these steps.
    # If the Transformer models cannot load (no memory, no network), it falls back to TF-IDF alone.
    chunks = index()[0]
    s_tfidf = tfidf_scores(query)
    keep = np.array([doc is None or c["doc"] == doc for c in chunks])
    try:
        if not use_transformers:
            raise RuntimeError("TF-IDF only")
        from core import semantic
        merged = rrf([s_tfidf, semantic.scores(query, len(chunks))])
        merged[~keep] = -1
        cand = [i for i in np.argsort(-merged)[:top] if keep[i]]
        rr = semantic.rerank(query, [chunks[i]["title"] + ". " + chunks[i]["text"] for i in cand])
        order = [cand[j] for j in np.argsort(-rr)]
        return [{**chunks[i], "score": float(rr[j]), "methode": "hybride + reclassement"} for i, j in zip(order, np.argsort(-rr))][:k]
    except Exception:
        hits = []
        for i in np.argsort(-s_tfidf):
            if not keep[i]:
                continue
            if s_tfidf[i] <= 0 or len(hits) == k:
                break
            hits.append({**chunks[i], "score": float(s_tfidf[i]), "methode": "tf-idf"})
        return hits
