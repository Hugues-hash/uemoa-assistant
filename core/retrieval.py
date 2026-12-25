# Search over the passages of the public BCEAO documents.
# TF-IDF with word and character n-grams: light, fast, works well in French, and needs no paid embedding API.
import json, unicodedata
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


def search(query, k=5, doc=None):
    chunks, words, chars, X = index()
    q = norm(query)
    qv = hstack([words.transform([q]), chars.transform([q])]).tocsr()
    scores = linear_kernel(qv, X).ravel()
    order = scores.argsort()[::-1]
    hits = []
    for i in order:
        if doc and chunks[i]["doc"] != doc:
            continue
        if scores[i] <= 0:
            break
        hits.append({**chunks[i], "score": float(scores[i])})
        if len(hits) == k:
            break
    return hits
