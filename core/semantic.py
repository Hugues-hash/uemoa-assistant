# Dense search with a multilingual Transformer (sentence embeddings), run through ONNX by fastembed.
# No GPU and no PyTorch needed, so it runs on the free Streamlit server.
import threading
from functools import lru_cache
from pathlib import Path
import numpy as np

import builtins
# The loaded models live in one store for the whole server process. Streamlit can re-import this
# module when the code is updated; a store kept here would then be empty and the models would load
# a second time, which runs the free server out of memory. builtins survives those re-imports.
if not hasattr(builtins, "_uemoa_models"):
    builtins._uemoa_models = {}
    builtins._uemoa_lock = threading.Lock()
_models = builtins._uemoa_models
_LOCK = builtins._uemoa_lock   # several visitors can arrive at once: load each model only once, never in parallel
DATA = Path(__file__).resolve().parents[1] / "data"
MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


def windows(text, size=70, step=35):
    # overlapping windows of about 70 words, so nothing is cut off by the 128-token limit
    words = text.split()
    if len(words) <= size:
        return [text]
    return [" ".join(words[s:s + size]) for s in range(0, len(words) - step, step)]


def encoder(model=MODEL):
    with _LOCK:
        if model not in _models:
            from fastembed import TextEmbedding   # imported here so the app still starts if the package is missing
            _models[model] = TextEmbedding(model, threads=2)
        return _models[model]


def embed_texts(texts, model=MODEL):
    vecs = np.array(list(encoder(model).embed(texts, batch_size=32)))
    return vecs / np.linalg.norm(vecs, axis=1, keepdims=True)   # unit length, so a dot product is the cosine


@lru_cache(maxsize=2)
def window_index(model=MODEL):
    tag = model.split("/")[-1]
    vecs = np.load(DATA / f"emb_{tag}.npy").astype(np.float32)
    owner = np.load(DATA / f"emb_{tag}_owner.npy")
    return vecs, owner


def scores(query, n_passages, model=MODEL):
    # one score per passage: the best matching window inside it
    vecs, owner = window_index(model)
    sim = vecs @ embed_texts([query], model)[0]
    out = np.full(n_passages, -1.0)
    np.maximum.at(out, owner, sim)
    return out


RERANKER = "BAAI/bge-reranker-v2-m3-int8"


def reranker(model=RERANKER):
    with _LOCK:
        if model not in _models:
            from fastembed.rerank.cross_encoder import TextCrossEncoder
            _models[model] = TextCrossEncoder(model, threads=2)
        return _models[model]


def rerank(query, passages, model=RERANKER):
    # a cross-encoder reads the question and each passage together, which judges relevance better
    # than comparing two separate vectors, but it is slower, so it only re-orders a short list
    return np.array(list(reranker(model).rerank(query, passages, batch_size=2)))
