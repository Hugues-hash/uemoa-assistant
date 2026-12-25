# Compares three ways of finding the right passage for 40 test questions.
# Each question was written by hand from one passage, in different words, and that passage is the answer to find.
# Hit@k: share of questions where that passage is in the top k. MRR: mean of 1 / rank of that passage.
import json, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from core import retrieval, semantic

questions = json.loads((ROOT / "eval" / "questions.json").read_text(encoding="utf-8"))
n = len(retrieval.index()[0])


def rank_of(scores, gold):
    # position of the gold passage when passages are sorted by score (1 = first)
    return int((scores > scores[gold]).sum()) + 1


def rrf(*score_lists):
    return retrieval.rrf(score_lists)


rows = {"TF-IDF": [], "Transformer": [], "Hybride (RRF)": [], "Hybride + reclassement": []}
chunks = retrieval.index()[0]
t_rerank = []
TOP = int(sys.argv[1]) if len(sys.argv) > 1 else 12
t_dense = []
for item in questions:
    s_tfidf = retrieval.tfidf_scores(item["q"])
    t = time.time(); s_dense = semantic.scores(item["q"], n); t_dense.append(time.time() - t)
    for name, s in [("TF-IDF", s_tfidf), ("Transformer", s_dense), ("Hybride (RRF)", rrf(s_tfidf, s_dense))]:
        rows[name].append(rank_of(s, item["gold"]))
    # re-rank the TOP best hybrid passages with the cross-encoder; passages outside the TOP keep their order behind
    h = rrf(s_tfidf, s_dense); top = np.argsort(-h)[:TOP]
    t = time.time(); rr = semantic.rerank(item["q"], [chunks[i]["title"] + ". " + chunks[i]["text"] for i in top]); t_rerank.append(time.time() - t)
    final = h.copy(); final[top] = 10 + rr   # any re-ranked passage stays above the rest
    rows["Hybride + reclassement"].append(rank_of(final, item["gold"]))

out = []
for name, ranks in rows.items():
    r = np.array(ranks)
    out.append({"methode": name, "hit@1": round((r <= 1).mean(), 3), "hit@5": round((r <= 5).mean(), 3),
                "hit@10": round((r <= 10).mean(), 3), "MRR": round((1 / r).mean(), 3)})
    print(out[-1])
print("rerank time, median s:", round(float(np.median(t_rerank[1:])), 2))
print("dense query time, median s:", round(float(np.median(t_dense[1:])), 3))
(ROOT / "eval" / "results.json").write_text(json.dumps({"n_questions": len(questions), "n_passages": n, "results": out, "ranks": rows}, indent=1), encoding="utf-8")
