# Builds the dense (Transformer) index of the BCEAO passages.
# Each passage is cut into short overlapping windows, because the model reads at most 128 tokens.
# The window vectors are saved once here, so the app only has to embed the user's question.
import json, sys, time
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core.semantic import MODEL, windows, embed_texts, DATA

chunks = json.loads((DATA / "chunks.json").read_text(encoding="utf-8"))
model = sys.argv[1] if len(sys.argv) > 1 else MODEL
texts, owner = [], []
for i, c in enumerate(chunks):
    for w in windows(c["text"]):
        texts.append(c["title"] + ". " + w)   # the title gives the window its context
        owner.append(i)
t = time.time()
vecs = embed_texts(texts, model)
print(len(texts), "windows embedded in", round(time.time() - t), "s with", model)
tag = model.split("/")[-1]
np.save(DATA / f"emb_{tag}.npy", vecs.astype(np.float16))   # float16 halves the file size
np.save(DATA / f"emb_{tag}_owner.npy", np.array(owner, dtype=np.int32))
