"""Quantify the Fig. 2b claim that Crystal CLIP clusters elements by chemistry.

The paper argues this visually. A number is more defensible, so we measure how
often an element's nearest neighbours in the raw 768-d embedding space share its
chemical category, plus a silhouette score against the same labels.
"""
from pathlib import Path
import numpy as np
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import normalize

d = np.load(str(Path(__file__).resolve().parents[1] / 'results' / 'fig2b_embeddings.npz'), allow_pickle=True)
syms, cats = d["symbols"], d["cats"]


def knn_purity(emb, labels, k=5):
    X = normalize(emb)                 # cosine geometry, as used in the CLIP loss
    S = X @ X.T
    np.fill_diagonal(S, -np.inf)
    nn = np.argsort(-S, axis=1)[:, :k]
    return float(np.mean([np.mean(labels[nn[i]] == labels[i])
                          for i in range(len(labels))]))


print(f"{'model':<16}{'kNN purity (k=5)':>20}{'silhouette':>14}")
for name, key in [("Crystal CLIP", "clip"), ("Baseline BERT", "baseline")]:
    emb = d[key]
    p = knn_purity(emb, cats, k=5)
    s = silhouette_score(normalize(emb), cats, metric="cosine")
    print(f"{name:<16}{p:>20.3f}{s:>14.3f}")

rng = np.random.default_rng(0)
chance = np.mean([knn_purity(rng.normal(size=d["clip"].shape), cats, 5)
                  for _ in range(5)])
print(f"{'random chance':<16}{chance:>20.3f}")
