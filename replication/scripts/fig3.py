"""Reproduce Fig. 3a, 3c and 3d in the paper's own visual format.

3a  Box plot of the composition-matching ratio as a function of the number of
    atoms, binned at 10/20/30/40 as in the paper.
3c  t-SNE of composition embeddings - "averaging element embeddings using Magpie,
    which provides a 22-dimensional representation for each element". Reproduced
    with matminer's Magpie preset restricted to the mean statistic (22 dims).
3d  t-SNE of CrystalNN fingerprints for the same structures.

Both scatter plots follow the paper's layout: train as a grey background cloud,
test as black stars, generated as coloured points, and generated points that sit
far from the test distribution highlighted as "non-overlapping".

Note on scope: the paper's panels also carry a Baseline BERT arm. That model is a
separately trained checkpoint which the authors did not release, so only the
Crystal CLIP arm is reproduced here.
"""

import glob
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler

from pymatgen.core import Structure, Composition
from matminer.featurizers.composition import ElementProperty
from matminer.featurizers.site import CrystalNNFingerprint
from matminer.featurizers.structure import SiteStatsFingerprint

warnings.filterwarnings("ignore")

R = Path(__file__).resolve().parents[1]
TS = R / "results" / "testset"
OUT = R / "results"

N_TRAIN_COMP, N_TEST_COMP = 3000, 708      # cheap: composition only
N_TRAIN_STRUCT, N_TEST_STRUCT, N_GEN_STRUCT = 400, 250, 400   # expensive: CrystalNN

# paper's colour language
C_TRAIN, C_TEST, C_GEN, C_OUT = "#C8C8C8", "#1A1A1A", "#2CA02C", "#8B2E2E"


# ----------------------------------------------------------------- 3a
def fig3a():
    recs = [json.loads(l) for l in
            (TS / "records.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    df = pd.DataFrame(recs)
    df.to_csv(TS / "records.csv", index=False)

    bins = [10, 20, 30, 40]
    data = [df[df.bin == b].ratio.values for b in bins]

    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    bp = ax.boxplot(data, positions=range(len(bins)), widths=0.55,
                    patch_artist=True, medianprops=dict(color="black", lw=1.3),
                    whiskerprops=dict(color="black"), capprops=dict(color="black"),
                    boxprops=dict(edgecolor="black", lw=1.0))
    for patch in bp["boxes"]:
        patch.set_facecolor(C_GEN)
    for i, d in enumerate(data):
        x = np.random.default_rng(i).normal(i, 0.055, len(d))
        ax.plot(x, d, "o", ms=3.5, color="#14532d", alpha=0.55, zorder=3)

    ax.set_xticks(range(len(bins)))
    ax.set_xticklabels([str(b) for b in bins])
    ax.set_xlabel("Number of atoms", fontsize=11)
    ax.set_ylabel("Composition matching", fontsize=11)
    ax.set_title("General Text", fontsize=12)
    ax.set_ylim(-0.03, 1.05)
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, fc=C_GEN, ec="black")],
              labels=["Crystal CLIP"], fontsize=9, loc="upper right")
    fig.tight_layout()
    fig.savefig(OUT / "fig3a_composition_matching.png", dpi=220, bbox_inches="tight")
    print("saved fig3a")
    for b, d in zip(bins, data):
        print(f"  <={b:>2} atoms: n={len(d):>3}  median={np.median(d):.2f}  mean={d.mean():.2f}")
    return df


# ------------------------------------------------------- shared helpers
def nonoverlapping(gen_X, test_X, pct=90):
    """Generated points further from the test set than the test set's own spread."""
    def nn(A, B):
        d = ((A[:, None, :] - B[None, :, :]) ** 2).sum(-1)
        return np.sqrt(d.min(1))
    tt = ((test_X[:, None, :] - test_X[None, :, :]) ** 2).sum(-1)
    np.fill_diagonal(tt, np.inf)
    thresh = np.percentile(np.sqrt(tt.min(1)), pct)
    return nn(gen_X, test_X) > thresh


def scatter_panel(ax, xy, kinds, flags, title):
    m_tr = kinds == "train"
    m_te = kinds == "test"
    m_ge = kinds == "gen"
    ax.scatter(xy[m_tr, 0], xy[m_tr, 1], s=7, c=C_TRAIN, alpha=.55,
               edgecolors="none", zorder=1)
    ax.scatter(xy[m_ge, 0], xy[m_ge, 1], s=26, c=C_GEN, alpha=.75,
               edgecolors="none", zorder=2)
    ax.scatter(xy[m_te, 0], xy[m_te, 1], s=34, c="none", marker="*",
               edgecolors=C_TEST, linewidths=.7, zorder=3)
    gi = np.where(m_ge)[0]
    out = gi[flags]
    ax.scatter(xy[out, 0], xy[out, 1], s=30, c=C_OUT, alpha=.9,
               edgecolors="black", linewidths=.5, zorder=4)
    ax.set_title(title, fontsize=12, color="#1f3864")
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_linewidth(.8)


def legend_handles():
    return [
        Line2D([], [], marker="o", ls="", ms=4, mfc=C_TRAIN, mec="none", label="Train"),
        Line2D([], [], marker="*", ls="", ms=8, mfc="none", mec=C_TEST, label="Test"),
        Line2D([], [], marker="o", ls="", ms=6, mfc=C_GEN, mec="none", label="Crystal CLIP"),
        Line2D([], [], marker="o", ls="", ms=6, mfc=C_OUT, mec="black", label="Non-overlapping"),
    ]


# ----------------------------------------------------------------- 3c
def fig3c():
    ep = ElementProperty.from_preset("magpie")
    ep.stats = ["mean"]          # 22-dim, one averaged Magpie vector per composition

    train = pd.read_csv(R.parent / "chemeleon/data/mp-40/train.csv").sample(
        N_TRAIN_COMP, random_state=0)
    test = pd.read_csv(R.parent / "chemeleon/data/mp-40/test.csv").head(N_TEST_COMP)

    def feat(comps):
        out, keep = [], []
        for c in comps:
            try:
                out.append(ep.featurize(Composition(c)))
                keep.append(True)
            except Exception:
                keep.append(False)
        return np.array(out)

    Xtr = feat(train.composition)
    Xte = feat(test.composition)

    gen_files = sorted(glob.glob(str(TS / "gen" / "*.cif")))
    gcomp = []
    for f in gen_files:
        try:
            gcomp.append(Structure.from_file(f).composition.reduced_formula)
        except Exception:
            pass
    Xge = feat(gcomp)
    print("3c shapes", Xtr.shape, Xte.shape, Xge.shape)

    X = np.vstack([Xtr, Xte, Xge])
    kinds = np.array(["train"] * len(Xtr) + ["test"] * len(Xte) + ["gen"] * len(Xge))
    Xs = StandardScaler().fit_transform(X)
    flags = nonoverlapping(Xs[kinds == "gen"], Xs[kinds == "test"])
    xy = TSNE(2, perplexity=30, init="pca", random_state=0, max_iter=1500).fit_transform(Xs)
    return xy, kinds, flags, float(flags.mean())


# ----------------------------------------------------------------- 3d
def fig3d():
    ssf = SiteStatsFingerprint(
        CrystalNNFingerprint.from_preset("ops", distance_cutoffs=None, x_diff_weight=0),
        stats=("mean", "std_dev", "minimum", "maximum"))

    def feat_struct(structs):
        out = []
        for s in structs:
            try:
                out.append(ssf.featurize(s))
            except Exception:
                pass
        return np.array(out)

    rng = np.random.default_rng(0)
    tr = pd.read_csv(R.parent / "chemeleon/data/mp-40/train.csv").sample(N_TRAIN_STRUCT, random_state=0)
    te = pd.read_csv(R.parent / "chemeleon/data/mp-40/test.csv").head(N_TEST_STRUCT)
    Str = [Structure.from_str(c, fmt="cif") for c in tr.cif]
    Ste = [Structure.from_str(c, fmt="cif") for c in te.cif]

    gf = sorted(glob.glob(str(TS / "gen" / "*.cif")))
    if len(gf) > N_GEN_STRUCT:
        gf = [gf[i] for i in rng.permutation(len(gf))[:N_GEN_STRUCT]]
    Sge = [Structure.from_file(f) for f in gf]

    print("3d featurising", len(Str), len(Ste), len(Sge), "structures ...", flush=True)
    Xtr, Xte, Xge = feat_struct(Str), feat_struct(Ste), feat_struct(Sge)
    print("3d shapes", Xtr.shape, Xte.shape, Xge.shape)

    X = np.vstack([Xtr, Xte, Xge])
    kinds = np.array(["train"] * len(Xtr) + ["test"] * len(Xte) + ["gen"] * len(Xge))
    Xs = StandardScaler().fit_transform(np.nan_to_num(X))
    flags = nonoverlapping(Xs[kinds == "gen"], Xs[kinds == "test"])
    xy = TSNE(2, perplexity=30, init="pca", random_state=0, max_iter=1500).fit_transform(Xs)
    return xy, kinds, flags, float(flags.mean())


def main():
    fig3a()
    xy_c, k_c, f_c, frac_c = fig3c()
    xy_d, k_d, f_d, frac_d = fig3d()

    fig, axes = plt.subplots(1, 2, figsize=(12.4, 6.0))
    scatter_panel(axes[0], xy_c, k_c, f_c, "t-SNE of Composition Embeddings")
    scatter_panel(axes[1], xy_d, k_d, f_d, "t-SNE of CrystalNN Fingerprint Embeddings")
    axes[0].legend(handles=legend_handles(), fontsize=8.5, loc="upper left",
                   frameon=True, framealpha=.95)
    axes[1].legend(handles=legend_handles(), fontsize=8.5, loc="upper left",
                   frameon=True, framealpha=.95)
    fig.text(0.085, 0.955, "c", fontsize=15, fontweight="bold")
    fig.text(0.545, 0.955, "d", fontsize=15, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(OUT / "fig3cd_tsne.png", dpi=220, bbox_inches="tight")
    print("saved fig3cd")
    print(f"non-overlapping fraction  composition: {frac_c:.3f}   CrystalNN: {frac_d:.3f}")
    json.dump({"nonoverlap_composition": frac_c, "nonoverlap_crystalnn": frac_d},
              open(OUT / "fig3cd_summary.json", "w"), indent=2)


if __name__ == "__main__":
    main()
