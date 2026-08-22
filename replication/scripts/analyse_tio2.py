"""Analyse generated TiO2 polymorphs against the known ones (paper's TiO2 section).

Two outputs:
  1. Recovery test  - does StructureMatcher match any generated structure to the
     known rutile / anatase / brookite / TiO2-B reference structures?
  2. Fig-3d-style t-SNE of CrystalNN fingerprints, generated vs known, which is
     the paper's own way of showing structural similarity (ref. 37).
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
from sklearn.manifold import TSNE

from pymatgen.core import Structure
from pymatgen.analysis.structure_matcher import StructureMatcher
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
from matminer.featurizers.site import CrystalNNFingerprint
from matminer.featurizers.structure import SiteStatsFingerprint

warnings.filterwarnings("ignore")
RES = Path(__file__).resolve().parents[1] / 'results' / 'tio2'

# Mineral names for the MP TiO2 polymorphs present in MP-40
NAMES = {
    "mp-2657": "rutile",
    "mp-390": "anatase",
    "mp-1840": "brookite",
    "mp-554278": "TiO2-B",
    "mp-1439": "columbite-type",
    "mp-430": "TiO2 (P2_1/c)",
    "mp-9173": "TiO2 (Pnma)",
}


def main():
    gen_files = sorted(glob.glob(str(RES / "gen" / "*.cif")))
    gen = [Structure.from_file(f) for f in gen_files]
    print(f"generated structures: {len(gen)}")

    known_df = pd.read_csv(RES / "known_tio2.csv")
    known, klabel = [], []
    for _, r in known_df.iterrows():
        known.append(Structure.from_str(r["cif"], fmt="cif"))
        klabel.append(NAMES.get(r["material_id"], r["material_id"]))
    print(f"known reference structures: {len(known)}")

    # ---- 1. recovery test -------------------------------------------------
    sm = StructureMatcher(ltol=0.3, stol=0.5, angle_tol=10)
    rows = []
    for st, lab, mid in zip(known, klabel, known_df["material_id"]):
        hits = [i for i, g in enumerate(gen) if sm.fit(st, g)]
        rmsd = None
        if hits:
            ds = [sm.get_rms_dist(st, gen[i]) for i in hits]
            ds = [d[0] for d in ds if d is not None]
            rmsd = round(float(min(ds)), 4) if ds else None
        rows.append({"material_id": mid, "polymorph": lab,
                     "n_matches": len(hits), "best_rms": rmsd})
        print(f"  {lab:<16} matches: {len(hits):>3}   best RMS: {rmsd}")
    rec = pd.DataFrame(rows)
    rec.to_csv(RES / "recovery.csv", index=False)
    n_rec = int((rec.n_matches > 0).sum())
    print(f"RECOVERED {n_rec}/{len(known)} known polymorphs")

    # ---- space group distribution of generated ----------------------------
    sgs = []
    for g in gen:
        try:
            sgs.append(SpacegroupAnalyzer(g, symprec=0.3).get_space_group_symbol())
        except Exception:
            sgs.append("P1")
    pd.Series(sgs).value_counts().to_csv(RES / "gen_spacegroups.csv")

    # ---- 2. CrystalNN fingerprint t-SNE -----------------------------------
    ssf = SiteStatsFingerprint(
        CrystalNNFingerprint.from_preset("ops", distance_cutoffs=None, x_diff_weight=0),
        stats=("mean", "std_dev", "minimum", "maximum"),
    )
    feats, keep_lab, keep_kind = [], [], []
    for st, kind, lab in ([(s, "generated", None) for s in gen] +
                          [(s, "known", l) for s, l in zip(known, klabel)]):
        try:
            feats.append(ssf.featurize(st))
            keep_kind.append(kind)
            keep_lab.append(lab)
        except Exception:
            continue
    X = np.array(feats)
    print("fingerprint matrix:", X.shape)
    np.save(RES / "fingerprints.npy", X)

    perp = max(5, min(30, (len(X) - 1) // 3))
    xy = TSNE(n_components=2, perplexity=perp, init="pca",
              random_state=0, max_iter=2000).fit_transform(X)

    fig, ax = plt.subplots(figsize=(8.5, 7))
    m = np.array([k == "generated" for k in keep_kind])
    ax.scatter(xy[m, 0], xy[m, 1], s=55, c="#9DB4D0", alpha=0.75,
               edgecolors="none", label=f"Chemeleon generated (n={m.sum()})")
    ax.scatter(xy[~m, 0], xy[~m, 1], s=260, c="#C44E52", marker="*",
               edgecolors="black", linewidths=0.7,
               label=f"Known MP polymorphs (n={(~m).sum()})", zorder=5)
    for i in np.where(~m)[0]:
        ax.annotate(keep_lab[i], (xy[i, 0], xy[i, 1]), fontsize=9,
                    fontweight="bold", xytext=(6, 6),
                    textcoords="offset points", zorder=6)
    ax.set_title("TiO$_2$ polymorphs: t-SNE of CrystalNN fingerprints\n"
                 "(reproduction of the paper's TiO$_2$ analysis)",
                 fontsize=12, fontweight="bold")
    ax.set_xticks([]); ax.set_yticks([])
    ax.legend(frameon=False, fontsize=10, loc="best")
    fig.tight_layout()
    fig.savefig(RES.parent / "fig_tio2_tsne.png", dpi=200, bbox_inches="tight")
    print("saved fig_tio2_tsne.png")

    json.dump({"n_generated": len(gen), "n_known": len(known),
               "n_recovered": n_rec}, open(RES / "summary.json", "w"), indent=2)


if __name__ == "__main__":
    main()
