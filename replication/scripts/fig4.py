"""Fig. 4a and 4d.

4a  Ternary Zn-Ti-O phase diagram with compositions filtered by chemical rules.
    This needs no generative model at all - it is SMACT's electronegativity-balance
    and charge-neutrality screen applied to every Zn-Ti-O stoichiometry up to a
    maximum coefficient of 8, exactly as the repo's navigate script does.

4d  t-SNE of CrystalNN fingerprints of TiO2, coloured by energy. The paper colours
    by DFT energy above hull; we colour by MACE-MP energy above the lowest known
    polymorph, which is the same quantity at force-field accuracy and is what a
    laptop can produce. Known polymorphs are overlaid.
"""
import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from sklearn.manifold import TSNE

import itertools
from pymatgen.core import Composition, Structure
from smact.screening import smact_validity

R = Path(__file__).resolve().parents[1]
RES = R / "results"
TIO2 = RES / "tio2"
ELEMENTS = ["Zn", "Ti", "O"]
MAX_STOICH = 8


# ------------------------------------------------------------------ 4a
def fig4a():
    all_comps = []
    for amt in itertools.product(range(MAX_STOICH + 1), repeat=3):
        if max(amt) == 0:
            continue
        all_comps.append(Composition({e: a for e, a in zip(ELEMENTS, amt)}))
    valid = [c for c in all_comps if smact_validity(c.reduced_composition)]
    uniq_valid = {c.reduced_composition.alphabetical_formula for c in valid}
    print(f"4a: {len(valid)} valid of {len(all_comps)} combinations; "
          f"{len(uniq_valid)} unique reduced compositions")

    # barycentric projection: Zn bottom-left, Ti apex, O bottom-right
    def xy(c):
        f = [c.get_atomic_fraction(e) for e in ELEMENTS]
        zn, ti, o = f
        return o + ti / 2.0, ti * np.sqrt(3) / 2.0

    pts = np.array([xy(Composition(f)) for f in uniq_valid])

    fig, ax = plt.subplots(figsize=(5.6, 5.0))
    tri = np.array([[0, 0], [1, 0], [0.5, np.sqrt(3) / 2], [0, 0]])
    ax.plot(tri[:, 0], tri[:, 1], color="black", lw=1.2)
    for frac in (0.2, 0.4, 0.6, 0.8):
        ax.plot([frac / 2, 1 - frac / 2], [frac * np.sqrt(3) / 2] * 2,
                color="#DDDDDD", lw=.7, zorder=0)
        ax.plot([frac, frac + (1 - frac) / 2], [0, (1 - frac) * np.sqrt(3) / 2],
                color="#DDDDDD", lw=.7, zorder=0)
        ax.plot([1 - frac, (1 - frac) / 2], [0, (1 - frac) * np.sqrt(3) / 2],
                color="#DDDDDD", lw=.7, zorder=0)
    ax.scatter(pts[:, 0], pts[:, 1], s=30, c="#2CA02C", zorder=3,
               label="Chemical Filter", edgecolors="none")
    ax.text(0.5, np.sqrt(3) / 2 + .04, "Ti", ha="center", fontsize=13, color="#1f3864")
    ax.text(-.05, -.05, "Zn", ha="center", fontsize=13, color="#1f3864")
    ax.text(1.05, -.05, "O", ha="center", fontsize=13, color="#1f3864")
    ax.legend(fontsize=9, loc="upper right")
    ax.set_aspect("equal"); ax.axis("off")
    ax.set_title(f"Zn-Ti-O compositions passing the chemical filter\n"
                 f"({len(uniq_valid)} unique of {len(all_comps)} combinations)",
                 fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(RES / "fig4a_chemical_filter.png", dpi=220, bbox_inches="tight")
    print("saved fig4a")
    json.dump({"n_combinations": len(all_comps), "n_valid": len(valid),
               "n_unique_valid": len(uniq_valid)},
              open(RES / "fig4a_summary.json", "w"), indent=2)


# ------------------------------------------------------------------ 4d
def fig4d():
    X = np.load(TIO2 / "fingerprints.npy")          # gen rows then known rows
    en = pd.read_csv(TIO2 / "mace_energies.csv")
    gen_files = [Path(f).name for f in sorted(glob.glob(str(TIO2 / "gen" / "*.cif")))]
    n_gen = len(gen_files)
    n_known = X.shape[0] - n_gen
    print(f"4d: {n_gen} generated + {n_known} known fingerprints")

    emap = dict(zip(en.file, en.dE_relaxed))
    dE = np.array([emap.get(f, np.nan) for f in gen_files])
    ok = ~np.isnan(dE)

    xy = TSNE(2, perplexity=25, init="pca", random_state=0,
              max_iter=2000).fit_transform(np.nan_to_num(X))
    xy_gen, xy_known = xy[:n_gen], xy[n_gen:]

    known_df = pd.read_csv(TIO2 / "known_tio2.csv")
    NAMES = {"mp-2657": "rutile", "mp-390": "anatase", "mp-1840": "brookite",
             "mp-554278": "TiO2-B", "mp-1439": "columbite",
             "mp-430": "P2_1/c", "mp-9173": "Pnma"}
    klabels = [NAMES.get(m, m) for m in known_df.material_id]

    fig, ax = plt.subplots(figsize=(7.6, 6.6))
    ax.scatter(xy_gen[~ok, 0], xy_gen[~ok, 1], s=30, c="#DDDDDD",
               edgecolors="none", zorder=1)
    sc = ax.scatter(xy_gen[ok, 0], xy_gen[ok, 1], s=62, c=dE[ok], cmap="magma_r",
                    vmin=0, vmax=0.30, edgecolors="black", linewidths=.35, zorder=3)
    ax.scatter(xy_known[:, 0], xy_known[:, 1], s=230, marker="X", c="#1f3864",
               edgecolors="white", linewidths=1.0, zorder=5)
    # fan the labels out; several known polymorphs sit almost on top of each other
    offsets = [(9, 7), (-12, -16), (9, -14), (-14, 11), (11, 15), (-16, -4), (7, -22)]
    for i, l in enumerate(klabels):
        ax.annotate(l, (xy_known[i, 0], xy_known[i, 1]), fontsize=9,
                    fontweight="bold", xytext=offsets[i % len(offsets)],
                    textcoords="offset points", zorder=6,
                    bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none",
                              alpha=.75))
    cb = fig.colorbar(sc, ax=ax, fraction=.04, pad=.02)
    cb.set_label("Energy above lowest known polymorph (eV/atom, MACE-MP)", fontsize=9)
    ax.set_title("t-SNE of CrystalNN Fingerprint Embeddings of TiO$_2$",
                 fontsize=12, color="#1f3864")
    ax.set_xticks([]); ax.set_yticks([])
    ax.legend(handles=[
        Line2D([], [], marker="X", ls="", ms=11, mfc="#1f3864", mec="white",
               label="Known MP polymorph"),
        Line2D([], [], marker="o", ls="", ms=8, mfc="#B03060", mec="black",
               label="Chemeleon generated"),
    ], fontsize=9, loc="best")
    fig.tight_layout()
    fig.savefig(RES / "fig4d_tio2_energy_tsne.png", dpi=220, bbox_inches="tight")
    print("saved fig4d")


if __name__ == "__main__":
    fig4a()
    fig4d()
