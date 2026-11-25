"""All figures for the Cs-Bi-Br study, in the layout of the Chemeleon paper.

  fig3a_composition_match   composition-matching ratio vs number of atoms   (paper Fig. 3a)
  fig4a_chemical_filter     SMACT-allowed compositions in the Cs-Bi-Br triangle (Fig. 4a)
  fig4b_phase_diagram       combined MACE phase diagram + energy above hull  (Fig. 4b)
  fig4c_structures          polyhedral renders of representative structures (Fig. 4c draft;
                            final images by hand in VESTA)
  fig4d_tsne                t-SNE of CrystalNN fingerprints                  (Fig. 4d)

Inputs: results/csbibr_nav (_done/*.json, relaxed/), results/known_mp, results/csbibr_analysis
(from hull.py). Outputs: results/figures/*.png and *.pdf, plus results/figures/stats.json.

Run from the project root:  python pipeline/figures.py [name ...]
"""
import itertools
import json
import shutil
import sys
import warnings
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from mpl_toolkits.mplot3d.art3d import Poly3DCollection, Line3DCollection
from scipy.spatial import ConvexHull

from pymatgen.core import Composition, Structure
from pymatgen.analysis.phase_diagram import PDEntry, PhaseDiagram
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
NAV = ROOT / "results/csbibr_nav"
ANA = ROOT / "results/csbibr_analysis"
KNOWN = ROOT / "results/known_mp"
FIG = ROOT / "results/figures"
THRESH = 0.15
TIERS = (0.025, 0.05, 0.15)
BROMIDES = ["CsBr", "BiBr3", "CsBiBr4", "Cs2BiBr5", "Cs3BiBr6", "Cs4BiBr7", "Cs5BiBr8",
            "Cs6BiBr9", "CsBi2Br7", "Cs3Bi2Br9"]

plt.rcParams.update({"font.size": 10, "axes.linewidth": 0.8, "font.family": "DejaVu Sans",
                     "savefig.dpi": 300})
STATS = {}


def tex(formula):
    """CsBi2Br7 -> CsBi$_2$Br$_7$"""
    out = ""
    for ch in formula:
        out += f"$_{ch}$" if ch.isdigit() else ch
    return out.replace("$$_", "")


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"{name}.png", bbox_inches="tight")
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"saved {name}")


# ---------------------------------------------------------------- ternary helpers
# corners: Cs bottom-left, Bi bottom-right, Br top
def tri_xy(comp):
    c = Composition(comp)
    tot = c["Cs"] + c["Bi"] + c["Br"]
    bi, br = c["Bi"] / tot, c["Br"] / tot
    return bi + br / 2, br * np.sqrt(3) / 2


def spread_labels(ax, texts, pts, dist=0.17, fontsize=8):
    """Labels for points on the CsBr-BiBr3 line, spread evenly along a parallel line inside the
    triangle and joined to their points by thin leader lines."""
    order = np.argsort(pts[:, 0])
    pts, texts = pts[order], [texts[i] for i in order]
    p0, p1 = pts[0], pts[-1]
    d = (p1 - p0) / np.linalg.norm(p1 - p0)
    perp = np.array([d[1], -d[0]])
    for i, (s, p) in enumerate(zip(texts, pts)):
        t = p0 + (p1 - p0) * (0.02 + 0.96 * i / max(len(pts) - 1, 1)) + dist * perp
        ax.annotate(s, p, xytext=t, fontsize=fontsize, ha="center", va="center",
                    arrowprops=dict(arrowstyle="-", lw=0.5, color="#555"), zorder=7,
                    bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.9))


def tri_frame(ax):
    ax.plot([0, 1, 0.5, 0], [0, 0, np.sqrt(3) / 2, 0], color="k", lw=1.0, zorder=1)
    for lab, (x, y), ha, va in (("Cs", (0, 0), "right", "top"), ("Bi", (1, 0), "left", "top"),
                                ("Br", (0.5, np.sqrt(3) / 2), "center", "bottom")):
        ax.text(x + (-0.02 if ha == "right" else 0.02 if ha == "left" else 0),
                y + (0.02 if va == "bottom" else -0.02), lab, ha=ha, va=va,
                fontsize=13, fontweight="bold")
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_xlim(-0.08, 1.08)
    ax.set_ylim(-0.08, 0.95)


# ---------------------------------------------------------------- Fig. 3a
def fig3a_composition_match():
    rows = []
    for f in sorted((NAV / "_done").glob("*.json")):
        r = json.loads(f.read_text())
        formula = Composition(r["composition"]).reduced_formula
        for b in r["batches"]:
            rows.append({"formula": formula, "n_atoms": b["n_atoms"],
                         "ratio": b["exact_match"] / b["generated"],
                         "valid_ratio": b["valid"] / b["generated"]})
    df = pd.DataFrame(rows)
    df.to_csv(FIG / "fig3a_batches.csv", index=False)

    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.8), gridspec_kw={"width_ratios": [1, 1.25]})
    # (a) accumulated box plot, as in the paper: structures with fewer than 10/20/30 atoms
    bins = [10, 20, 30]
    data = [df[df.n_atoms < n]["ratio"].values for n in bins]
    a.boxplot(data, widths=0.55, patch_artist=True,
              boxprops=dict(facecolor="#9EC5E8", edgecolor="k"), medianprops=dict(color="k"))
    for i, d in enumerate(data, 1):
        a.scatter(np.random.default_rng(i).normal(i, 0.06, len(d)), d, s=10, color="#1F4E79",
                  alpha=0.6, zorder=3)
        a.text(i, 1.06, f"n={len(d)}", ha="center", fontsize=8)
    a.set_xticks([1, 2, 3], [f"<{n}" for n in bins])
    a.set_xlabel("Number of atoms in the unit cell")
    a.set_ylabel("Composition-matching ratio")
    a.set_ylim(-0.03, 1.12)
    a.set_title("(a) Accumulated matching ratio", fontsize=10, loc="left")

    # (b) per composition vs cell size
    cmap = plt.get_cmap("tab10")
    for i, formula in enumerate(BROMIDES):
        g = df[df.formula == formula].sort_values("n_atoms")
        if len(g):
            b.plot(g.n_atoms, g.ratio, "o-", ms=4, lw=1, color=cmap(i), label=tex(formula))
    b.set_xlabel("Number of atoms in the unit cell")
    b.set_ylabel("Composition-matching ratio")
    b.set_ylim(-0.03, 1.03)
    b.legend(fontsize=7.5, ncol=2, frameon=False, loc="upper right")
    b.set_title("(b) Per composition (50 samples per batch)", fontsize=10, loc="left")
    fig.tight_layout()
    save(fig, "fig3a_composition_match")

    STATS["fig3a"] = {
        "batches": len(df),
        "median_lt10": float(np.median(data[0])), "median_lt20": float(np.median(data[1])),
        "median_lt30": float(np.median(data[2])),
        "overall_exact": float(df.ratio.mean()),
        "per_formula": df.groupby("formula")["ratio"].mean().round(3).to_dict(),
    }


# ---------------------------------------------------------------- Fig. 4a
def fig4a_chemical_filter():
    from smact.screening import smact_validity
    els = ["Cs", "Bi", "Br"]
    comps = {Composition(dict(zip(els, a))).reduced_composition
             for a in itertools.product(range(10), repeat=3) if max(a) > 0}
    valid = {c for c in comps if smact_validity(c)}
    fig, ax = plt.subplots(figsize=(6.2, 5.6))
    tri_frame(ax)
    xs = np.array([tri_xy(c) for c in comps if c not in valid])
    ax.scatter(xs[:, 0], xs[:, 1], s=7, color="#C8C8C8", label=f"Rejected ({len(comps) - len(valid)})",
               zorder=2)
    el = [c for c in valid if len(c.elements) == 1]
    xe = np.array([tri_xy(c) for c in el])
    ax.scatter(xe[:, 0], xe[:, 1], s=30, color="k", zorder=3, label=f"Elements ({len(el)})")
    cb = [c for c in valid if "Br" not in c and len(c.elements) > 1]
    xb = np.array([tri_xy(c) for c in cb])
    ax.scatter(xb[:, 0], xb[:, 1], s=18, color="#7FA7CF", edgecolor="k", lw=0.3, zorder=3,
               label=f"Allowed Cs–Bi, no Br ({len(cb)})")
    br = sorted([c for c in valid if "Br" in c and len(c.elements) > 1], key=lambda c: tri_xy(c)[0])
    xr = np.array([tri_xy(c) for c in br])
    ax.scatter(xr[:, 0], xr[:, 1], s=55, color="#D62728", edgecolor="k", lw=0.5, zorder=4,
               label=f"Allowed bromides, sampled ({len(br)})")
    spread_labels(ax, [tex(c.reduced_formula) for c in br], xr)
    ax.legend(loc="upper right", fontsize=8, frameon=False, bbox_to_anchor=(1.08, 1.0))
    ax.set_title("Cs–Bi–Br compositions allowed by SMACT (max. stoichiometry 9)", fontsize=10)
    save(fig, "fig4a_chemical_filter")
    STATS["fig4a"] = {"unique_compositions": len(comps), "valid": len(valid),
                      "valid_no_br": len(cb), "bromides": len(br)}


# ---------------------------------------------------------------- data for 4b-4d
def load_entries():
    known = pd.read_csv(ANA / "known_mace.csv")
    uni = pd.read_csv(ANA / "generated_unique.csv")
    uni["matches_known"] = uni["matches_known"].fillna("")

    def entry(formula, n, e_atom, name):
        c = Composition(formula)
        return PDEntry(c * (n / c.num_atoms), e_atom * n, name=name)

    k_ent = [entry(r.formula, r.n_atoms, r.mace_e_per_atom, r.material_id) for r in known.itertuples()]
    g_ent = [entry(r.formula, r.n_atoms, r.mace_e_per_atom, r.file) for r in uni.itertuples()]
    return known, uni, k_ent, g_ent


def hull_edges(pd_):
    edges = set()
    for facet in pd_.facets:
        ents = [pd_.qhull_entries[i] for i in facet]
        for a, b in itertools.combinations(ents, 2):
            edges.add(tuple(sorted((a.composition.reduced_formula, b.composition.reduced_formula))))
    return edges


# ---------------------------------------------------------------- Fig. 4b
def fig4b_phase_diagram():
    known, uni, k_ent, g_ent = load_entries()
    # generated copies of known MP structures are represented by the MP entry itself
    g_new = [e for e, m in zip(g_ent, uni.matches_known) if m == ""]
    pd_all = PhaseDiagram(k_ent + g_new)
    stable = {e.composition.reduced_formula: e for e in pd_all.stable_entries}

    fig = plt.figure(figsize=(12.5, 5.4))
    ax = fig.add_axes([0.0, 0.03, 0.47, 0.92])
    tri_frame(ax)
    for a, b in hull_edges(pd_all):
        (x1, y1), (x2, y2) = tri_xy(a), tri_xy(b)
        ax.plot([x1, x2], [y1, y2], color="k", lw=0.9, zorder=2)

    # metastable generated: one marker per composition, coloured by the lowest e_hull there
    best = uni.groupby("formula")["e_hull"].min()
    cnt = uni.groupby("formula")["metastable"].sum()
    xy = np.array([tri_xy(f) for f in best.index])
    sc = ax.scatter(xy[:, 0], xy[:, 1], c=best.clip(lower=0).values, cmap="viridis_r", vmin=0,
                    vmax=0.05, s=110, marker="s", edgecolor="k", lw=0.6, zorder=4)
    spread_labels(ax, [f"{tex(f)} ({int(cnt[f])})" for f in best.index], xy, dist=0.2, fontsize=7.5)
    # stable known/generated phases
    for f, e in stable.items():
        x, y = tri_xy(f)
        is_gen = e.name.startswith("opt_")
        ax.scatter(x, y, s=60, color="#2CA02C" if not is_gen else "#FF7F0E", edgecolor="k",
                   lw=0.6, zorder=6, marker="o" if not is_gen else "*")
        if f not in BROMIDES and len(Composition(f).elements) > 1:
            ax.annotate(tex(f), (x, y), xytext=(-6, 4), textcoords="offset points", fontsize=7.5,
                        ha="right")
    cbar = fig.colorbar(sc, ax=ax, shrink=0.5, pad=0.0, location="bottom", aspect=30)
    cbar.set_label("Lowest $E_{hull}$ of generated structures (eV/atom, MACE-MP)", fontsize=8)
    ax.legend(handles=[
        Line2D([], [], marker="o", ls="", color="#2CA02C", mec="k", label="Stable, known (MP)"),
        Line2D([], [], marker="*", ls="", color="#FF7F0E", mec="k", ms=10, label="Stable, generated"),
        Line2D([], [], marker="s", ls="", color="#5DC863", mec="k",
               label="Generated (n metastable < 0.15)")], loc="upper left", fontsize=7.5,
        frameon=False, bbox_to_anchor=(-0.02, 1.0))
    ax.set_title("(a) Combined Cs–Bi–Br phase diagram", fontsize=10, loc="left")

    # (b) energy above hull of every unique generated structure, per composition
    bx = fig.add_axes([0.56, 0.14, 0.42, 0.78])
    order = [f for f in BROMIDES if f in set(uni.formula)]
    rng = np.random.default_rng(0)
    for i, f in enumerate(order):
        g = uni[uni.formula == f]
        x = i + rng.uniform(-0.25, 0.25, len(g))
        new = g.matches_known == ""
        bx.scatter(x[new.values], g.e_hull[new], s=12, color="#3B75AF", alpha=0.7, lw=0)
        bx.scatter(x[~new.values], g.e_hull[~new], s=70, marker="*", color="#FF7F0E",
                   edgecolor="k", lw=0.5, zorder=5)
    for t, ls in zip(TIERS, (":", "--", "-")):
        bx.axhline(t, color="#B22222", ls=ls, lw=0.9)
        bx.text(-0.55, t, f"{t}", color="#B22222", fontsize=7.5, va="bottom", ha="left")
    bx.axhline(0, color="k", lw=0.6)
    bx.set_xticks(range(len(order)), [tex(f) for f in order], rotation=40, ha="right")
    bx.set_ylabel("$E_{hull}$ vs. known phases (eV/atom, MACE-MP)")
    bx.set_ylim(-0.03, 0.25)
    n_out = int((uni.e_hull > 0.25).sum())
    bx.set_title(f"(b) {len(uni)} unique relaxed structures ({n_out} above 0.25 not shown)",
                 fontsize=10, loc="left")
    bx.legend(handles=[Line2D([], [], marker="o", ls="", color="#3B75AF", label="New (no MP match)"),
                       Line2D([], [], marker="*", ls="", color="#FF7F0E", mec="k", ms=10,
                              label="Matches known MP structure")], fontsize=7.5, frameon=False,
              loc="upper left")
    save(fig, "fig4b_phase_diagram")

    STATS["fig4b"] = {
        "unique": len(uni), "tiers": {str(t): int((uni.e_hull < t).sum()) for t in TIERS},
        "below_known_hull": int((uni.e_hull < 0).sum()),
        "new_tiers": {str(t): int(((uni.e_hull < t) & (uni.matches_known == "")).sum()) for t in TIERS},
        "stable_generated": sorted(e.name for e in pd_all.stable_entries if e.name.startswith("opt_")),
        "stable_all": sorted(f"{e.composition.reduced_formula}:{e.name}" for e in pd_all.stable_entries),
        "median_e_hull": float(uni.e_hull.median()),
        "recovered": sorted(set(uni.matches_known) - {""}),
    }


# ---------------------------------------------------------------- Fig. 4c
COL = {"Bi": "#8E44AD", "Cs": "#1ABC9C", "Br": "#A0522D"}
SIZE = {"Bi": 90, "Cs": 220, "Br": 70}


def render(st, ax, repeat=(2, 2, 2), cutoff=3.45):
    big = st.copy()
    big.make_supercell(repeat)
    for site in big:
        if site.specie.symbol != "Bi":
            continue
        nb = [n.coords for n in big.get_neighbors(site, cutoff) if n.specie.symbol == "Br"]
        if len(nb) < 4:
            continue
        pts = np.array(nb)
        try:
            hull = ConvexHull(pts)
        except Exception:
            continue
        ax.add_collection3d(Poly3DCollection([pts[s] for s in hull.simplices], alpha=0.40,
                                             facecolor=COL["Bi"], edgecolor="#5B2C6F", linewidths=0.2))
    for el in ("Br", "Bi", "Cs"):
        xyz = np.array([s.coords for s in big if s.specie.symbol == el])
        if len(xyz):
            ax.scatter(*xyz.T, s=SIZE[el], c=COL[el], edgecolors="k", linewidths=0.3,
                       depthshade=False)
    m = st.lattice.matrix
    corners = [i * m[0] + j * m[1] + k * m[2] for i in (0, 1) for j in (0, 1) for k in (0, 1)]
    idx = [(0, 1), (0, 2), (0, 4), (1, 3), (1, 5), (2, 3), (2, 6), (3, 7), (4, 5), (4, 6), (5, 7), (6, 7)]
    ax.add_collection3d(Line3DCollection([[corners[a], corners[b]] for a, b in idx],
                                         colors="#444", linewidths=0.8, linestyles=":"))
    p = np.array([s.coords for s in big])
    c, r = p.mean(0), np.ptp(p, 0).max() / 2 * 1.02
    ax.set_xlim(c[0] - r, c[0] + r); ax.set_ylim(c[1] - r, c[1] + r); ax.set_zlim(c[2] - r, c[2] + r)
    ax.set_box_aspect((1, 1, 1)); ax.set_axis_off(); ax.view_init(elev=18, azim=-62)


def pick_representatives(uni):
    """Recovered Cs3Bi2Br9, then the lowest-E_hull new structure of each ternary formula
    (distinct formulas), up to six panels."""
    picks = []
    rec = uni[uni.matches_known == "mp-27544"]
    seen = set()
    if len(rec):
        picks.append(rec.iloc[0]); seen.add("Cs3Bi2Br9")
    new = uni[(uni.matches_known == "") & uni.formula.isin(BROMIDES[2:])].sort_values("e_hull")
    for _, r in new.iterrows():
        key = (r.formula, r.space_group)
        if r.formula in seen and r.formula != "Cs3BiBr6":
            continue
        if key in {(p.formula, p.space_group) for p in picks}:
            continue
        picks.append(r); seen.add(r.formula)
        if len(picks) == 6:
            break
    return picks


def fig4c_structures():
    _, uni, _, _ = load_entries()
    picks = pick_representatives(uni)
    out = FIG / "vesta_picks"
    out.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=(12, 7.6))
    roman = ["I", "II", "III", "IV", "V", "VI"]
    info = []
    for i, r in enumerate(picks):
        src = NAV / "relaxed" / r.file
        st = Structure.from_file(src)
        shutil.copy(src, out / f"{roman[i]}_{r.formula}_{r.space_group.replace('/', '-')}.cif")
        ax = fig.add_subplot(2, 3, i + 1, projection="3d")
        nat = len(st)
        render(st, ax, repeat=(1, 1, 1))
        tag = "known, recovered" if r.matches_known else "generated"
        ax.set_title(f"{roman[i]}  {tex(r.formula)}  {r.space_group}\n"
                     f"$E_{{hull}}$ = {r.e_hull:+.3f} eV/atom ({tag})", fontsize=9)
        info.append({"label": roman[i], "file": r.file, "formula": r.formula,
                     "space_group": r.space_group, "e_hull": float(r.e_hull), "known": r.matches_known})
    fig.legend(handles=[Line2D([], [], marker="o", ls="", color=COL[e], mec="k", label=e)
                        for e in ("Cs", "Bi", "Br")] +
               [plt.Rectangle((0, 0), 1, 1, color=COL["Bi"], alpha=0.45, label="BiBr$_n$ polyhedra")],
               loc="lower center", ncol=4, frameon=False, fontsize=9)
    fig.subplots_adjust(wspace=0.02, hspace=0.12, bottom=0.06)
    save(fig, "fig4c_structures")
    STATS["fig4c"] = info


# ---------------------------------------------------------------- Fig. 4d
def fingerprints(structs):
    from matminer.featurizers.site import CrystalNNFingerprint
    from matminer.featurizers.structure import SiteStatsFingerprint
    ssf = SiteStatsFingerprint(CrystalNNFingerprint.from_preset("ops", distance_cutoffs=None,
                                                                x_diff_weight=0),
                               stats=("mean", "std_dev", "minimum", "maximum"))
    X, ok = [], []
    for i, st in enumerate(structs):
        try:
            X.append(ssf.featurize(st)); ok.append(i)
        except Exception:
            pass
    return np.nan_to_num(np.array(X)), ok


def crystal_system(st):
    try:
        return SpacegroupAnalyzer(st, symprec=0.1).get_crystal_system()
    except Exception:
        return "triclinic"


MARK = {"triclinic": "o", "monoclinic": "X", "orthorhombic": "P", "tetragonal": "s",
        "trigonal": "D", "hexagonal": "^", "cubic": "*"}


def fig4d_tsne():
    from sklearn.manifold import TSNE
    known, uni, _, _ = load_entries()
    gen_st = [Structure.from_file(NAV / "relaxed" / f) for f in uni.file]
    kn = known[known.formula.isin(BROMIDES)]
    kn_st = [Structure.from_file(KNOWN / "relaxed" / f"opt_{m}.cif") for m in kn.material_id]
    cache = FIG / "fingerprints.npz"
    if cache.exists():
        z = np.load(cache, allow_pickle=True); X, ok = z["X"], list(z["ok"])
    else:
        X, ok = fingerprints(gen_st + kn_st)
        np.savez(cache, X=X, ok=np.array(ok))
    n_gen = len(gen_st)
    labels = [("gen", uni.formula.iloc[i], uni.e_hull.iloc[i], i) if i < n_gen else
              ("known", kn.formula.iloc[i - n_gen], 0.0, kn.material_id.iloc[i - n_gen]) for i in ok]
    systems = [crystal_system((gen_st + kn_st)[i]) for i in ok]

    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 5.2))
    # (a) all bromides
    xy = TSNE(2, perplexity=30, init="pca", random_state=0).fit_transform(X)
    cmap = plt.get_cmap("tab10")
    for j, f in enumerate(BROMIDES):
        m = [k for k, l in enumerate(labels) if l[0] == "gen" and l[1] == f]
        if m:
            a.scatter(xy[m, 0], xy[m, 1], s=14, color=cmap(j), alpha=0.75, lw=0, label=tex(f))
    km = [k for k, l in enumerate(labels) if l[0] == "known"]
    a.scatter(xy[km, 0], xy[km, 1], s=120, marker="*", color="none", edgecolor="k", lw=1.0,
              label="Known (MP)", zorder=5)
    for k in km:
        a.annotate(tex(labels[k][1]), xy[k], xytext=(5, 4), textcoords="offset points", fontsize=7)
    a.legend(fontsize=7, frameon=False, ncol=2, loc="best")
    a.set_title("(a) All unique generated bromides + known phases", fontsize=10, loc="left")

    # (b) Cs3Bi2Br9 polymorphs
    sel = [k for k, l in enumerate(labels) if l[1] == "Cs3Bi2Br9"]
    xy2 = TSNE(2, perplexity=min(8, len(sel) - 1), init="pca", random_state=0).fit_transform(X[sel])
    eh = np.array([labels[k][2] for k in sel])
    for s, mk in MARK.items():
        m = [i for i, k in enumerate(sel) if systems[k] == s and labels[k][0] == "gen"]
        if m:
            sc = b.scatter(xy2[m, 0], xy2[m, 1], c=eh[m], cmap="viridis_r", vmin=0, vmax=0.1, s=60,
                           marker=mk, edgecolor="k", lw=0.4, label=s.capitalize())
    kk = [i for i, k in enumerate(sel) if labels[k][0] == "known"]
    b.scatter(xy2[kk, 0], xy2[kk, 1], s=150, marker="*", color="k", zorder=7)
    b.scatter(xy2[kk, 0], xy2[kk, 1], s=380, facecolor="none", edgecolor="#D62728", lw=1.6, zorder=6)
    for i in kk:
        b.annotate("known P$\\bar{3}$m1\n(mp-27544)", xy2[i], xytext=(12, -14), textcoords="offset points",
                   fontsize=8, color="#D62728")
    cb = fig.colorbar(plt.cm.ScalarMappable(cmap="viridis_r", norm=plt.Normalize(0, 0.1)), ax=b, pad=0.01)
    cb.set_label("$E_{hull}$ (eV/atom, MACE-MP)")
    b.legend(fontsize=7.5, frameon=False, loc="best", title="Crystal system", title_fontsize=7.5)
    b.set_title(f"(b) Cs$_3$Bi$_2$Br$_9$: {len(sel) - len(kk)} generated + known", fontsize=10, loc="left")
    for ax in (a, b):
        ax.set_xticks([]); ax.set_yticks([]); ax.set_xlabel("t-SNE 1"); ax.set_ylabel("t-SNE 2")
    fig.suptitle("t-SNE of CrystalNN fingerprint embeddings", fontsize=11)
    fig.tight_layout()
    save(fig, "fig4d_tsne")
    STATS["fig4d"] = {"n_points": len(ok), "cs3bi2br9_generated": len(sel) - len(kk),
                      "crystal_systems_cs3bi2br9": pd.Series(
                          [systems[k] for k in sel if labels[k][0] == "gen"]).value_counts().to_dict()}


ALL = [fig3a_composition_match, fig4a_chemical_filter, fig4b_phase_diagram, fig4c_structures,
       fig4d_tsne]

if __name__ == "__main__":
    FIG.mkdir(parents=True, exist_ok=True)
    stats_path = FIG / "stats.json"
    if stats_path.exists():
        STATS.update(json.loads(stats_path.read_text()))
    wanted = sys.argv[1:]
    for fn in ALL:
        if not wanted or any(w in fn.__name__ for w in wanted):
            fn()
    stats_path.write_text(json.dumps(STATS, indent=2, default=str))
