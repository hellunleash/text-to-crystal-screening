"""Fig. 4d in the paper's own layout: t-SNE panel plus labelled structure insets.

The paper's Fig. 4d caption: "It highlights three known TiO2 polymorphs that were
not generated and three generated polymorphs with distinct space groups."

  I,  II,  III  (salmon) = known MP polymorphs our run failed to generate
  IV, V,   VI   (green)  = generated polymorphs with distinct space groups

Selection rule for IV-VI: among generated structures that match no known
polymorph under the repo's StructureMatcher setting, take the three lowest-energy
ones with distinct space groups.
"""

import glob
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.lines import Line2D
from sklearn.manifold import TSNE

from ase.io import read
from ase.visualize.plot import plot_atoms
from pymatgen.analysis.structure_matcher import StructureMatcher
from pymatgen.core import Structure
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

warnings.filterwarnings("ignore")

RES = Path(__file__).resolve().parents[1] / 'results'
TIO2 = RES / "tio2"
NAMES = {"mp-2657": "rutile", "mp-390": "anatase", "mp-1840": "brookite",
         "mp-554278": "TiO2-B", "mp-1439": "columbite", "mp-430": "P2_1/c",
         "mp-9173": "Pnma"}
SALMON, GREEN, INK = "#E8735A", "#2CA02C", "#1f3864"
ROMAN = ["I", "II", "III", "IV", "V", "VI"]


def sg_of(path, symprec=0.2):
    try:
        s = SpacegroupAnalyzer(Structure.from_file(path), symprec=symprec)
        return s.get_space_group_symbol(), s.get_crystal_system()
    except Exception:
        return "P1", "triclinic"


def main():
    # ---------- structures -------------------------------------------------
    gen_files = sorted(glob.glob(str(TIO2 / "gen" / "*.cif")))
    gen = [Structure.from_file(f) for f in gen_files]
    kdf = pd.read_csv(TIO2 / "known_tio2.csv")
    known = [Structure.from_str(r.cif, fmt="cif") for r in kdf.itertuples()]
    klabel = [NAMES.get(m, m) for m in kdf.material_id]

    sm = StructureMatcher(angle_tol=10)          # the repo's setting
    recovered, matched_gen = [], set()
    for st, lab in zip(known, klabel):
        hits = [i for i, g in enumerate(gen) if sm.fit(st, g)]
        matched_gen.update(hits)
        recovered.append(len(hits) > 0)
    print("recovered:", sum(recovered), "/", len(known))

    # ---------- I, II, III : known polymorphs NOT generated -----------------
    missed = [(kdf.material_id.iloc[i], klabel[i], known[i])
              for i in range(len(known)) if not recovered[i]][:3]
    print("not generated:", [m[1] for m in missed])

    # ---------- IV, V, VI : generated, distinct space groups ---------------
    en = pd.read_csv(TIO2 / "mace_energies.csv").set_index("file")

    # space groups already taken by a known polymorph are not "distinct"
    tmp_k = Path(RES / "_tmp_sg.cif")
    known_sgs = set()
    for st in known:
        st.to(filename=str(tmp_k))
        known_sgs.add(sg_of(tmp_k)[0])
    print("space groups of known polymorphs:", sorted(known_sgs))

    cand = []
    for i, f in enumerate(gen_files):
        if i in matched_gen:
            continue
        name = Path(f).name
        rp = TIO2 / "relaxed" / name
        if not rp.exists():
            continue
        sg, sys_ = sg_of(rp)
        if sg == "P1" or sg in known_sgs:
            continue
        cand.append({"file": name, "sg": sg, "sys": sys_,
                     "dE": float(en.dE_relaxed.get(name, np.nan))})
    cd = pd.DataFrame(cand).dropna().sort_values("dE")
    picked = cd.groupby("sg", as_index=False).head(1).sort_values("dE").head(3)
    print("generated picks:\n", picked.to_string(index=False))

    # ---------- t-SNE ------------------------------------------------------
    X = np.load(TIO2 / "fingerprints.npy")
    n_gen = len(gen_files)
    xy = TSNE(2, perplexity=25, init="pca", random_state=0,
              max_iter=2000).fit_transform(np.nan_to_num(X))
    xy_g, xy_k = xy[:n_gen], xy[n_gen:]
    dE = np.array([float(en.dE_relaxed.get(Path(f).name, np.nan)) for f in gen_files])
    ok = ~np.isnan(dE)

    # ---------- figure -----------------------------------------------------
    fig = plt.figure(figsize=(15.5, 7.4))
    gs = gridspec.GridSpec(2, 5, width_ratios=[2.5, 1, 1, 1, .07],
                           wspace=.34, hspace=.42)
    ax = fig.add_subplot(gs[:, 0])

    ax.scatter(xy_g[~ok, 0], xy_g[~ok, 1], s=26, c="#DDDDDD", edgecolors="none")
    sc = ax.scatter(xy_g[ok, 0], xy_g[ok, 1], s=58, c=dE[ok], cmap="magma_r",
                    vmin=0, vmax=0.30, edgecolors="black", linewidths=.3, zorder=3)
    ax.scatter(xy_k[:, 0], xy_k[:, 1], s=170, marker="X", c=INK,
               edgecolors="white", linewidths=.9, zorder=5)

    kidx = {m: i for i, m in enumerate(kdf.material_id)}
    for n, (mid, lab, _) in enumerate(missed):
        i = kidx[mid]
        ax.annotate(ROMAN[n], (xy_k[i, 0], xy_k[i, 1]), color=SALMON, fontsize=13,
                    fontweight="bold", xytext=(11, 8), textcoords="offset points",
                    zorder=7)
    fidx = {Path(f).name: i for i, f in enumerate(gen_files)}
    for n, r in enumerate(picked.itertuples()):
        i = fidx[r.file]
        ax.annotate(ROMAN[3 + n], (xy_g[i, 0], xy_g[i, 1]), color=GREEN, fontsize=13,
                    fontweight="bold", xytext=(10, 8), textcoords="offset points",
                    zorder=7)
        ax.scatter([xy_g[i, 0]], [xy_g[i, 1]], s=120, facecolors="none",
                   edgecolors=GREEN, linewidths=1.8, zorder=6)

    ax.set_title("t-SNE of CrystalNN Fingerprint Embeddings of TiO$_2$",
                 fontsize=13, color=INK)
    ax.set_xticks([]); ax.set_yticks([])
    ax.legend(handles=[
        Line2D([], [], marker="X", ls="", ms=10, mfc=INK, mec="white",
               label="Known MP polymorph"),
        Line2D([], [], marker="o", ls="", ms=8, mfc="#B03060", mec="black",
               label="Chemeleon generated"),
    ], fontsize=9, loc="lower right")
    cax = fig.add_subplot(gs[:, 4])
    cb = fig.colorbar(sc, cax=cax)
    cb.set_label("Energy above lowest known polymorph (eV/atom, MACE-MP)", fontsize=9)

    # insets: row 0 = not generated, row 1 = generated
    for n, (mid, lab, st) in enumerate(missed):
        a = fig.add_subplot(gs[0, 1 + n])
        tmp = Path(RES / "_tmp_known.cif")
        st.to(filename=str(tmp))
        atoms = read(tmp)
        plot_atoms(atoms, a, radii=.42, rotation="-70x,15y,0z", show_unit_cell=2)
        sg, sys_ = sg_of(tmp)
        a.set_title(f"{ROMAN[n]}  {lab}\n{mid} · {sg}",
                    color=SALMON, fontsize=9.5, fontweight="bold", pad=5)
        a.set_xticks([]); a.set_yticks([])
        for s in a.spines.values():
            s.set_edgecolor(SALMON); s.set_linewidth(1.2)

    for n, r in enumerate(picked.itertuples()):
        a = fig.add_subplot(gs[1, 1 + n])
        atoms = read(TIO2 / "relaxed" / r.file)
        plot_atoms(atoms, a, radii=.42, rotation="-70x,15y,0z", show_unit_cell=2)
        a.set_title(f"{ROMAN[3 + n]}  {r.sg} · {r.sys}\n"
                    f"$\\Delta E$ = {r.dE:.3f} eV/atom",
                    color=GREEN, fontsize=9.5, fontweight="bold", pad=5)
        a.set_xticks([]); a.set_yticks([])
        for s in a.spines.values():
            s.set_edgecolor(GREEN); s.set_linewidth(1.2)

    ax.legend(handles=[
        Line2D([], [], marker="X", ls="", ms=10, mfc=INK, mec="white",
               label="Known MP polymorph"),
        Line2D([], [], marker="o", ls="", ms=8, mfc="#B03060", mec="black",
               label="Chemeleon generated"),
        Line2D([], [], marker="s", ls="", ms=9, mfc=SALMON, mec="none",
               label="I-III  known, not generated"),
        Line2D([], [], marker="o", ls="", ms=9, mfc="none", mec=GREEN, mew=1.8,
               label="IV-VI  generated, distinct SG"),
    ], fontsize=8.5, loc="lower right", framealpha=.95)

    out = RES / "fig4d_full.png"
    fig.savefig(out, dpi=210, bbox_inches="tight")
    print("saved", out)
    picked.to_csv(RES / "fig4d_generated_picks.csv", index=False)


if __name__ == "__main__":
    main()
