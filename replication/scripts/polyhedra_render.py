"""VESTA-style polyhedral rendering of crystal structures, scriptable.

VESTA has no headless mode, so its images cannot be batch-produced. This
reproduces the same visual language in matplotlib:

  - cation-centred coordination polyhedra as translucent solids
    (convex hull of the coordinating anions, as VESTA draws them)
  - anions as small spheres, cations tucked inside their polyhedra
  - the unit cell as a dashed box, tiled to show connectivity

Neighbours are found by distance cutoff rather than CrystalNN: generated
structures are not always clean, and a cutoff degrades gracefully where a
bonding algorithm can throw.
"""

import argparse
import warnings
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection, Line3DCollection
from scipy.spatial import ConvexHull

from pymatgen.core import Structure

warnings.filterwarnings("ignore")

ANION = {"O", "S", "Se", "Cl", "F", "Br", "I", "N"}
COLOURS = {"Ti": "#4A90D9", "Zn": "#9AA0A6", "O": "#E03030", "Li": "#77BB44",
           "P": "#F0A030", "S": "#E8D44D", "Cl": "#3FC13F", "Sn": "#6C7B8B",
           "Pb": "#5A5A6E", "Cs": "#8B49C6", "Cu": "#C87533"}
RADIUS = {"O": 90, "Cl": 100, "S": 110}
CUTOFF = 2.50          # cation-anion bond cutoff, angstrom


def cell_lines(lattice):
    m = lattice.matrix
    corners = np.array([i * m[0] + j * m[1] + k * m[2]
                        for i in (0, 1) for j in (0, 1) for k in (0, 1)])
    idx = [(0, 1), (0, 2), (0, 4), (1, 3), (1, 5), (2, 3),
           (2, 6), (3, 7), (4, 5), (4, 6), (5, 7), (6, 7)]
    return [[corners[a], corners[b]] for a, b in idx]


def render(struct: Structure, ax, repeat=(2, 2, 1), cutoff=CUTOFF):
    cell = struct.lattice
    big = struct.copy()
    big.make_supercell([repeat[0], repeat[1], repeat[2]])

    cats = [i for i, s in enumerate(big) if s.specie.symbol not in ANION]
    ans = [i for i, s in enumerate(big) if s.specie.symbol in ANION]

    # ---- polyhedra ---------------------------------------------------------
    drawn = 0
    for i in cats:
        site = big[i]
        nbrs = [n for n in big.get_neighbors(site, cutoff)
                if n.specie.symbol in ANION]
        if len(nbrs) < 4:
            continue
        pts = np.array([n.coords for n in nbrs])
        try:
            hull = ConvexHull(pts)
        except Exception:
            continue
        faces = [pts[s] for s in hull.simplices]
        col = COLOURS.get(site.specie.symbol, "#7788AA")
        # no edge colour: ConvexHull triangulates each facet, and drawing those
        # internal edges produces a mesh look VESTA does not have
        pc = Poly3DCollection(faces, alpha=.50, facecolor=col,
                              edgecolor="none", linewidths=0)
        ax.add_collection3d(pc)
        drawn += 1

    # ---- atoms -------------------------------------------------------------
    for group, size_default in ((ans, 60), (cats, 95)):
        if not group:
            continue
        xyz = np.array([big[i].coords for i in group])
        cols = [COLOURS.get(big[i].specie.symbol, "#BBBBBB") for i in group]
        sizes = [RADIUS.get(big[i].specie.symbol, size_default) for i in group]
        ax.scatter(xyz[:, 0], xyz[:, 1], xyz[:, 2], c=cols, s=sizes,
                   edgecolors="black", linewidths=.4, depthshade=False)

    # ---- cell box ----------------------------------------------------------
    ax.add_collection3d(Line3DCollection(cell_lines(cell), colors="#555555",
                                         linewidths=.9, linestyles=":"))

    pts_all = np.array([s.coords for s in big])
    c = pts_all.mean(0)
    r = max(np.ptp(pts_all, axis=0).max(), 1e-6) / 2 * 1.05
    ax.set_xlim(c[0] - r, c[0] + r)
    ax.set_ylim(c[1] - r, c[1] + r)
    ax.set_zlim(c[2] - r, c[2] + r)
    ax.set_box_aspect((1, 1, 1))
    ax.set_axis_off()
    ax.view_init(elev=18, azim=-62)
    return drawn


def render_file(path, out, title=None, repeat=(2, 2, 1)):
    st = Structure.from_file(path)
    fig = plt.figure(figsize=(5.4, 5.0))
    ax = fig.add_subplot(111, projection="3d")
    n = render(st, ax, repeat=repeat)
    if title:
        ax.set_title(title, fontsize=12, fontweight="bold", pad=2)
    fig.tight_layout()
    fig.savefig(out, dpi=220, bbox_inches="tight", transparent=False)
    plt.close(fig)
    print(f"  {Path(path).name:<32} polyhedra={n:<3} -> {Path(out).name}")
    return n


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cif")
    ap.add_argument("-o", "--out", default="polyhedra.png")
    ap.add_argument("-t", "--title", default=None)
    a = ap.parse_args()
    render_file(a.cif, a.out, a.title)
