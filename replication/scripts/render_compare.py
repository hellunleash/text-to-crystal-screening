"""Improved structure rendering, closer to the paper's VESTA figures.

Three things make the paper's insets read better than a naive ASE plot:
  - atoms sitting on cell faces are duplicated onto every equivalent face,
    so the polyhedral framework closes up instead of looking half-empty
  - more than one unit cell is shown
  - ionic-scale radii and conventional colours (Ti blue, O red, Zn grey)

ASE cannot draw coordination polyhedra - that needs VESTA - but these three
changes account for most of the visual gap.
"""

import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from ase.io import read
from ase.data import covalent_radii
from ase.data.colors import jmol_colors
from ase.visualize.plot import plot_atoms

RES = Path(__file__).resolve().parents[1] / 'results'

# conventional crystallography colours
COLOURS = {"Ti": "#4A90D9", "O": "#E03030", "Zn": "#9AA0A6", "Li": "#77BB44"}


def decorate(atoms, tol=0.02):
    """Duplicate atoms lying on a cell face onto the opposite face(s)."""
    atoms = atoms.copy()
    atoms.wrap()
    frac = atoms.get_scaled_positions()
    extra_pos, extra_sym = [], []
    for i, f in enumerate(frac):
        edges = [d for d in range(3) if f[d] < tol]
        for mask in range(1, 8):
            shift = np.zeros(3)
            use = [d for d in range(3) if (mask >> d) & 1]
            if not all(d in edges for d in use):
                continue
            for d in use:
                shift[d] = 1.0
            extra_pos.append(f + shift)
            extra_sym.append(atoms[i].symbol)
    if extra_pos:
        from ase import Atoms
        add = Atoms(extra_sym, scaled_positions=np.array(extra_pos), cell=atoms.cell,
                    pbc=atoms.pbc)
        atoms += add
    return atoms


def render(ax, path, repeat=(2, 2, 1), rotation="-75x,20y,0z"):
    atoms = decorate(read(path))
    atoms = atoms.repeat(repeat)
    colors = [COLOURS.get(s, "#BBBBBB") for s in atoms.get_chemical_symbols()]
    radii = np.array([covalent_radii[n] for n in atoms.numbers]) * 0.52
    plot_atoms(atoms, ax, radii=radii, colors=colors, rotation=rotation,
               show_unit_cell=2)
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_edgecolor("#CCCCCC")


def main():
    files = sys.argv[1:]
    if not files:
        files = [str(RES / "tio2" / "relaxed" / f) for f in
                 ("gen_O2Ti1_9_24.cif", "gen_O2Ti1_39_188.cif", "gen_O2Ti1_9_26.cif")]

    fig, axes = plt.subplots(2, len(files), figsize=(3.4 * len(files), 7.0))
    if len(files) == 1:
        axes = axes.reshape(2, 1)
    for j, f in enumerate(files):
        render(axes[0, j], f, repeat=(1, 1, 1))
        axes[0, j].set_title(f"{Path(f).stem}\nsingle cell, as before",
                             fontsize=9, color="#888888")
        render(axes[1, j], f, repeat=(2, 2, 1))
        axes[1, j].set_title("face atoms completed + 2x2 cells",
                             fontsize=9.5, fontweight="bold")
    fig.suptitle("Same structures, improved rendering", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, .95])
    out = RES / "fig_render_compare.png"
    fig.savefig(out, dpi=210, bbox_inches="tight")
    print("saved", out)


if __name__ == "__main__":
    main()
