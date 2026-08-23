"""Fig-4c-style renderings of generated structures.

The paper shows ball-and-stick / polyhedral views of notable generated compounds.
Polyhedra need VESTA; ASE gives a clean ball-and-stick view that is enough to show
what the model produced. We render the lowest-energy generated TiO2 structures
after MACE-MP relaxation.
"""
from pathlib import Path

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from ase.io import read
from ase.visualize.plot import plot_atoms
from pymatgen.core import Structure
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

RES = Path(__file__).resolve().parents[1] / 'results' / 'tio2'
N = 5

df = pd.read_csv(RES / "mace_energies.csv").sort_values("dE_relaxed").head(N)

fig, axes = plt.subplots(1, N, figsize=(3.0 * N, 3.4))
for ax, (_, r) in zip(axes, df.iterrows()):
    path = RES / "relaxed" / r.file
    atoms = read(path)
    plot_atoms(atoms, ax, radii=0.42, rotation="-70x,15y,0z", show_unit_cell=2)
    try:
        sg = SpacegroupAnalyzer(Structure.from_file(path),
                                symprec=0.2).get_space_group_symbol()
    except Exception:
        sg = "P1"
    ax.set_title(f"{atoms.get_chemical_formula()}\n{sg}   "
                 f"$\\Delta E$={r.dE_relaxed:.3f} eV/atom", fontsize=9.5)
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_edgecolor("#CCCCCC")

fig.suptitle("Lowest-energy generated TiO$_2$ structures after MACE-MP relaxation",
             fontsize=12, fontweight="bold")
fig.tight_layout(rect=[0, 0, 1, 0.93])
out = Path(__file__).resolve().parents[1] / 'results' / 'fig4c_structures.png'
fig.savefig(out, dpi=220, bbox_inches="tight")
print("saved", out)
print(df[["file", "natoms", "dE_relaxed"]].to_string(index=False))
