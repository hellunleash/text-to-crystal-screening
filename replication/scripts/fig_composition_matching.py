"""Composition-matching ratio vs number of atoms (paper Fig. 3a trend).

The paper reports that the fraction of generated structures matching the target
composition falls as the cell grows, because atom types are denoised as
categorical variables: "If the input specifies LiO3 with 36 atoms, the model
might generate a structure with composition Li8O26 instead of Li9O27."

Our TiO2 run measures exactly this quantity, so the trend is directly comparable.
"""
from pathlib import Path
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

log = json.load(open(str(Path(__file__).resolve().parents[1] / 'results' / 'tio2' / 'gen_log.json')))
n = [r["n_atoms"] for r in log]
ratio = [r["valid"] / r["generated"] for r in log]
uniq = [r["unique"] for r in log]

fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))

ax = axes[0]
ax.plot(n, ratio, "o-", color="#4C72B0", lw=2, ms=8)
ax.set_xlabel("Number of atoms in unit cell")
ax.set_ylabel("Composition-matching ratio")
ax.set_title("Composition fidelity vs cell size\n(reproduces paper Fig. 3a trend)",
             fontsize=11, fontweight="bold")
ax.set_ylim(0, 1.05)
ax.grid(alpha=0.3)
ax.axhline(1.0, ls="--", c="gray", lw=1)

ax = axes[1]
ax.bar([str(x) for x in n], uniq, color="#55A868")
ax.set_xlabel("Number of atoms in unit cell")
ax.set_ylabel("Unique structures kept")
ax.set_title("Unique TiO$_2$ polymorphs generated\n(after StructureMatcher de-duplication)",
             fontsize=11, fontweight="bold")
ax.grid(alpha=0.3, axis="y")

fig.tight_layout()
out = str(Path(__file__).resolve().parents[1] / 'results' / 'fig_composition_matching.png')
fig.savefig(out, dpi=200, bbox_inches="tight")
print("saved", out)
print("overall matching ratio:", round(sum(r['valid'] for r in log) /
                                      sum(r['generated'] for r in log), 3))
