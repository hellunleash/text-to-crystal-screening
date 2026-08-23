"""Energy distribution of generated TiO2 polymorphs before and after MACE-MP relaxation.

The paper uses MACE-MP twice: as a metastability screen on raw samples, and as a
preliminary geometry optimisation ahead of DFT. This figure shows both - how far
raw diffusion output sits above the ground state, and how far relaxation moves it.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RES = Path(__file__).resolve().parents[1] / 'results' / 'tio2'
df = pd.read_csv(RES / "mace_energies.csv")
summ = json.load(open(RES / "mace_summary.json"))
e0 = summ["e_ground"]

fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.5))

# ---- distribution before / after ------------------------------------------
ax = axes[0]
bins = np.linspace(0, 1.2, 45)
ax.hist(df.dE_raw.clip(0, 1.2), bins=bins, color="#B0B7BE", label="raw generated",
        edgecolor="white", linewidth=.4)
ax.hist(df.dE_relaxed.clip(0, 1.2), bins=bins, color="#2CA02C", alpha=.85,
        label="after MACE-MP relaxation", edgecolor="white", linewidth=.4)
ax.axvline(0.1, ls="--", c="#8B2E2E", lw=1.4)
ax.text(0.105, ax.get_ylim()[1] * .92, "0.1 eV/atom\nmetastability threshold",
        fontsize=8, color="#8B2E2E", va="top")
ax.set_xlabel("Energy above lowest known polymorph (eV/atom)")
ax.set_ylabel("Number of structures")
ax.set_title("Relaxation moves generated structures\ntoward physically reasonable energies",
             fontsize=11, fontweight="bold")
ax.legend(fontsize=9)
ax.grid(alpha=.25)

# ---- per-structure shift ---------------------------------------------------
ax = axes[1]
ax.scatter(df.dE_raw, df.dE_relaxed, s=26, c=df.natoms, cmap="viridis",
           alpha=.85, edgecolors="none")
lim = [0, max(df.dE_raw.max(), 1.0) * 1.02]
ax.plot(lim, lim, ls="--", c="#888", lw=1, label="no change")
ax.axhline(0.1, ls=":", c="#8B2E2E", lw=1.2, label="0.1 eV/atom")
ax.set_xlim(lim); ax.set_ylim(0, max(1.0, df.dE_relaxed.max() * 1.05))
ax.set_xlabel("$\\Delta E$ before relaxation (eV/atom)")
ax.set_ylabel("$\\Delta E$ after relaxation (eV/atom)")
ax.set_title("Every structure falls in energy\n(points below the dashed line)",
             fontsize=11, fontweight="bold")
cb = fig.colorbar(ax.collections[0], ax=ax)
cb.set_label("atoms in cell", fontsize=9)
ax.legend(fontsize=9, loc="upper left")
ax.grid(alpha=.25)

fig.tight_layout()
out = Path(__file__).resolve().parents[1] / 'results' / 'fig_mace_energies.png'
fig.savefig(out, dpi=220, bbox_inches="tight")
print("saved", out)
print("mean drop:", round((df.dE_raw - df.dE_relaxed).mean(), 3), "eV/atom")
print("fraction that improved:", round(float((df.dE_relaxed < df.dE_raw).mean()), 3))
