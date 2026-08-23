"""Empirical scaling model: cell size and chemical complexity vs yield and cost.

Fits two things to every generation run performed in this project:

  yield  P(composition matches) ~ logistic(n_atoms, n_elements)
  cost   seconds per batch      ~ quadratic in n_atoms

and turns them into a planning table: for a target number of usable structures,
how many samples are needed and how long that takes on this GPU.

Data sources (all measured, all on one RTX 5050 Laptop GPU):
  results/testset/records.jsonl   40 prompts x 20 samples, 1-5 elements, 6-40 atoms
  results/tio2/gen_log.json       13 multiplicities x 30 samples, binary
  results/zntio/gen_log.json      10 compositions x 20 samples, 2-3 elements
  hard-coded Li-P-S-Cl probes     2 compositions x 20 samples, 4 elements
"""

import json
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression

from pymatgen.core import Composition

warnings.filterwarnings("ignore")
R = Path(__file__).resolve().parents[1]
RES = R / "results"


def n_elem(formula):
    try:
        return len(Composition(formula).elements)
    except Exception:
        return np.nan


def load():
    rows = []

    # test set: general-text prompts, ground-truth atom counts
    for line in (RES / "testset" / "records.jsonl").read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        rows.append({"n_atoms": r["natoms"], "n_elements": n_elem(r["target_formula"]),
                     "n_samples": r["n_samples"], "n_valid": r["n_match"],
                     "seconds": r["seconds"], "run": "testset"})

    # TiO2 multiplicity sweep
    for r in json.loads((RES / "tio2" / "gen_log.json").read_text()):
        rows.append({"n_atoms": r["n_atoms"], "n_elements": 2,
                     "n_samples": r["generated"], "n_valid": r["valid"],
                     "seconds": r["seconds"], "run": "tio2"})

    # Zn-Ti-O targeted
    for r in json.loads((RES / "zntio" / "gen_log.json").read_text()):
        rows.append({"n_atoms": r["n_atoms"], "n_elements": n_elem(r["target"]),
                     "n_samples": r["generated"], "n_valid": r["valid"],
                     "seconds": r["seconds"], "run": "zntio"})

    # Li-P-S-Cl probes
    rows += [{"n_atoms": 13, "n_elements": 4, "n_samples": 20, "n_valid": 1,
              "seconds": 88, "run": "lipscl"},
             {"n_atoms": 16, "n_elements": 4, "n_samples": 20, "n_valid": 16,
              "seconds": 110, "run": "lipscl"}]

    df = pd.DataFrame(rows).dropna()
    df["ratio"] = df.n_valid / df.n_samples
    return df


def fit_yield(df):
    """Logistic fit on per-sample outcomes expanded from the aggregate counts."""
    X, y = [], []
    for r in df.itertuples():
        for _ in range(int(r.n_valid)):
            X.append([r.n_atoms, r.n_elements]); y.append(1)
        for _ in range(int(r.n_samples - r.n_valid)):
            X.append([r.n_atoms, r.n_elements]); y.append(0)
    X, y = np.array(X), np.array(y)
    m = LogisticRegression().fit(X, y)
    print(f"yield model: logit(p) = {m.intercept_[0]:.3f} "
          f"{m.coef_[0][0]:+.4f}*n_atoms {m.coef_[0][1]:+.4f}*n_elements")
    return m


def fit_time(df):
    """Seconds per batch, normalised to a batch of 20, quadratic in n_atoms."""
    d = df.copy()
    d["t20"] = d.seconds * (20.0 / d.n_samples)
    c = np.polyfit(d.n_atoms, d.t20, 2)
    print(f"time model (batch of 20): t = {c[0]:.4f}n^2 {c[1]:+.3f}n {c[2]:+.1f} s")
    return c


def predict_yield(m, n_atoms, n_elements):
    return float(m.predict_proba([[n_atoms, n_elements]])[0][1])


def predict_time(c, n_atoms, n_samples):
    t20 = np.polyval(c, n_atoms)
    return max(t20, 20.0) * (n_samples / 20.0)


def main():
    df = load()
    print(f"{len(df)} measured batches, "
          f"{int(df.n_samples.sum())} samples total\n")
    ym = fit_yield(df)
    tm = fit_time(df)

    # ---------------- figure -------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.8))

    ax = axes[0]
    colours = {1: "#8C8C8C", 2: "#4C72B0", 3: "#55A868", 4: "#C44E52", 5: "#8172B3"}
    for ne, g in df.groupby("n_elements"):
        ax.scatter(g.n_atoms, g.ratio, s=54, c=colours.get(int(ne), "#333"),
                   label=f"{int(ne)} elements", edgecolors="white", linewidths=.6,
                   alpha=.9)
    xs = np.arange(3, 41)
    for ne in (2, 3, 4):
        ax.plot(xs, [predict_yield(ym, x, ne) for x in xs], "--", lw=1.6,
                color=colours[ne], alpha=.75)
    ax.set_xlabel("Atoms in unit cell"); ax.set_ylabel("Composition-match ratio")
    ax.set_title("Yield falls with cell size and chemical complexity",
                 fontsize=11.5, fontweight="bold")
    ax.set_ylim(-.03, 1.05); ax.grid(alpha=.25); ax.legend(fontsize=8.5)

    ax = axes[1]
    ax.scatter(df.n_atoms, df.seconds * 20 / df.n_samples, s=54, c="#4C72B0",
               edgecolors="white", linewidths=.6)
    ax.plot(xs, np.polyval(tm, xs), "--", c="#C44E52", lw=1.8)
    ax.set_xlabel("Atoms in unit cell")
    ax.set_ylabel("Seconds per 20 samples")
    ax.set_title("Cost grows quadratically with cell size",
                 fontsize=11.5, fontweight="bold")
    ax.grid(alpha=.25)

    fig.tight_layout()
    fig.savefig(RES / "fig_scaling_model.png", dpi=220, bbox_inches="tight")
    print("saved fig_scaling_model.png\n")

    # ---------------- planning table ----------------------------------------
    TARGETS = [
        ("TiO2 (reference)", "TiO2"),
        ("SnO2 (contact)", "SnO2"),
        ("ZnTiO3 (oxide)", "ZnTiO3"),
        ("CsPbI3 (perovskite)", "CsPbI3"),
        ("CsSnI3 (Pb-free)", "CsSnI3"),
        ("CuInSe2 (CIS)", "CuInSe2"),
        ("Cu2ZnSnS4 (kesterite)", "Cu2ZnSnS4"),
        ("Cs2AgBiBr6 (double pv)", "Cs2AgBiBr6"),
    ]
    WANT = 10          # usable structures wanted per composition
    rows = []
    for label, f in TARGETS:
        comp = Composition(f).reduced_composition
        n0, ne = int(comp.num_atoms), len(comp.elements)
        # the paper sweeps multiplicities; cost the smallest cell and a 2x cell
        for mult in (1, 2):
            n = n0 * mult
            if n > 40:
                continue
            p = predict_yield(ym, n, ne)
            need = int(np.ceil(WANT / max(p, .01)))
            secs = predict_time(tm, n, need)
            rows.append({"system": label if mult == 1 else "", "elements": ne,
                         "atoms": n, "pred yield": round(p, 3),
                         f"samples for {WANT}": need,
                         "minutes": round(secs / 60, 1)})
    t = pd.DataFrame(rows)
    print(t.to_string(index=False))
    t.to_csv(RES / "scaling_estimates.csv", index=False)

    tot = t.minutes.sum()
    print(f"\nall systems, both cell sizes: {tot:.0f} min ({tot/60:.1f} h) of GPU time")


if __name__ == "__main__":
    main()
