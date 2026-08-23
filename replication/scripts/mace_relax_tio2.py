"""MACE-MP energies and relaxation for the generated TiO2 polymorphs.

Two things the paper does with MACE-MP:

  1. Metastability metric - "the proportion of 20 sampled structures [with] an
     energy within 0.1 eV/atom of the ground truth structure's energy, based on
     MACE-MP ... without performing geometric optimization". Computed here as a
     single-point energy on the raw generated structures.

  2. Preliminary geometry optimisation before DFT. We relax cell + positions with
     FIRE, which also lets us re-test polymorph recovery on relaxed structures -
     a raw diffusion sample can be a slightly distorted version of a known phase.

Runs on CPU so it does not contend with a generation job on the GPU.
"""

import glob
import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from ase.filters import FrechetCellFilter
from ase.optimize import FIRE
from mace.calculators import mace_mp
from pymatgen.analysis.structure_matcher import StructureMatcher
from pymatgen.core import Structure
from pymatgen.io.ase import AseAtomsAdaptor

warnings.filterwarnings("ignore")

RES = Path(__file__).resolve().parents[1] / 'results' / 'tio2'
FMAX, STEPS = 0.05, 250
NAMES = {"mp-2657": "rutile", "mp-390": "anatase", "mp-1840": "brookite",
         "mp-554278": "TiO2-B", "mp-1439": "columbite-type",
         "mp-430": "TiO2 (P2_1/c)", "mp-9173": "TiO2 (Pnma)"}


def epa(atoms, calc):
    atoms = atoms.copy()
    atoms.calc = calc
    return atoms.get_potential_energy() / len(atoms)


def relax(atoms, calc):
    atoms = atoms.copy()
    atoms.calc = calc
    opt = FIRE(FrechetCellFilter(atoms), logfile=None)
    opt.run(fmax=FMAX, steps=STEPS)
    return atoms, atoms.get_potential_energy() / len(atoms)


def main():
    calc = mace_mp(model="small", device="cpu", default_dtype="float64")

    # ---- reference: known polymorphs --------------------------------------
    known_df = pd.read_csv(RES / "known_tio2.csv")
    known, klabel = [], []
    for _, r in known_df.iterrows():
        known.append(Structure.from_str(r["cif"], fmt="cif"))
        klabel.append(NAMES.get(r["material_id"], r["material_id"]))
    known_e = [epa(AseAtomsAdaptor.get_atoms(s), calc) for s in known]
    e_ground = min(known_e)
    print("known polymorph energies (eV/atom):")
    for l, e in sorted(zip(klabel, known_e), key=lambda x: x[1]):
        print(f"  {l:<16}{e:9.4f}   (+{e - e_ground:.4f} vs ground state)")
    print(f"ground-state reference: {e_ground:.4f} eV/atom", flush=True)

    # ---- generated structures ---------------------------------------------
    files = sorted(glob.glob(str(RES / "gen" / "*.cif")))
    rows = []
    t0 = time.time()
    for i, f in enumerate(files):
        st = Structure.from_file(f)
        atoms = AseAtomsAdaptor.get_atoms(st)
        try:
            e_raw = epa(atoms, calc)
            r_atoms, e_rel = relax(atoms, calc)
            AseAtomsAdaptor.get_structure(r_atoms).to(
                filename=str(RES / "relaxed" / Path(f).name))
            rows.append({"file": Path(f).name, "natoms": len(atoms),
                         "e_raw": e_raw, "e_relaxed": e_rel,
                         "dE_raw": e_raw - e_ground, "dE_relaxed": e_rel - e_ground})
        except Exception as exc:
            print("  failed", Path(f).name, exc)
        if (i + 1) % 20 == 0:
            print(f"  {i+1}/{len(files)}  ({(time.time()-t0)/60:.1f} min)", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(RES / "mace_energies.csv", index=False)

    meta_raw = float((df.dE_raw < 0.1).mean())
    meta_rel = float((df.dE_relaxed < 0.1).mean())
    print(f"\nMetastability (within 0.1 eV/atom of ground state)")
    print(f"  raw generated     : {meta_raw:.3f}  ({int((df.dE_raw<0.1).sum())}/{len(df)})")
    print(f"  after relaxation  : {meta_rel:.3f}  ({int((df.dE_relaxed<0.1).sum())}/{len(df)})")
    print(f"  median dE relaxed : {df.dE_relaxed.median():.3f} eV/atom")

    # ---- recovery re-test on relaxed structures ---------------------------
    sm = StructureMatcher(ltol=0.3, stol=0.5, angle_tol=10)
    relaxed = [Structure.from_file(p) for p in
               sorted(glob.glob(str(RES / "relaxed" / "*.cif")))]
    rec = []
    for st, lab in zip(known, klabel):
        n = sum(1 for g in relaxed if sm.fit(st, g))
        rec.append({"polymorph": lab, "matches_after_relax": n})
        print(f"  {lab:<16} matches after relaxation: {n}")
    pd.DataFrame(rec).to_csv(RES / "recovery_relaxed.csv", index=False)

    json.dump({"e_ground": e_ground, "metastability_raw": meta_raw,
               "metastability_relaxed": meta_rel,
               "known": dict(zip(klabel, known_e))},
              open(RES / "mace_summary.json", "w"), indent=2)
    print("DONE", round((time.time() - t0) / 60, 1), "min")


if __name__ == "__main__":
    (RES / "relaxed").mkdir(parents=True, exist_ok=True)
    main()
