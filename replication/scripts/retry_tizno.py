"""Retry TiZnO, which returned 0/20 valid samples at 12 atoms.

A 1:1:1 stoichiometry has to come out exactly right for every atom type, so a
single unlucky cell size can yield nothing. Sweep a few cell sizes with more
samples each before concluding the model cannot produce it.
"""
import json
import sys
import time
from pathlib import Path

import torch
from pymatgen.analysis.structure_matcher import StructureMatcher
from pymatgen.io.ase import AseAtomsAdaptor

from chemeleon import Chemeleon

TEXT = "O1 Ti1 Zn1"
WANT = "O1Ti1Zn1"
SIZES = [3, 6, 9, 15, 18]
N_SAMPLES = 30
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("results/zntio")


def main():
    (OUT / "gen").mkdir(parents=True, exist_ok=True)
    model = Chemeleon.load_composition_model()
    model = model.to("cuda" if torch.cuda.is_available() else "cpu").eval()
    sm = StructureMatcher(angle_tol=10)

    log, total = [], 0
    t0 = time.time()
    for n_atoms in SIZES:
        try:
            with torch.no_grad():
                gen = model.sample(text_input=TEXT, n_atoms=n_atoms,
                                   n_samples=N_SAMPLES) or []
        except Exception as exc:
            print(f"  n_atoms={n_atoms} failed: {exc}", flush=True)
            torch.cuda.empty_cache()
            continue

        valid = []
        for atoms in gen:
            st = AseAtomsAdaptor.get_structure(atoms)
            if max(st.lattice.abc) > 60:
                continue
            if st.composition.reduced_composition.alphabetical_formula.replace(" ", "") != WANT:
                continue
            valid.append(st)
        uniq = [g[0] for g in sm.group_structures(valid)] if valid else []
        for i, st in enumerate(uniq, 1):
            AseAtomsAdaptor.get_atoms(st).write(
                OUT / "gen" / f"gen_TiZnO_{len(st)}_{total + i}.cif")
        total += len(uniq)
        rec = {"n_atoms": n_atoms, "generated": len(gen), "valid": len(valid),
               "unique": len(uniq)}
        log.append(rec)
        print(f"  {rec}", flush=True)

    (OUT / "tizno_retry.json").write_text(json.dumps(log, indent=2))
    print(f"TiZnO total unique: {total}  ({(time.time()-t0)/60:.1f} min)")


if __name__ == "__main__":
    main()
