"""Generate TiO2 polymorphs, following the authors' method, with checkpointing.

Mirrors chemeleon/scripts/sample_target_composition.py: the same multiplicity
sweep (1..max_factor while natoms <= max_natoms), the same validity filters
(no cell edge > 60 A, reduced composition must equal the target) and the same
StructureMatcher(angle_tol=10).

Two departures, both deliberate:

  1. De-duplication runs per multiplicity as well as globally at the end. The
     original de-duplicates only once, over everything. Per-multiplicity grouping
     is what makes incremental saving possible; the final global pass is still
     applied, so the saved set matches what the original would produce.

  2. Structures are written after each multiplicity. The original writes only
     after the whole sweep finishes, so an interrupted run loses everything.

Paper reference: "Using Chemeleon, 549 TiO2 potential polymorphs ... were sampled
with compositions ranging in multiplicity from 1 to 13."

Usage
-----
    python gen_tio2.py --n_samples 30 --max_factor 13
    python gen_tio2.py --n_samples 5 --max_factor 2 --save_dir results/smoke
"""

import json
import time
import warnings
from collections import defaultdict
from pathlib import Path

import torch
from fire import Fire

from pymatgen.core import Composition, Structure
from pymatgen.io.ase import AseAtomsAdaptor
from pymatgen.analysis.structure_matcher import StructureMatcher

from chemeleon.modules.chemeleon import Chemeleon

warnings.filterwarnings("ignore")


def gen_tio2(
    target_composition: str = "TiO2",
    n_samples: int = 30,
    max_natoms: int = 40,
    max_factor: int = 13,
    save_dir: str = "results/tio2",
):
    save_dir = Path(save_dir)
    gen_dir = save_dir / "gen"
    gen_dir.mkdir(parents=True, exist_ok=True)

    model = Chemeleon.load_composition_model()
    model = model.to("cuda" if torch.cuda.is_available() else "cpu").eval()
    print(f"Text targets: {model.hparams.text_targets}")

    reduced = Composition(target_composition).reduced_composition
    comp = reduced.alphabetical_formula
    reduced_natoms = int(reduced.num_atoms)
    sm = StructureMatcher(angle_tol=10)          # the original's setting
    print(f"target composition: {comp}  (reduced: {reduced_natoms} atoms)")

    all_valid = []
    log = []
    t_start = time.time()

    for f in range(1, max_factor + 1):
        n_atoms = reduced_natoms * f
        if n_atoms > max_natoms:
            break
        t0 = time.time()
        print(f"Sampling {n_samples} structures for {comp} with {n_atoms} atoms...",
              flush=True)

        try:
            with torch.no_grad():
                gen_atoms_list = model.sample(
                    text_input=comp, n_atoms=n_atoms, n_samples=n_samples
                )
        except Exception as exc:
            print(f"  sampling failed ({type(exc).__name__}: {exc}); skipping size")
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            continue
        if gen_atoms_list is None:
            continue

        # validity check, as in the original
        valid = []
        for atoms in gen_atoms_list:
            st = AseAtomsAdaptor.get_structure(atoms)
            if max(st.lattice.abc) > 60:
                continue
            if st.composition.reduced_composition.alphabetical_formula != comp:
                continue
            valid.append(st)
        all_valid.extend(valid)

        # checkpoint this multiplicity
        unique = [g[0] for g in sm.group_structures(valid)] if valid else []
        for j, st in enumerate(unique, 1):
            c = st.composition.reduced_composition.alphabetical_formula.replace(" ", "")
            AseAtomsAdaptor.get_atoms(st).write(gen_dir / f"gen_{c}_{len(st)}_{j}.cif")

        rec = {"factor": f, "n_atoms": n_atoms, "generated": len(gen_atoms_list),
               "valid": len(valid), "unique": len(unique),
               "seconds": round(time.time() - t0, 1)}
        log.append(rec)
        print(f"  {rec}  (elapsed {(time.time()-t_start)/60:.1f} min)", flush=True)
        (save_dir / "gen_log.json").write_text(json.dumps(log, indent=2))

    # final global de-duplication, as in the original
    final = [g[0] for g in sm.group_structures(all_valid)] if all_valid else []
    print(f"Number of final unique structures: {len(final)}")

    final_dir = save_dir / "final"
    final_dir.mkdir(parents=True, exist_ok=True)
    idx = defaultdict(int)
    for st in final:
        c = st.composition.reduced_composition.alphabetical_formula.replace(" ", "")
        idx[c] += 1
        atoms = AseAtomsAdaptor.get_atoms(st)
        atoms.write(final_dir / f"gen_{c}_{len(atoms)}_{idx[c]}.cif")
    print(f"Results saved in {final_dir}")

    total = sum(r["generated"] for r in log)
    ok = sum(r["valid"] for r in log)
    if total:
        print(f"Composition matching: {ok}/{total} = {ok/total:.3f}")
    print(f"DONE total minutes: {(time.time() - t_start)/60:.1f}")


if __name__ == "__main__":
    Fire(gen_tio2)
