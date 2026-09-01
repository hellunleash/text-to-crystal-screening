"""Zn-Ti-O composition navigation, following the authors' method.

This mirrors chemeleon/scripts/navigate_chemical_system.py: the SMACT-filtered
composition enumeration, the multiplicity sweep, the validity filters, the
per-composition and global de-duplication, and the same default parameters.

Two things are deliberately kept from our own version:

  1. The kept-structure test. The original keeps any generated structure whose
     reduced composition lands anywhere in the valid set; this keeps only exact
     matches to the composition that was requested. Off-target structures are
     counted and reported rather than silently retained, so the composition
     matching rate is measurable.

  2. Incremental saving. The original writes CIFs only after every composition
     completes, so an interrupted run loses all of its work - on a multi-hour job
     that is a real risk. Structures are written after each composition, and a
     re-run resumes from what is already on disk.

Everything else follows the original.

Usage
-----
    python gen_zntio.py --n_samples 20 --max_natoms 20

Cost is dominated by n_samples and max_natoms (sampling scales roughly with the
square of the atom count). Do NOT reduce max_factor: the multiplicity sweep is
what lets the model find a workable cell size, and cutting it makes compositions
fail outright.
"""

import itertools
import json
import time
import warnings
from collections import defaultdict
from pathlib import Path

import torch
from fire import Fire
from tqdm import tqdm

from pymatgen.core import Composition
from pymatgen.io.ase import AseAtomsAdaptor
from pymatgen.analysis.structure_matcher import StructureMatcher

from smact.screening import smact_validity
from chemeleon.modules.chemeleon import Chemeleon

warnings.filterwarnings("ignore")


def gen_zntio(
    elements: list = ["Zn", "Ti", "O"],
    max_stoich: int = 8,
    n_samples: int = 20,
    max_natoms: int = 20,
    max_factor: int = 13,
    save_dir: str = "results/zntio",
    only_compositions: str = None,
):
    model = Chemeleon.load_composition_model()
    model = model.to("cuda" if torch.cuda.is_available() else "cpu").eval()
    print(f"Text targets: {model.hparams.text_targets}")

    save_dir = Path(save_dir)
    partial_dir = save_dir / "_partial"
    partial_dir.mkdir(parents=True, exist_ok=True)

    # ---- valid compositions: SMACT chemical filter, as in the original -------
    all_compositions = [
        Composition({el: amt for el, amt in zip(elements, amt_list)}).reduced_composition
        for amt_list in itertools.product(range(max_stoich + 1), repeat=len(elements))
        if max(amt_list) > 0
    ]
    valid_compositions = [c for c in all_compositions if smact_validity(c)]
    unique_valid_compositions = list(set(valid_compositions))
    print(
        f"Number of unique valid compositions: "
        f"{len(unique_valid_compositions)} out of {len(all_compositions)}"
    )

    if only_compositions:
        wanted = {
            Composition(c).reduced_composition.alphabetical_formula
            for c in only_compositions.split(",")
        }
        unique_valid_compositions = [
            c for c in unique_valid_compositions if c.alphabetical_formula in wanted
        ]
        print(f"Restricted to {len(unique_valid_compositions)} compositions")

    # ---- sampling -----------------------------------------------------------
    sm = StructureMatcher()          # the original's setting: pymatgen defaults
    collections_gen_st = []
    log = []
    t_start = time.time()

    for comp_obj in tqdm(unique_valid_compositions):
        reduced_natoms = int(comp_obj.num_atoms)
        comp = comp_obj.reduced_composition.alphabetical_formula
        tag = comp.replace(" ", "")

        # resume: this composition was completed by an earlier run
        done = sorted(partial_dir.glob(f"gen_{tag}_*.cif"))
        if done:
            print(f"[{comp}] already done ({len(done)} structures), skipping")
            for f in done:
                from pymatgen.core import Structure
                collections_gen_st.append(Structure.from_file(f))
            continue

        print(f"Sampling for {comp}")
        t0 = time.time()
        valid_gen_st_list = []
        n_generated = n_offtarget = 0

        # multiplicity sweep, exactly as the original
        for f in range(1, max_factor + 1):
            if reduced_natoms * f > max_natoms:
                break
            n_atoms = reduced_natoms * f
            print(f"Sampling {n_samples} structures for {comp} with {n_atoms} atoms...")

            try:
                with torch.no_grad():
                    gen_atoms_list = model.sample(
                        text_input=comp, n_atoms=n_atoms, n_samples=n_samples
                    )
            except Exception as exc:      # a transient CUDA fault should not kill the queue
                print(f"  sampling failed ({type(exc).__name__}: {exc}); skipping size")
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                continue
            if gen_atoms_list is None:
                continue

            gen_st_list = [AseAtomsAdaptor.get_structure(a) for a in gen_atoms_list]
            n_generated += len(gen_st_list)

            # validity check
            for st in gen_st_list:
                if max(st.lattice.abc) > 60:
                    continue
                # KEPT FROM OUR VERSION: exact match to the requested composition.
                # The original accepts any composition inside the valid set.
                if st.composition.reduced_composition.alphabetical_formula != comp:
                    n_offtarget += 1
                    continue
                valid_gen_st_list.append(st)

        # per-composition unique structures, as in the original
        unique_gen_st_list = (
            [out[0] for out in sm.group_structures(valid_gen_st_list)]
            if valid_gen_st_list else []
        )
        print(f"Number of unique structures: {len(unique_gen_st_list)}")
        collections_gen_st.extend(unique_gen_st_list)

        # KEPT FROM OUR VERSION: write this composition's structures now
        for j, st in enumerate(unique_gen_st_list, 1):
            AseAtomsAdaptor.get_atoms(st).write(
                partial_dir / f"gen_{tag}_{len(st)}_{j}.cif"
            )

        rec = {
            "composition": comp, "reduced_natoms": reduced_natoms,
            "generated": n_generated, "on_target": len(valid_gen_st_list),
            "off_target": n_offtarget, "unique": len(unique_gen_st_list),
            "seconds": round(time.time() - t0, 1),
        }
        log.append(rec)
        print(f"  {rec}  (elapsed {(time.time()-t_start)/60:.1f} min)", flush=True)
        (save_dir / "gen_log.json").write_text(json.dumps(log, indent=2))

    # ---- final global de-duplication, as in the original --------------------
    collections_gen_st = (
        [out[0] for out in sm.group_structures(collections_gen_st)]
        if collections_gen_st else []
    )
    print(f"Number of final unique structures: {len(collections_gen_st)}")

    idx_list = defaultdict(int)
    for st in collections_gen_st:
        comp = st.composition.reduced_composition.alphabetical_formula.replace(" ", "")
        idx_list[comp] += 1
        atoms = AseAtomsAdaptor.get_atoms(st)
        atoms.write(save_dir / f"gen_{comp}_{len(atoms)}_{idx_list[comp]}.cif")
    print(f"Results saved in {save_dir}")

    total = sum(r["generated"] for r in log)
    on = sum(r["on_target"] for r in log)
    if total:
        print(f"Composition matching: {on}/{total} = {on/total:.3f}")
    print(f"DONE total minutes: {(time.time() - t_start)/60:.1f}")


if __name__ == "__main__":
    Fire(gen_zntio)
