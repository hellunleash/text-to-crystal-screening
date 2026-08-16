"""Smoke test: generate structures from a text prompt with pretrained Chemeleon.

Reproduces the README's minimal example on the local GPU and writes CIFs so the
output can be inspected in VESTA/pymatgen.
"""

import time
import torch
from ase.io import write

from chemeleon import Chemeleon

PROMPT = "A crystal structure of LiMnO4 with orthorhombic symmetry"
N_ATOMS = 6
N_SAMPLES = 3
OUT_DIR = "results/smoke_test"


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device: {device}")

    model = Chemeleon.load_general_text_model()
    model = model.to(device).eval()

    t0 = time.time()
    with torch.no_grad():
        atoms_list = model.sample(PROMPT, N_ATOMS, N_SAMPLES)
    print(f"sampling took {time.time() - t0:.1f}s for {N_SAMPLES} samples")

    import os

    os.makedirs(OUT_DIR, exist_ok=True)
    for i, atoms in enumerate(atoms_list):
        print(f"[{i}] formula={atoms.get_chemical_formula()} "
              f"cell={atoms.cell.cellpar().round(2)}")
        write(f"{OUT_DIR}/sample_{i}.cif", atoms)
    print(f"wrote {len(atoms_list)} CIFs to {OUT_DIR}/")

    peak = torch.cuda.max_memory_allocated() / 1e9 if device == "cuda" else 0
    print(f"peak GPU memory: {peak:.2f} GB")


if __name__ == "__main__":
    main()
