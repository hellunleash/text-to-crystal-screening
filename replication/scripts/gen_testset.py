"""Generate structures from MP-40 test-set general-text prompts (paper Fig. 3).

One run feeds three figures:
  3a  composition-matching ratio vs number of atoms (box plot over prompts)
  3c  t-SNE of Magpie composition embeddings, train / test / generated
  3d  t-SNE of CrystalNN fingerprints for the same structures

The paper samples 20 structures per test prompt; we keep that and stratify the
prompts across the paper's atom-count bins (10/20/30/40) so each box has an equal
number of prompts. Results are appended after every prompt so the run is
resumable and cannot lose everything.
"""

import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from pymatgen.core import Structure, Composition
from pymatgen.io.ase import AseAtomsAdaptor

from chemeleon import Chemeleon

warnings.filterwarnings("ignore")

N_SAMPLES = 20
PER_BIN = int(sys.argv[1]) if len(sys.argv) > 1 else 10
BINS = [10, 20, 30, 40]
OUT = Path(__file__).resolve().parents[1] / 'results' / 'testset'
CIF_DIR = OUT / "gen"
REC = OUT / "records.jsonl"


def pick_prompts(seed=0):
    df = pd.read_csv(str(Path(__file__).resolve().parents[1].parent / 'chemeleon' / 'data' / 'mp-40' / 'test.csv'))
    rows = []
    for _, r in df.iterrows():
        try:
            st = Structure.from_str(r["cif"], fmt="cif")
        except Exception:
            continue
        rows.append({"material_id": r["material_id"], "prompt": r["prompt"],
                     "natoms": len(st),
                     "formula": st.composition.reduced_composition
                                  .alphabetical_formula.replace(" ", "")})
    d = pd.DataFrame(rows)
    rng = np.random.default_rng(seed)
    picked = []
    lo = 0
    for hi in BINS:
        sub = d[(d.natoms > lo) & (d.natoms <= hi)]
        if len(sub):
            take = sub.iloc[rng.permutation(len(sub))[:PER_BIN]]
            picked.append(take.assign(bin=hi))
        lo = hi
    return pd.concat(picked, ignore_index=True)


def main():
    CIF_DIR.mkdir(parents=True, exist_ok=True)
    sel = pick_prompts()
    sel.to_csv(OUT / "selected_prompts.csv", index=False)
    print(f"selected {len(sel)} prompts", flush=True)
    print(sel.groupby("bin").size().to_dict(), flush=True)

    done = set()
    if REC.exists():
        for line in REC.read_text(encoding="utf-8").splitlines():
            if line.strip():
                done.add(json.loads(line)["material_id"])
        print(f"resuming, {len(done)} already done", flush=True)

    model = Chemeleon.load_general_text_model()
    model = model.to("cuda" if torch.cuda.is_available() else "cpu").eval()

    t_start = time.time()
    for i, r in sel.iterrows():
        if r.material_id in done:
            continue
        t0 = time.time()
        with torch.no_grad():
            gen = model.sample(text_input=r.prompt, n_atoms=int(r.natoms),
                               n_samples=N_SAMPLES)
        gen = gen or []

        n_match = 0
        for j, atoms in enumerate(gen):
            st = AseAtomsAdaptor.get_structure(atoms)
            f = st.composition.reduced_composition.alphabetical_formula.replace(" ", "")
            ok = (f == r.formula)
            n_match += ok
            atoms.write(CIF_DIR / f"{r.material_id}_{j}_{'hit' if ok else 'miss'}.cif")

        rec = {"material_id": r.material_id, "prompt": r.prompt,
               "natoms": int(r.natoms), "bin": int(r["bin"]),
               "target_formula": r.formula, "n_samples": len(gen),
               "n_match": int(n_match),
               "ratio": round(n_match / len(gen), 4) if gen else 0.0,
               "seconds": round(time.time() - t0, 1)}
        with REC.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec) + "\n")
        print(f"[{i+1}/{len(sel)}] {r.material_id} n={r.natoms} "
              f"ratio={rec['ratio']} ({rec['seconds']}s, "
              f"elapsed {(time.time()-t_start)/60:.1f} min)", flush=True)

    print("DONE total minutes:", round((time.time() - t_start) / 60, 1))


if __name__ == "__main__":
    main()
