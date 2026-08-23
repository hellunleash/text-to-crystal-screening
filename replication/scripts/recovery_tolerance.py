"""Recovery count under different StructureMatcher tolerances.

The headline "4/7 recovered" depends on the matching tolerance, so report it
across settings rather than picking one. "repo" is what the paper's own sampling
script uses; "pymatgen default" is the strictest.
"""
import glob
from pathlib import Path
import warnings
import pandas as pd
from pymatgen.core import Structure
from pymatgen.analysis.structure_matcher import StructureMatcher

warnings.filterwarnings("ignore")
RES = Path(__file__).resolve().parents[1] / 'results' / 'tio2'
NAMES = {"mp-2657": "rutile", "mp-390": "anatase", "mp-1840": "brookite",
         "mp-554278": "TiO2-B", "mp-1439": "columbite", "mp-430": "P2_1/c",
         "mp-9173": "Pnma"}

kdf = pd.read_csv(RES / "known_tio2.csv")
known = [(NAMES.get(r.material_id, r.material_id),
          Structure.from_str(r.cif, fmt="cif")) for r in kdf.itertuples()]
raw = [Structure.from_file(f) for f in sorted(glob.glob(str(RES / "gen" / "*.cif")))]
rel = [Structure.from_file(f) for f in sorted(glob.glob(str(RES / "relaxed" / "*.cif")))]

settings = {
    "pymatgen default (ltol .2 stol .3 ang 5)": dict(),
    "repo (ltol .2 stol .3 ang 10)": dict(angle_tol=10),
    "ours, loosened (ltol .3 stol .5 ang 10)": dict(ltol=.3, stol=.5, angle_tol=10),
}

rows = []
for name, kw in settings.items():
    sm = StructureMatcher(**kw)
    for label, gens in (("raw", raw), ("relaxed", rel)):
        hits = [lab for lab, st in known if any(sm.fit(st, g) for g in gens)]
        rows.append({"tolerance": name, "structures": label,
                     "recovered": f"{len(hits)}/7", "which": ", ".join(sorted(hits))})
print(pd.DataFrame(rows).to_string(index=False))
pd.DataFrame(rows).to_csv(RES / "recovery_tolerance.csv", index=False)
