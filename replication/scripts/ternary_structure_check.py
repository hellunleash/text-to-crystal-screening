"""Apply the TiO2 test (structure matching) to the ternary set.

For TiO2 we asked a hard question: does a generated structure match a specific
known polymorph? For Zn-Ti-O we only asked whether the composition came out
right. Those are different bars. This applies the harder bar to the ternary
structures so the two are comparable.
"""
import glob
import warnings
from pathlib import Path

import pandas as pd
from pymatgen.analysis.structure_matcher import StructureMatcher
from pymatgen.core import Composition, Structure

warnings.filterwarnings("ignore")

R = Path(__file__).resolve().parents[1]
GEN = R / "results" / "zntio" / "gen"


def reduced(s):
    try:
        return Composition(s).reduced_composition.alphabetical_formula.replace(" ", "")
    except Exception:
        return None


def main():
    mp = pd.read_csv(R.parent / "chemeleon/data/mp-40/mp-total.csv")
    mp["red"] = mp.composition.map(reduced)

    targets = sorted({Path(f).name.split("_")[1] for f in glob.glob(str(GEN / "*.cif"))})
    sm = StructureMatcher(angle_tol=10)      # the repo's setting, same as TiO2

    rows = []
    for t in targets:
        want = reduced(t)
        known = mp[mp.red == want]
        gens = [Structure.from_file(f) for f in sorted(GEN.glob(f"gen_{t}_*.cif"))]

        n_match, matched_ids = 0, []
        for _, k in known.iterrows():
            ks = Structure.from_str(k.cif, fmt="cif")
            if any(sm.fit(ks, g) for g in gens):
                n_match += 1
                matched_ids.append(k.material_id)
        rows.append({"target": t, "generated": len(gens),
                     "known_in_MP40": len(known), "structure_matches": n_match,
                     "matched": ",".join(matched_ids)})

    df = pd.DataFrame(rows)
    print(df.to_string(index=False))
    df.to_csv(R / "results" / "zntio" / "structure_check.csv", index=False)

    tot_known = df.known_in_MP40.sum()
    tot_hit = df.structure_matches.sum()
    print(f"\ncomposition targets requested : {len(targets)}")
    print(f"compositions generated        : {(df.generated > 0).sum()}/{len(targets)}")
    print(f"known Zn-Ti-O structures in MP-40 for those compositions: {tot_known}")
    print(f"of those, structurally reproduced: {tot_hit}")


if __name__ == "__main__":
    main()
