"""Export the known Cs-Bi-Br phases (MP-40 / Materials Project) as CIFs so they can be relaxed
with the authors' optimize.py using exactly the same settings as the generated structures.

Elemental Br is not in MP-40 (it is a molecular solid), so solid Br2 is built in its known
Cmca structure type and relaxed by MACE like everything else. It only anchors the Br corner of
the phase diagram.

Run from the project root:  python pipeline/export_known.py
"""
from pathlib import Path
import pandas as pd
from pymatgen.core import Composition, Structure, Lattice

ROOT = Path(__file__).resolve().parents[1]
MP_CSV = ROOT / "chemeleon/data/mp-40/mp-total.csv"
OUT = ROOT / "results/known_mp"
ELEMENTS = {"Cs", "Bi", "Br"}


def main():
    (OUT / "cifs").mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(MP_CSV)
    keep = df["composition"].apply(lambda c: {e.symbol for e in Composition(c).elements} <= ELEMENTS)
    known = df[keep].copy()
    rows = []
    for _, r in known.iterrows():
        st = Structure.from_str(r["cif"], fmt="cif")
        name = f"{r['material_id']}.cif"
        st.to(filename=str(OUT / "cifs" / name))
        rows.append({"file": name, "material_id": r["material_id"],
                     "formula": st.composition.reduced_formula,
                     "mp_e_hull": r["energy_above_hull"],
                     "space_group": r["space_group_symbol"], "n_atoms": len(st)})

    # Solid Br2, Cmca (No. 64), I2 structure type; approximate low-temperature cell.
    br2 = Structure.from_spacegroup("Cmce", Lattice.orthorhombic(6.59, 4.39, 8.67),
                                    ["Br"], [[0.0, 0.102, 0.133]])
    br2.to(filename=str(OUT / "cifs" / "Br2_Cmca_built.cif"))
    rows.append({"file": "Br2_Cmca_built.cif", "material_id": "Br2 (built, Cmca)",
                 "formula": "Br", "mp_e_hull": None, "space_group": "Cmce", "n_atoms": len(br2)})

    pd.DataFrame(rows).to_csv(OUT / "known_phases.csv", index=False)
    print(f"{len(rows)} known phases written to {OUT / 'cifs'}")


if __name__ == "__main__":
    main()
