"""Energy above the convex hull for the relaxed generated Cs-Bi-Br structures (paper Fig. 4b step).

All energies come from the same MACE-MP model and settings that optimize.py used (default
mace_mp model, float32, GPU); the known Materials Project phases were relaxed with the same
optimize.py, so ours and theirs are compared like with like. DFT is not part of this study.

Steps
1. MACE energy of every relaxed known phase and every relaxed generated structure.
2. Phase diagram of the known phases -> energy above hull of each generated structure
   (negative = below the known hull).
3. Remove duplicates among the relaxed generated structures (StructureMatcher defaults, per
   formula), keeping the lowest-energy member of each group.
4. Match each unique structure against the known phases of the same formula (recovered vs new).
5. Metastable = below 0.15 eV/atom above the hull (paper's threshold).
6. Combined phase diagram (known + generated) and a ternary plot.

Run from the project root:  python pipeline/hull.py
"""
from collections import defaultdict
from pathlib import Path

import pandas as pd
from ase.io import read
from mace.calculators import mace_mp
from pymatgen.analysis.phase_diagram import PDEntry, PhaseDiagram, PDPlotter
from pymatgen.analysis.structure_matcher import StructureMatcher
from pymatgen.io.ase import AseAtomsAdaptor
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
GEN_DIR = ROOT / "results/csbibr_nav/relaxed"
KNOWN_DIR = ROOT / "results/known_mp/relaxed"
KNOWN_CSV = ROOT / "results/known_mp/known_phases.csv"
OUT = ROOT / "results/csbibr_analysis"
THRESHOLD = 0.15  # eV/atom, paper's metastability threshold


def spacegroup(st):
    try:
        return SpacegroupAnalyzer(st, symprec=0.1).get_space_group_symbol()
    except Exception:
        return "?"


def energies(files, calc, label):
    out = []
    for f in tqdm(files, desc=label):
        atoms = read(f)
        atoms.calc = calc
        e = float(atoms.get_potential_energy())
        out.append((f, AseAtomsAdaptor.get_structure(atoms), e))
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    calc = mace_mp(device="cuda", default_dtype="float32")  # same as optimize.py defaults

    # 1. known phases
    meta = pd.read_csv(KNOWN_CSV).set_index("file")
    known = energies(sorted(KNOWN_DIR.glob("opt_*.cif")), calc, "known")
    known_rows, known_entries, known_structs = [], [], defaultdict(list)
    for f, st, e in known:
        src = f.name[4:]
        m = meta.loc[src]
        known_entries.append(PDEntry(st.composition, e, name=m["material_id"]))
        known_structs[st.composition.reduced_formula].append((m["material_id"], st))
        known_rows.append({"material_id": m["material_id"], "formula": st.composition.reduced_formula,
                           "mp_space_group": m["space_group"], "n_atoms": len(st),
                           "mace_e_per_atom": e / len(st), "mp_dft_e_hull": m["mp_e_hull"]})
    pd_known = PhaseDiagram(known_entries)
    for r, ent in zip(known_rows, known_entries):
        r["mace_e_hull"] = pd_known.get_e_above_hull(ent)
    known_df = pd.DataFrame(known_rows).sort_values(["formula", "mace_e_hull"])
    known_df.to_csv(OUT / "known_mace.csv", index=False)
    missing = sorted(set(meta["material_id"]) - set(known_df["material_id"]))

    # 2. generated structures
    gen = energies(sorted(GEN_DIR.glob("opt_*.cif")), calc, "generated")
    rows = []
    for f, st, e in gen:
        ent = PDEntry(st.composition, e, name=f.name)
        _, eh = pd_known.get_decomp_and_e_above_hull(ent, allow_negative=True)
        rows.append({"file": f.name, "formula": st.composition.reduced_formula, "n_atoms": len(st),
                     "mace_e_per_atom": e / len(st), "e_hull": eh, "_st": st, "_e": e})

    # 3. duplicates after relaxation (per formula), keep lowest energy of each group
    sm = StructureMatcher()
    by_formula = defaultdict(list)
    for r in rows:
        by_formula[r["formula"]].append(r)
    unique = []
    for formula, rs in by_formula.items():
        groups = sm.group_structures([r["_st"] for r in rs])
        lookup = {id(r["_st"]): r for r in rs}
        for g in groups:
            members = sorted((lookup[id(s)] for s in g), key=lambda r: r["e_hull"])
            best = members[0]
            best["n_duplicates"] = len(members)
            for m in members:
                m["representative"] = best["file"]
            unique.append(best)

    # 4. recovered known phase or new
    for r in unique:
        r["space_group"] = spacegroup(r["_st"])
        r["matches_known"] = next((mid for mid, kst in known_structs.get(r["formula"], [])
                                   if sm.fit(r["_st"], kst)), "")
        r["metastable"] = r["e_hull"] < THRESHOLD

    cols = ["file", "formula", "n_atoms", "space_group", "mace_e_per_atom", "e_hull",
            "metastable", "matches_known", "n_duplicates"]
    uni_df = pd.DataFrame(unique)[cols].sort_values(["formula", "e_hull"])
    uni_df.to_csv(OUT / "generated_unique.csv", index=False)
    pd.DataFrame(rows)[["file", "formula", "n_atoms", "mace_e_per_atom", "e_hull", "representative"]] \
        .to_csv(OUT / "generated_all.csv", index=False)

    # 6. combined phase diagram
    gen_entries = [PDEntry(r["_st"].composition, r["_e"], name=r["file"]) for r in unique]
    pd_all = PhaseDiagram(known_entries + gen_entries)
    new_stable = sorted(e.name for e in pd_all.stable_entries if e.name.startswith("opt_"))
    try:
        plotter = PDPlotter(pd_all, backend="matplotlib", show_unstable=THRESHOLD)
        ax = plotter.get_plot()
        ax.figure.savefig(OUT / "fig4b_phase_diagram.png", dpi=200, bbox_inches="tight")
    except Exception as exc:
        print(f"phase-diagram plot skipped: {exc}")

    # summary
    new = uni_df[uni_df["matches_known"] == ""]
    lines = [
        f"Known phases relaxed: {len(known_df)} of {len(meta)}"
        + (f" (failed: {', '.join(missing)})" if missing else ""),
        f"Generated relaxed structures: {len(rows)}; unique after relaxation: {len(uni_df)}",
        f"Unique metastable (< {THRESHOLD} eV/atom): {int(uni_df['metastable'].sum())}",
        f"  of which match a known phase: {int((uni_df['metastable'] & (uni_df['matches_known'] != '')).sum())}",
        f"  of which new: {int(new['metastable'].sum())}",
        f"Generated structures on the combined hull: {len(new_stable)} {new_stable}",
        "",
        "Known phases recovered (unique generated structure matches the MP structure):",
    ]
    for _, k in known_df.iterrows():
        hit = uni_df[uni_df["matches_known"] == k["material_id"]]
        if len(hit):
            lines.append(f"  {k['material_id']:<12} {k['formula']:<10} {k['mp_space_group']:<8} "
                         f"matched by {len(hit)} unique structure(s)")
    lines += ["", "Per formula: unique / metastable / new metastable / lowest e_hull (eV/atom)"]
    for formula, g in uni_df.groupby("formula"):
        nm = g[g["matches_known"] == ""]
        lines.append(f"  {formula:<10} {len(g):4d} {int(g['metastable'].sum()):4d} "
                     f"{int(nm['metastable'].sum()):4d}   {g['e_hull'].min():+.3f}")
    text = "\n".join(lines)
    (OUT / "summary.txt").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
