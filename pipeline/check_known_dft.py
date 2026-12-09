"""Have any of our generated structures already been calculated with DFT somewhere?

Downloads every Cs-Bi-Br structure (ternary, plus the Cs-Br and Bi-Br binaries) from public DFT
databases through their OPTIMADE APIs (no key needed), plus the COD for experimental structures, and
matches all 346 distinct generated structures against them with pymatgen's StructureMatcher
(default tolerances, volume scaled, so MACE vs PBE cell sizes do not matter).

Writes   results/known_dft/db_structures/*.cif     every downloaded structure
         results/known_dft/db_entries.csv           what each database holds (id, formula, space group, stability fields)
         results/known_dft/matches.csv              generated structure -> matching database entries
Run with the project venv:  python pipeline/check_known_dft.py
"""
import csv
import json
import time
from pathlib import Path

import requests
from pymatgen.analysis.structure_matcher import StructureMatcher
from pymatgen.core import Lattice, Structure
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT = RES / "known_dft"
DBDIR = OUT / "db_structures"
GEN = RES / "csbibr_nav" / "relaxed"

PROVIDERS = {   # name: (base url, DFT?)
    "MP": ("https://optimade.materialsproject.org/v1/structures", True),
    "OQMD": ("https://oqmd.org/optimade/v1/structures", True),
    "Alexandria": ("https://alexandria.icams.rub.de/pbe/v1/structures", True),
    "GNoME": ("https://optimade-gnome.odbx.science/v1/structures", True),
    "JARVIS": ("https://jarvis.nist.gov/optimade/jarvisdft/v1/structures", True),
    "COD": ("https://www.crystallography.net/cod/optimade/v1/structures", False),
}
FILTERS = [
    'elements HAS ALL "Bi","Br","Cs" AND nelements=3',
    'elements HAS ALL "Br","Cs" AND nelements=2',
    'elements HAS ALL "Bi","Br" AND nelements=2',
]
HEAD = {"User-Agent": "optimade-structure-check/1.0"}


def fetch(name, url):
    rows = []
    for flt in FILTERS:
        nxt, params = url, {"filter": flt, "page_limit": 100, "response_format": "json"}
        while nxt:
            for attempt in range(3):
                try:
                    r = requests.get(nxt, params=params, headers=HEAD, timeout=90)
                    r.raise_for_status()
                    js = r.json()
                    break
                except Exception as e:  # noqa: BLE001
                    err = e
                    time.sleep(3)
            else:
                print(f"  {name}: failed on {flt!r}: {err}")
                break
            rows += js.get("data", [])
            nxt = (js.get("links") or {}).get("next")
            if isinstance(nxt, dict):
                nxt = nxt.get("href")
            params = None
    return rows


def to_structure(attr):
    lat = attr.get("lattice_vectors")
    pos = attr.get("cartesian_site_positions")
    sp = attr.get("species_at_sites")
    if not (lat and pos and sp):
        return None
    sym = {s["name"]: s["chemical_symbols"][0] for s in attr.get("species", [])} or {}
    species = [sym.get(x, x) for x in sp]
    try:
        return Structure(Lattice(lat), species, pos, coords_are_cartesian=True)
    except Exception:  # noqa: BLE001
        return None


def main():
    DBDIR.mkdir(parents=True, exist_ok=True)
    db = []
    for name, (url, dft) in PROVIDERS.items():
        rows = fetch(name, url)
        n_ok = 0
        for e in rows:
            a = e.get("attributes", {})
            s = to_structure(a)
            if s is None:
                continue
            if any(el.symbol not in ("Cs", "Bi", "Br") for el in s.composition.elements):
                continue
            n_ok += 1
            ident = str(e.get("id"))
            extra = {k: v for k, v in a.items()
                     if k.startswith("_") and any(w in k.lower() for w in
                                                  ("hull", "stab", "formation", "energy", "gap", "icsd"))
                     and not isinstance(v, (dict, list))}
            try:
                sg = SpacegroupAnalyzer(s, symprec=0.1).get_space_group_symbol()
            except Exception:  # noqa: BLE001
                sg = "?"
            fn = f"{name}_{ident}".replace("/", "_").replace(":", "_") + ".cif"
            s.to(filename=str(DBDIR / fn))
            db.append({"db": name, "dft": dft, "id": ident, "formula": s.composition.reduced_formula,
                       "space_group": sg, "n_sites": len(s), "file": fn, "extra": json.dumps(extra),
                       "structure": s})
        print(f"{name}: {len(rows)} entries returned, {n_ok} usable Cs-Bi-Br structures")

    with open(OUT / "db_entries.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["db", "dft", "id", "formula", "space_group", "n_sites", "file", "stability_fields"])
        for r in sorted(db, key=lambda r: (r["formula"], r["db"], r["id"])):
            w.writerow([r["db"], r["dft"], r["id"], r["formula"], r["space_group"], r["n_sites"], r["file"],
                        r["extra"]])

    sm = StructureMatcher()   # defaults: ltol 0.2, stol 0.3, angle 5, primitive cell, volume scaled
    gen = list(csv.DictReader(open(RES / "csbibr_analysis" / "generated_unique.csv", encoding="utf-8")))
    by_formula = {}
    for r in db:
        by_formula.setdefault(r["formula"], []).append(r)
    out = []
    for g in gen:
        s = Structure.from_file(GEN / g["file"])
        f = s.composition.reduced_formula
        hits = [r for r in by_formula.get(f, []) if sm.fit(s, r["structure"])]
        out.append({**g, "reduced_formula": f,
                    "dft_matches": "; ".join(f"{r['db']}:{r['id']}" for r in hits if r["dft"]),
                    "exp_matches": "; ".join(f"{r['db']}:{r['id']}" for r in hits if not r["dft"]),
                    "n_db_same_formula": len(by_formula.get(f, []))})
    keys = list(out[0].keys())
    with open(OUT / "matches.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(sorted(out, key=lambda r: float(r["e_hull"])))
    n_dft = sum(1 for r in out if r["dft_matches"])
    print(f"generated structures matching a DFT database entry: {n_dft} of {len(out)}")


if __name__ == "__main__":
    main()
