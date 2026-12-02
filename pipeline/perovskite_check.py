"""Which relaxed Cs3Bi2Br9 structures are perovskite-like?

Layered (vacancy-ordered) perovskite: every Bi has 6 Br neighbours in an octahedron, and
octahedra share only corners (1 common Br), never edges (2) or faces (3).
In the known P-3m1 phase each octahedron is corner-linked to 3 others.
"""
import sys, warnings
from collections import defaultdict
from pathlib import Path
import numpy as np
import pandas as pd
from pymatgen.core import Structure
warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]


def analyse(st, cutoff):
    bi = [i for i, s in enumerate(st) if s.specie.symbol == "Bi"]
    cn, octa, owners = [], [], defaultdict(list)
    for i in bi:
        nb = [n for n in st.get_neighbors(st[i], cutoff) if n.specie.symbol == "Br"]
        cn.append(len(nb))
        v = np.array([n.coords - st[i].coords for n in nb])
        ok = False
        if len(nb) == 6:
            u = v / np.linalg.norm(v, axis=1)[:, None]
            ang = np.degrees(np.arccos(np.clip(u @ u.T, -1, 1)))[np.triu_indices(6, 1)]
            ang.sort()
            ok = ang[:12].min() > 65 and ang[:12].max() < 115 and ang[12:].min() > 150
        octa.append(ok)
        for n in nb:
            owners[n.index].append((i, tuple(int(round(x)) for x in n.image)))
    # Br shared between octahedron i (home cell) and octahedron j in relative cell T
    shared = defaultdict(int)
    for lst in owners.values():
        for a, (i, ia) in enumerate(lst):
            for b, (j, ib) in enumerate(lst):
                if a != b:
                    shared[(i, j, tuple(np.subtract(ia, ib)))] += 1
    links = {i: sorted(n for (a, _, _), n in shared.items() if a == i) for i in bi}
    return cn, octa, links


def label(cn, octa, links):
    kinds = {n for l in links.values() for n in l}
    if set(cn) != {6} or not all(octa):
        return "not all octahedra"
    if kinds - {1}:
        return "edge/face-sharing"
    if not kinds:
        return "isolated octahedra"
    return "corner-only, 3 links each" if all(len(l) == 3 for l in links.values()) else "corner-only, other linking"


u = pd.read_csv(ROOT / "results/csbibr_analysis/generated_unique.csv")
u = u[u.formula == "Cs3Bi2Br9"].sort_values("e_hull")
items = [("KNOWN mp-27544", "-", 0.0, ROOT / "results/known_mp/relaxed/opt_mp-27544.cif")]
items += [(r.file, r.space_group, r.e_hull, ROOT / "results/csbibr_nav/relaxed" / r.file) for r in u.itertuples()]
rows = []
for name, sg, eh, path in items:
    st = Structure.from_file(path)
    r = {"file": name, "sg": sg, "e_hull": round(eh, 4)}
    for c in (3.3, 3.5, 3.7):
        cn, octa, links = analyse(st, c)
        r[f"class_{c}"] = label(cn, octa, links)
        if c == 3.5:
            r["CN"] = cn; r["shared_Br"] = list(links.values())
    rows.append(r)
d = pd.DataFrame(rows)
d.to_csv(ROOT / "results/csbibr_analysis/cs3bi2br9_perovskite_check.csv", index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 60)
print(d.to_string(index=False))
for c in (3.3, 3.5, 3.7):
    print(c, d.iloc[1:][f"class_{c}"].value_counts().to_dict())
