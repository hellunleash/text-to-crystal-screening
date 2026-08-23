"""Measure real per-composition cost and yield for Li-P-S-Cl before committing to a sweep."""
import time, warnings, torch
from pymatgen.core import Composition
from pymatgen.io.ase import AseAtomsAdaptor
from chemeleon import Chemeleon
warnings.filterwarnings("ignore")

TESTS = [("Li6PS5Cl", 13), ("Li3PS4", 16)]
N = 20

model = Chemeleon.load_composition_model()
model = model.to("cuda" if torch.cuda.is_available() else "cpu").eval()

for target, n_atoms in TESTS:
    comp = Composition(target).reduced_composition
    text = comp.alphabetical_formula
    want = text.replace(" ", "")
    t0 = time.time()
    with torch.no_grad():
        gen = model.sample(text_input=text, n_atoms=n_atoms, n_samples=N) or []
    ok = 0
    for a in gen:
        st = AseAtomsAdaptor.get_structure(a)
        if st.composition.reduced_composition.alphabetical_formula.replace(" ", "") == want:
            ok += 1
    dt = time.time() - t0
    print(f"{target:<10} n_atoms={n_atoms:<3} {ok}/{len(gen)} valid  {dt:.0f}s", flush=True)
