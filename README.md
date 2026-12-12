# Text-to-crystal screening with a diffusion model

A pipeline that uses a pretrained text-conditioned diffusion model to generate candidate crystal structures, relaxes them with a machine-learning force field, and ranks them by stability. It was applied to the lead-free Cs-Bi-Br halides, with a focus on Cs<sub>3</sub>Bi<sub>2</sub>Br<sub>9</sub>, a candidate absorber for solar cells.

The generative model is [Chemeleon](https://github.com/hspark1212/chemeleon) (Park, Onwuli & Walsh, *Nat. Commun.* 16, 4379, 2025), used as released, without retraining. This repository adds:

- **patches** that let multi-hour GPU sampling runs survive interruptions and run relaxation **~5x faster** in parallel ([patches/CHANGES.md](patches/CHANGES.md))
- **a screening pipeline**: convex-hull stability, de-duplication, matching to known structures, a structural classifier, and a novelty check against public databases
- **all results**: 484 generated and relaxed structures, the ranked candidate list, and figures

## Pipeline

```
text prompt ("Cs3Bi2Br9")
   │
   ▼
chemical filter (SMACT)         68 charge-balanced formulas → 10 bromides sampled
   │
   ▼
Chemeleon diffusion sampling    50 samples per batch, cells up to 28 atoms, classifier-free guidance
   │                            1,900 generated → 484 unique          (2 h 47 min, RTX 5050)
   ▼
MACE-MP relaxation              4 parallel GPU processes, 484/484 converged in 27 min
   │
   ▼
hull.py                         energy above the convex hull vs 32 known phases,
   │                            de-duplication (346 distinct), matching to known phases
   ▼
perovskite_check.py             octahedra + corner-sharing classifier
check_known_dft.py              novelty check: 203 structures from 4 databases via the OPTIMADE API
   │
   ▼
results/candidates/             35 new structures within 0.025 eV/atom of the hull, ranked
```

## Results

**How often the model returns the requested formula drops with cell size.** The median exact-match rate is 0.90 for cells under 10 atoms, 0.71 under 20, and 0.49 under 30.

![composition match vs cell size](results/figures/fig3a_composition_match.png)

**Checks against known structures**

- It recovered 4 known phases from its training distribution: Cs<sub>3</sub>Bi<sub>2</sub>Br<sub>9</sub> (P-3m1), BiBr<sub>3</sub> (C2/m), and CsBr in both rock-salt and CsCl forms.
- It generated a tetragonal Cs<sub>3</sub>BiBr<sub>6</sub> (P4<sub>2</sub>/m) with the same structure type and space group as an experimentally reported phase, although Cs<sub>3</sub>BiBr<sub>6</sub> is not in the model's training set (MP-40). The relaxed cell is within 3.4 % of the measured one.
- Of 25 distinct Cs<sub>3</sub>Bi<sub>2</sub>Br<sub>9</sub> structures, only the known P-3m1 phase matches an entry in Materials Project, Alexandria, GNoME or JARVIS-DFT. The other 24 are not in those databases.

![phase diagram](results/figures/fig4b_phase_diagram.png)

**Map of the generated structures.** t-SNE of CrystalNN fingerprints for the generated and known Cs<sub>3</sub>Bi<sub>2</sub>Br<sub>9</sub> structures:

![t-SNE](results/figures/fig4d_tsne.png)

Headline numbers are in [results/csbibr_analysis/summary.txt](results/csbibr_analysis/summary.txt) and [results/figures/stats.json](results/figures/stats.json).

## Limitations

- Energies come from an ML force field (MACE-MP), not DFT. MACE tends to compress energy differences, so the ranking is a screen, not a stability prediction. DFT on the shortlisted structures is pending.
- The model was used as released. Nothing was trained or fine-tuned.
- One run of 50 samples per batch per cell size. A larger search would find more polymorphs.

## Reproduce

Re-running the analysis needs no GPU, because the generated and relaxed structures are included.

```bash
git clone https://github.com/hellunleash/text-to-crystal-screening && cd text-to-crystal-screening
pip install -r requirements.txt

# Chemeleon, patched
git clone https://github.com/hspark1212/chemeleon && cd chemeleon
git checkout df4c674 && git apply ../patches/chemeleon.diff && pip install -e . && cd ..

# analysis only (uses results/ as shipped)
python pipeline/hull.py
python pipeline/perovskite_check.py
python pipeline/check_known_dft.py      # queries the public OPTIMADE APIs
python pipeline/figures.py
```

Full run from scratch (GPU). Run the Chemeleon commands from inside `chemeleon/`:

```bash
cd chemeleon
# 1. generate (resumable: re-run the same command after an interruption)
python -m chemeleon.scripts.navigate_chemical_system --elements "['Cs','Bi','Br']" \
  --max_stoich 9 --n_samples 50 --max_natoms 28 --max_factor 13 \
  --only_compositions "CsBr,BiBr3,CsBiBr4,Cs2BiBr5,CsBi2Br7,Cs3BiBr6,Cs4BiBr7,Cs5BiBr8,Cs3Bi2Br9,Cs6BiBr9" \
  --save_dir ../results/csbibr_nav

# 2. relax in 4 parallel processes on one GPU
for i in 0 1 2 3; do
  python -m chemeleon.scripts.optimize --path_dir ../results/csbibr_nav \
    --save_dir ../results/csbibr_nav/relaxed --shard $i --num_shards 4 &
done; wait

# 3. known reference phases, relaxed with the same settings
cd .. && python pipeline/export_known.py && cd chemeleon
python -m chemeleon.scripts.optimize --path_dir ../results/known_mp/cifs --save_dir ../results/known_mp/relaxed
cd .. # then run the analysis steps above
```

## Earlier work: paper replication

[replication/](replication/) has the reproduction of the Chemeleon paper's results that came first, in August 2026: TiO<sub>2</sub> polymorph recovery (4 of 7 known polymorphs), the composition-match benchmark on test-set prompts, MACE metastability, Zn-Ti-O exploration, and a yield/cost model fitted to all runs.

## Layout

```
patches/      chemeleon.diff, CHANGES.md (what changed, why, timings), Chemeleon's licence
pipeline/     export_known.py, hull.py, perovskite_check.py, check_known_dft.py, figures.py
results/
  csbibr_nav/        484 generated CIFs, relaxed/ CIFs, _done/ per-batch counts
  known_mp/          32 reference phases (inputs and relaxed)
  csbibr_analysis/   energies, E_hull, matches, perovskite classification
  candidates/        ranked shortlist (CSV + CIFs)
  known_dft/         database entries and matches from the novelty check
  figures/
replication/  reproduction of the paper's results (TiO2, Zn-Ti-O, benchmarks)
```

## Credits

- Chemeleon: H. Park, A. Onwuli, A. Walsh, *Exploration of crystal chemical space using text-guided generative artificial intelligence*, Nat. Commun. 16, 4379 (2025). MIT licence.
- MACE-MP foundation model, pymatgen, ASE, SMACT, matminer.
- Done as an undergraduate research project at Delhi Technological University.
