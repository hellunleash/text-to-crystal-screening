# Replication of the Chemeleon paper (August 2026)

Before the Cs-Bi-Br study, the main results of Park, Onwuli & Walsh (*Nat. Commun.* 16, 4379, 2025) were reproduced on a single laptop GPU (RTX 5050) to check that the model and the workflow behave as published.

| Paper result | Script | What was found |
|---|---|---|
| Fig. 2b: element embeddings of the text encoder | `fig2b_element_tsne.py`, `fig2b_quantify.py` | t-SNE of Crystal CLIP vs. baseline BERT element embeddings |
| Fig. 3a: composition match vs cell size | `gen_testset.py`, `fig3.py` | 40 test-set prompts x 20 samples, 5-40 atoms, match rate per size bin |
| Fig. 3c/d: generated vs train/test distribution | `fig3.py` | t-SNE of Magpie composition and CrystalNN structure fingerprints |
| TiO<sub>2</sub> polymorph recovery | `gen_tio2.py`, `analyse_tio2.py`, `recovery_tolerance.py` | 390 sampled, 196 unique valid structures, **4 of 7** known MP-40 polymorphs recovered (anatase, rutile, columbite-type, P2<sub>1</sub>/c), stable across matcher tolerances |
| MACE relaxation and metastability | `mace_relax_tio2.py`, `fig_mace.py` | share within 0.1 eV/atom of the ground state: 7 % as generated, 24 % after relaxation |
| Fig. 4: Zn-Ti-O chemical-system exploration | `gen_zntio.py`, `retry_tizno.py`, `fig4.py`, `fig4c_ternary.py`, `ternary_structure_check.py` | 10 target compositions; the generated ZnTiO<sub>3</sub> matches known structures (mp-14142, mp-1078470) |
| Planning model | `scaling_model.py` | logistic fit of composition-match yield vs. atoms and elements, and time per batch, fitted to every run above |

`smoke_test.py` is the first check that sampling runs on the GPU (results in `results/smoke_test/`).

The Baseline BERT arm of Fig. 3c/d isn't reproduced because that checkpoint was not released.

Run the scripts from this folder with Chemeleon cloned next to it (`../chemeleon`). The figures and CSVs they produce are in `results/`.
