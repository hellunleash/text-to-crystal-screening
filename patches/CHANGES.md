# Changes to Chemeleon

Base: [hspark1212/chemeleon](https://github.com/hspark1212/chemeleon) at commit `df4c674` (MIT, see `LICENSE.chemeleon`).
Three files change; every change is marked `# [MOD]` in the code. Apply with:

```bash
git clone https://github.com/hspark1212/chemeleon && cd chemeleon
git checkout df4c674
git apply ../patches/chemeleon.diff
```

None of the changes alter how structures are sampled, filtered, de-duplicated or relaxed.
They change what survives a crash and how the work is scheduled.

## 1. `scripts/navigate_chemical_system.py`: long runs that survive interruption

| Change | What it does | Why |
|---|---|---|
| `--only_compositions` | Samples only the listed formulas. The validity check still uses the full set of 68 allowed formulas. | The original always samples every allowed composition (~79 h for Cs-Bi-Br). |
| Per-composition checkpoint | Each finished composition's unique structures are written to `<save_dir>/_partial/`. | The original writes nothing until the whole run ends, so an interruption lost everything. |
| Resume | A marker in `<save_dir>/_done/` is written per finished composition. On restart, finished compositions are skipped and their structures reloaded, so the final de-duplication still covers the whole run. | Otherwise a restart samples everything again. |
| Markers for empty results | A composition that produced nothing is still marked done. | Otherwise it is re-sampled on every restart. |
| Unique checkpoint names | Files are prefixed with the requested composition. | Two compositions could otherwise write the same file name and overwrite each other. |
| Failed batch skipped | A batch that raises (e.g. a one-off CUDA error) is skipped, GPU memory is freed, and the composition is left unmarked so a restart redoes it. | A transient CUDA error once ended a multi-hour run. Not tested directly (needs a real GPU error). |
| Per-batch counts | `_done/*.json` records generated / valid / exact-formula counts per cell size. | Needed for the composition-match vs cell-size analysis. Recording only. |

Tested: a run on two formulas, then a second run in the same folder with a third formula. The second run skipped the finished two, sampled only the new one, and de-duplicated across both runs.

## 2. `scripts/optimize.py`: parallel relaxation

`--shard i --num_shards N` makes copy *i* relax every N-th file of a sorted list, so N copies running together cover every file exactly once. The defaults (0, 1) behave like the original.

Each MACE step on a 14-28 atom cell is too small to keep the GPU busy (~70 ms per step, mostly overhead), so several processes can share one GPU.
Measured on an RTX 5050 laptop GPU: **4 copies relaxed all 484 structures in 27 min, 484/484 converged, ~5x faster than one copy** (GPU ~84 %, 2.8 GB).

Settings are unchanged: MACE-MP medium, float32, `fmax 0.01`, same step limits and failure rule.
Rejected because they would change the results: looser `fmax`, fewer steps, removing the optimiser restarts, float64.

## 3. `utils/download.py`: checkpoint download fix

The figshare URLs in `constants.py` return HTTP 202 with an empty body, and the original saves a 0-byte checkpoint that later fails with an `EOFError`. The fix uses the `ndownloader.figshare.com` host and checks the file size before keeping the file.
