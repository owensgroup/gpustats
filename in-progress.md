# In progress

A snapshot of open work on `nvperf.py` data extraction so we can pick this
up later. Last updated 2026-12-06.

## Open items (need your action or decision)

### 1. Apply remaining Wikipedia renames

See [`WIKIPEDIA-RENAMES.md`](./WIKIPEDIA-RENAMES.md) for the full list with
direct edit URLs. The renames left are the genuinely-semantic ones (column
splits, missing words, unit corrections) — pure case/whitespace fixes have
already been moved into the script. Already applied: R2 (L2 Cache spacing),
R4 (Model name → Model). Everything else listed in the file is still pending.

[`WIKIPEDIA-FIXES.md`](./WIKIPEDIA-FIXES.md) (2026-12-06) adds data errors
(notably the AMD Instinct "Vector" FP16/INT8 columns holding matrix
numbers) and further header cleanups.

After you make a batch of edits, ping me with which labels stuck and I'll
prune the corresponding `merge_map` entries from `nvperf.py` in one commit.

## Open suspicions to investigate

### Multi-row `Shader clock` columns now linger unmerged

After removing the shader-clock entries from the `Core clock (MHz)`
merge_map (correct change), three columns now stay in `df` un-merged:
`Shader clock (MHz)`, `Shaders Base clock (MHz)`, `Clock speed Shader (MHz)`.
They aren't referenced by any plot, so they're harmless. If you ever want
to plot shader clock as its own series, those columns are sitting there
already. Otherwise we could `df.drop` them for tidiness — low priority.

## Recently completed (for context)

- **Trend lines** on every over-time chart: exponential fits since 2008 for
  all GPUs and for the yearly best, toggled from the legend in the HTML.
  Each over-time chart also gets a `… with trend.pdf`. Method is in the README.
- **General FLOPS rule** replaces per-header FLOPS sources; picks the unit
  (TFLOPS/GFLOPS) from the header. This resolved the old `(GFLOPS)` →
  `(TFLOPS)` Tesla item (V100, A100, H100, etc. now plotted).
- **`<br/>` and `<sup id=…>` handling** — recovered 184 rows (Intel Arc
  clocks had been glued into 8-digit values) and let the multi-GPU filter
  see `Core config`; 69 multi-GPU boards (NVS 420/450, GTX 690, K80, …) are
  now excluded.
- **Case-insensitive column matching** in `merge()`; dead `merge_map`
  entries removed.
- **One Vendor legend** — the shape scale shares the color scale's vendor
  domain, so charts using Vendor for both no longer show two legends.
- **L2 cache merge broadened** — 6 Wikipedia variants now feed into
  `L2 Cache (MiB)`. Coverage: 102 → 434 rows.
- **Refactor: `to_number()` helper** — collapses ~6 hand-written
  "extract number, scale, optionally apply inline units" pipelines into
  one place. Used by L2, FLOPS (TFLOPS/MFLOPS/Boost), and clock/memory
  cleanup.
- **Refactor: data-driven FLOPS section** — `flops_tflops_sources` list
  replaces ~60 lines of repetitive precision/source handling.
- **`canonicalize_column()` step** — folds case/whitespace variants of
  known columns into canonical (presentation-quality) forms during
  per-table cleanup. Recovered ~458 hidden rows from previously-dropped
  variants (Memory Bus type, Memory Bus width, Fab, derived bandwidth/pin).
- **Shader clock no longer treated as core clock** — three shader-clock
  source variants removed from `Core clock (MHz)` merge_map.
- **Polyglot sh/Python shebang** — `./nvperf.py` now auto-prefers
  `.venv/bin/python` (where `vl-convert-python` lives) and falls back to
  system `python3`.
- **Wikipedia renames R2 and R4 applied** by you, with the 13-row
  `Model (Architecture)` strand recovered via a one-line `merge_map`
  addition.

## Reference files

- [`WIKIPEDIA-RENAMES.md`](./WIKIPEDIA-RENAMES.md) — pending Wikipedia
  edits with direct links per section/template.
- [`README-VENV.md`](./README-VENV.md) — venv setup convention (slim
  venv layered on system packages via `--system-site-packages`).
- [`WIKIPEDIA-FIXES.md`](./WIKIPEDIA-FIXES.md) — data errors and
  structural cleanups for the Wikipedia tables.
- [`README.md`](./README.md) — top-level project README.
