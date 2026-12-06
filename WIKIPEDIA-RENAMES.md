# Wikipedia Column Renames

Edits to make on Wikipedia so `nvperf.py` can drop special-case merges. Each entry is grouped by the page or template you'd open to make the edit, with a checklist of which renames apply there.

**What's NOT here anymore.** Pure case/whitespace fixes (e.g. `Core Clock` → `Core clock`, `Release price` → `Release Price`) are now handled inside `nvperf.py` by a `canonicalize_column()` step, so you don't need to touch Wikipedia for those. Multi-row table headers (where each cell is conventionally capitalized) are also left alone — the script handles them via `merge_map` entries. The remaining renames below are genuine semantic fixes (column splits, missing words, unit corrections) that the script can't infer.

**Workflow:** For each section below, click the edit URL, find the old column header (use Ctrl-F), replace per the rename. Then re-run `./nvperf.py` to verify the data still loads.

**Important caveat for memory units:** Old binary GPU memory sizes (everything pre-HBM3) should use MiB/GiB; modern HBM3/HBM3e marketing uses decimal GB. Apply R-MEM-* only when the values are binary. Spot-check first.

---

## Renames glossary

### R3: `Cache L2 (X)` → `L2 Cache (X)`

Reorder words to match the canonical 'L2 Cache' form used in newer tables. Apply to whichever unit suffix the column has — `(KB)`, `(MB)`, `(MiB)`. Keep the unit suffix as-is unless also applying R-MEM. Eliminates entries from the L2 normalization block in nvperf.py.

### R5: `Branding and Model` → `Model`

Drop the 'Branding and ' prefix to match the canonical 'Model' header.

### R6: `Model (Codename)` → `split into two columns: Model | Code name`

Currently conflates two distinct fields. Splitting yields proper 'Code name' data instead of cramming both into one cell.

### R6: `Model (Code name)` → `split into two columns: Model | Code name`

Same as R6 above (this is the with-space variant).

### R7: `Model: Mobility Radeon` → `Model`

Drop the colon prefix; the section heading already conveys 'Mobility Radeon'.

### R8: `Code name (console model)` → `split into two columns: Code name | Model`

Same shape as R6 but inverted; split into two columns.

### R9: `Memory Type` → `Memory Bus type`

Use the canonical 'Memory Bus type' header (some tables use this already).

### R10: `Memory RAM type` → `Memory Bus type`

Same as R9 — drop the redundant 'RAM' word.

### R-MEM-MB: `Memory Size (MB)` → `Memory Size (MiB)`

Cell values are powers of 2 (256, 512, 1024…) — these are binary memory sizes, so MiB is the technically correct unit. CAVEAT: do not apply to tables for modern HBM products (H100, H200, MI300X, etc.) where the manufacturer genuinely advertises decimal GB.

### R-MEM-GB: `Memory Size (GB)` → `Memory Size (GiB)`

Same rationale as R-MEM-MB. APPLY ONLY when values are binary — H200 (141 GB), H100 (80 GB), and HBM3e/HBM4 marketing values are genuinely decimal GB and should stay '(GB)'. Spot-check before applying.

### R11: `TDP (W)` → `TDP (Watts)`

Use the long form to match other tables.

### R12: `TDP (Watts) Max.` → `TDP (Watts)`

Drop the ' Max.' qualifier; max is implied for TDP.

### R13: `TBP` → `TDP (Watts)`

TBP (Total Board Power) is technically a different metric from TDP, but in the AMD comparison tables they're used as drop-in synonyms. Renaming lets nvperf.py drop the special TBP/TDP extraction block. (If you'd rather preserve the TBP distinction, skip this — the script will keep handling both.)

---

## Where to apply

### NVIDIA list page

#### Transcluded templates

- [Template: Nvidia Tesla](https://en.wikipedia.org/w/index.php?title=Template:Nvidia_Tesla&action=edit) — apply: R-MEM-GB, R11

#### Direct sections

- [§ GeForce 10 series](https://en.wikipedia.org/w/index.php?title=List_of_Nvidia_graphics_processing_units&action=edit&section=45) — apply: R3
- [§ GeForce 100 series](https://en.wikipedia.org/w/index.php?title=List_of_Nvidia_graphics_processing_units&action=edit&section=13) — apply: R3
- [§ GeForce 16 series](https://en.wikipedia.org/w/index.php?title=List_of_Nvidia_graphics_processing_units&action=edit&section=46) — apply: R-MEM-GB, R3
- [§ GeForce 200 series](https://en.wikipedia.org/w/index.php?title=List_of_Nvidia_graphics_processing_units&action=edit&section=14) — apply: R3
- [§ GeForce 256 series](https://en.wikipedia.org/w/index.php?title=List_of_Nvidia_graphics_processing_units&action=edit&section=4) — apply: R-MEM-MB
- [§ GeForce 300 series](https://en.wikipedia.org/w/index.php?title=List_of_Nvidia_graphics_processing_units&action=edit&section=15) — apply: R3
- [§ GeForce 400 series](https://en.wikipedia.org/w/index.php?title=List_of_Nvidia_graphics_processing_units&action=edit&section=16) — apply: R3
- [§ GeForce 500 series](https://en.wikipedia.org/w/index.php?title=List_of_Nvidia_graphics_processing_units&action=edit&section=17) — apply: R3
- [§ GeForce 6 (6xxx) series](https://en.wikipedia.org/w/index.php?title=List_of_Nvidia_graphics_processing_units&action=edit&section=9) — apply: R-MEM-MB
- [§ GeForce 600 series](https://en.wikipedia.org/w/index.php?title=List_of_Nvidia_graphics_processing_units&action=edit&section=18) — apply: R3
- [§ GeForce 7 (7xxx) series](https://en.wikipedia.org/w/index.php?title=List_of_Nvidia_graphics_processing_units&action=edit&section=10) — apply: R-MEM-MB
- [§ GeForce 700 series](https://en.wikipedia.org/w/index.php?title=List_of_Nvidia_graphics_processing_units&action=edit&section=19) — apply: R3
- [§ GeForce 8 (8xxx) series](https://en.wikipedia.org/w/index.php?title=List_of_Nvidia_graphics_processing_units&action=edit&section=11) — apply: R-MEM-MB
- [§ GeForce 9 (9xxx) series](https://en.wikipedia.org/w/index.php?title=List_of_Nvidia_graphics_processing_units&action=edit&section=12) — apply: R-MEM-MB, R3
- [§ GeForce 900 series](https://en.wikipedia.org/w/index.php?title=List_of_Nvidia_graphics_processing_units&action=edit&section=20) — apply: R3
- [§ GeForce FX (5xxx) series](https://en.wikipedia.org/w/index.php?title=List_of_Nvidia_graphics_processing_units&action=edit&section=8) — apply: R-MEM-MB
- [§ GeForce MX series](https://en.wikipedia.org/w/index.php?title=List_of_Nvidia_graphics_processing_units&action=edit&section=51) — apply: R9
- [§ GeForce RTX 20 series](https://en.wikipedia.org/w/index.php?title=List_of_Nvidia_graphics_processing_units&action=edit&section=47) — apply: R3
- [§ GeForce2 series](https://en.wikipedia.org/w/index.php?title=List_of_Nvidia_graphics_processing_units&action=edit&section=5) — apply: R-MEM-MB
- [§ GeForce3 series](https://en.wikipedia.org/w/index.php?title=List_of_Nvidia_graphics_processing_units&action=edit&section=6) — apply: R-MEM-MB
- [§ GeForce4 series](https://en.wikipedia.org/w/index.php?title=List_of_Nvidia_graphics_processing_units&action=edit&section=7) — apply: R-MEM-MB
- [§ Pre-GeForce](https://en.wikipedia.org/w/index.php?title=List_of_Nvidia_graphics_processing_units&action=edit&section=3) — apply: R-MEM-MB
- [§ Quadro GVxxx series](https://en.wikipedia.org/w/index.php?title=List_of_Nvidia_graphics_processing_units&action=edit&section=69) — apply: R3
- [§ Quadro Kxxx series](https://en.wikipedia.org/w/index.php?title=List_of_Nvidia_graphics_processing_units&action=edit&section=66) — apply: R3
- [§ Quadro Mxxx series](https://en.wikipedia.org/w/index.php?title=List_of_Nvidia_graphics_processing_units&action=edit&section=67) — apply: R3
- [§ Quadro Pxxx series](https://en.wikipedia.org/w/index.php?title=List_of_Nvidia_graphics_processing_units&action=edit&section=68) — apply: R3
- [§ Quadro RTX x000 / Tx00 / Tx000 series](https://en.wikipedia.org/w/index.php?title=List_of_Nvidia_graphics_processing_units&action=edit&section=70) — apply: R3
- [§ RTX Ada Generation](https://en.wikipedia.org/w/index.php?title=List_of_Nvidia_graphics_processing_units&action=edit&section=72) — apply: R3
- [§ RTX Ax000 series](https://en.wikipedia.org/w/index.php?title=List_of_Nvidia_graphics_processing_units&action=edit&section=71) — apply: R3
- [§ RTX PRO Blackwell series](https://en.wikipedia.org/w/index.php?title=List_of_Nvidia_graphics_processing_units&action=edit&section=73) — apply: R3
- [§ Volta series](https://en.wikipedia.org/w/index.php?title=List_of_Nvidia_graphics_processing_units&action=edit&section=22) — apply: R3

### AMD list page

#### Transcluded templates

- [Template: AMD FirePro Mobile](https://en.wikipedia.org/w/index.php?title=Template:AMD_FirePro_Mobile&action=edit) — apply: R-MEM-MB, R6
- [Template: AMD FireStream](https://en.wikipedia.org/w/index.php?title=Template:AMD_FireStream&action=edit) — apply: R-MEM-MB, R6, R9
- [Template: AMD Radeon AI Pro R9000](https://en.wikipedia.org/w/index.php?title=Template:AMD_Radeon_AI_Pro_R9000&action=edit) — apply: R-MEM-GB, R13, R6
- [Template: AMD Radeon HD 5xxx](https://en.wikipedia.org/w/index.php?title=Template:AMD_Radeon_HD_5xxx&action=edit) — apply: R-MEM-MB
- [Template: AMD Radeon HD 7xxx](https://en.wikipedia.org/w/index.php?title=Template:AMD_Radeon_HD_7xxx&action=edit) — apply: R12, R6
- [Template: AMD Radeon HD 7xxxD](https://en.wikipedia.org/w/index.php?title=Template:AMD_Radeon_HD_7xxxD&action=edit) — apply: R11
- [Template: AMD Radeon HD 7xxxG](https://en.wikipedia.org/w/index.php?title=Template:AMD_Radeon_HD_7xxxG&action=edit) — apply: R6
- [Template: AMD Radeon HD 7xxxM](https://en.wikipedia.org/w/index.php?title=Template:AMD_Radeon_HD_7xxxM&action=edit) — apply: R11, R6
- [Template: AMD Radeon HD 8xxx](https://en.wikipedia.org/w/index.php?title=Template:AMD_Radeon_HD_8xxx&action=edit) — apply: R11, R6
- [Template: AMD Radeon HD 8xxxM](https://en.wikipedia.org/w/index.php?title=Template:AMD_Radeon_HD_8xxxM&action=edit) — apply: R11, R6
- [Template: AMD Radeon Instinct](https://en.wikipedia.org/w/index.php?title=Template:AMD_Radeon_Instinct&action=edit) — apply: R-MEM-GB, R13, R6
- [Template: AMD Radeon PRO series](https://en.wikipedia.org/w/index.php?title=Template:AMD_Radeon_PRO_series&action=edit) — apply: R13, R6
- [Template: AMD Radeon Pro Vega](https://en.wikipedia.org/w/index.php?title=Template:AMD_Radeon_Pro_Vega&action=edit) — apply: R-MEM-GB, R13, R6
- [Template: AMD Radeon Pro W5000](https://en.wikipedia.org/w/index.php?title=Template:AMD_Radeon_Pro_W5000&action=edit) — apply: R-MEM-GB, R6
- [Template: AMD Radeon Pro W6000](https://en.wikipedia.org/w/index.php?title=Template:AMD_Radeon_Pro_W6000&action=edit) — apply: R-MEM-GB, R6
- [Template: AMD Radeon Pro W7000](https://en.wikipedia.org/w/index.php?title=Template:AMD_Radeon_Pro_W7000&action=edit) — apply: R-MEM-GB, R6
- [Template: AMD Radeon Pro WX x100](https://en.wikipedia.org/w/index.php?title=Template:AMD_Radeon_Pro_WX_x100&action=edit) — apply: R-MEM-GB, R13, R6
- [Template: AMD Radeon Pro WX x200](https://en.wikipedia.org/w/index.php?title=Template:AMD_Radeon_Pro_WX_x200&action=edit) — apply: R-MEM-GB, R13, R6
- [Template: AMD Radeon RX 600](https://en.wikipedia.org/w/index.php?title=Template:AMD_Radeon_RX_600&action=edit) — apply: R-MEM-GB, R13, R6
- [Template: AMD Radeon RX 9000](https://en.wikipedia.org/w/index.php?title=Template:AMD_Radeon_RX_9000&action=edit) — apply: R13, R6
- [Template: AMD Radeon Rx 500 mobile](https://en.wikipedia.org/w/index.php?title=Template:AMD_Radeon_Rx_500_mobile&action=edit) — apply: R6
- [Template: AMD Radeon Rx 5xxxM](https://en.wikipedia.org/w/index.php?title=Template:AMD_Radeon_Rx_5xxxM&action=edit) — apply: R-MEM-GB, R6
- [Template: AMD Radeon Rx M2xx](https://en.wikipedia.org/w/index.php?title=Template:AMD_Radeon_Rx_M2xx&action=edit) — apply: R6
- [Template: AMD Radeon Rx M3xx](https://en.wikipedia.org/w/index.php?title=Template:AMD_Radeon_Rx_M3xx&action=edit) — apply: R6
- [Template: AMD Radeon Rx M4xx](https://en.wikipedia.org/w/index.php?title=Template:AMD_Radeon_Rx_M4xx&action=edit) — apply: R6
- [Template: ATi Mobility FireGL](https://en.wikipedia.org/w/index.php?title=Template:ATi_Mobility_FireGL&action=edit) — apply: R-MEM-MB, R6

#### Direct sections

- [§ AGP (X7xx, X8xx)](https://en.wikipedia.org/w/index.php?title=List_of_AMD_graphics_processing_units&action=edit&section=18) — apply: R-MEM-MB
- [§ All-in-Wonder series](https://en.wikipedia.org/w/index.php?title=List_of_AMD_graphics_processing_units&action=edit&section=25) — apply: R-MEM-MB
- [§ Console GPUs](https://en.wikipedia.org/w/index.php?title=List_of_AMD_graphics_processing_units&action=edit&section=105) — apply: R10, R8
- [§ Embedded GPUs](https://en.wikipedia.org/w/index.php?title=List_of_AMD_graphics_processing_units&action=edit&section=104) — apply: R6, R9
- [§ FireGL series](https://en.wikipedia.org/w/index.php?title=List_of_AMD_graphics_processing_units&action=edit&section=68) — apply: R-MEM-MB
- [§ FireMV (Multi-View) series](https://en.wikipedia.org/w/index.php?title=List_of_AMD_graphics_processing_units&action=edit&section=69) — apply: R-MEM-MB
- [§ FirePro (Multi-View) series](https://en.wikipedia.org/w/index.php?title=List_of_AMD_graphics_processing_units&action=edit&section=70) — apply: R-MEM-MB
- [§ FirePro 3D series (V000)](https://en.wikipedia.org/w/index.php?title=List_of_AMD_graphics_processing_units&action=edit&section=71) — apply: R-MEM-MB
- [§ FirePro Remote series](https://en.wikipedia.org/w/index.php?title=List_of_AMD_graphics_processing_units&action=edit&section=99) — apply: R-MEM-MB
- [§ IGP (X12xx, 21xx)](https://en.wikipedia.org/w/index.php?title=List_of_AMD_graphics_processing_units&action=edit&section=20) — apply: R-MEM-MB
- [§ Mobility Radeon HD 2000 series](https://en.wikipedia.org/w/index.php?title=List_of_AMD_graphics_processing_units&action=edit&section=49) — apply: R-MEM-MB
- [§ Mobility Radeon HD 3000 series](https://en.wikipedia.org/w/index.php?title=List_of_AMD_graphics_processing_units&action=edit&section=50) — apply: R-MEM-MB
- [§ Mobility Radeon HD 4000 series](https://en.wikipedia.org/w/index.php?title=List_of_AMD_graphics_processing_units&action=edit&section=51) — apply: R-MEM-MB
- [§ Mobility Radeon HD 5000 series](https://en.wikipedia.org/w/index.php?title=List_of_AMD_graphics_processing_units&action=edit&section=52) — apply: R-MEM-MB, R7
- [§ Mobility Radeon X1000 series](https://en.wikipedia.org/w/index.php?title=List_of_AMD_graphics_processing_units&action=edit&section=48) — apply: R-MEM-MB
- [§ Mobility Radeon X300, X600, X700, X800 series](https://en.wikipedia.org/w/index.php?title=List_of_AMD_graphics_processing_units&action=edit&section=47) — apply: R-MEM-MB
- [§ Mobility Radeon series](https://en.wikipedia.org/w/index.php?title=List_of_AMD_graphics_processing_units&action=edit&section=46) — apply: R-MEM-MB
- [§ PCIe (X5xx, X7xx, X8xx, X1000 series)](https://en.wikipedia.org/w/index.php?title=List_of_AMD_graphics_processing_units&action=edit&section=19) — apply: R-MEM-MB
- [§ Radeon HD 2000 series](https://en.wikipedia.org/w/index.php?title=List_of_AMD_graphics_processing_units&action=edit&section=22) — apply: R-MEM-MB, R12
- [§ Radeon HD 3000 series](https://en.wikipedia.org/w/index.php?title=List_of_AMD_graphics_processing_units&action=edit&section=23) — apply: R-MEM-MB, R12
- [§ Radeon Pro WX x200 Mobile series](https://en.wikipedia.org/w/index.php?title=List_of_AMD_graphics_processing_units&action=edit&section=92) — apply: R-MEM-GB, R6
- [§ Radeon X1000 series](https://en.wikipedia.org/w/index.php?title=List_of_AMD_graphics_processing_units&action=edit&section=21) — apply: R-MEM-MB, R12
- [§ Rage Mobility series](https://en.wikipedia.org/w/index.php?title=List_of_AMD_graphics_processing_units&action=edit&section=45) — apply: R-MEM-MB

### Intel Xe

#### Transcluded templates

- [Template: Intel Arc Alchemist Desktop](https://en.wikipedia.org/w/index.php?title=Template:Intel_Arc_Alchemist_Desktop&action=edit) — apply: R-MEM-GB, R5, R9
- [Template: Intel Arc Alchemist Mobile](https://en.wikipedia.org/w/index.php?title=Template:Intel_Arc_Alchemist_Mobile&action=edit) — apply: R5, R9
- [Template: Intel Arc Alchemist Workstation](https://en.wikipedia.org/w/index.php?title=Template:Intel_Arc_Alchemist_Workstation&action=edit) — apply: R5, R9
- [Template: Intel Data Center GPU Max series](https://en.wikipedia.org/w/index.php?title=Template:Intel_Data_Center_GPU_Max_series&action=edit) — apply: R3, R9

#### Direct sections

- [§ Desktop](https://en.wikipedia.org/w/index.php?title=Intel_Xe&action=edit&section=21) — apply: R3, R5, R9
- [§ Intel Iris Xe Max (DG1)](https://en.wikipedia.org/w/index.php?title=Intel_Xe&action=edit&section=15) — apply: R-MEM-GB
- [§ Workstation](https://en.wikipedia.org/w/index.php?title=Intel_Xe&action=edit&section=22) — apply: R5, R9

### Intel Arc

#### Transcluded templates

- [Template: Intel Arc Alchemist](https://en.wikipedia.org/w/index.php?title=Template:Intel_Arc_Alchemist&action=edit) — apply: R-MEM-GB, R5, R9
- [Template: Intel Arc Alchemist Mobile](https://en.wikipedia.org/w/index.php?title=Template:Intel_Arc_Alchemist_Mobile&action=edit) — apply: R5, R9
- [Template: Intel Arc Alchemist Workstation](https://en.wikipedia.org/w/index.php?title=Template:Intel_Arc_Alchemist_Workstation&action=edit) — apply: R5, R9
- [Template: Intel Arc Battlemage](https://en.wikipedia.org/w/index.php?title=Template:Intel_Arc_Battlemage&action=edit) — apply: R3, R5, R9
- [Template: Intel Arc Battlemage Workstation](https://en.wikipedia.org/w/index.php?title=Template:Intel_Arc_Battlemage_Workstation&action=edit) — apply: R5, R9

---

## After-the-fact cleanup in `nvperf.py`

Once you've made a batch of edits and re-run `./nvperf.py`, tell me which renames stuck and I'll prune the corresponding entries from the `merge_map` and any related special-case blocks.

