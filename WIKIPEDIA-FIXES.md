# Wikipedia fixes for the GPU tables

Things worth changing in the Wikipedia source, found while parsing it on 2026-12-06. Part 1 is wrong or missing data, which shows up in the plots. Part 2 is structural cleanup: it barely changes what a reader sees, but each item removes special cases from `nvperf.py`.

The older [`WIKIPEDIA-RENAMES.md`](./WIKIPEDIA-RENAMES.md) list of header renames (R3, R5–R13, R-MEM-*) still applies and is not repeated here. One thing has changed since it was written: `nvperf.py` now matches column names regardless of case and whitespace, so capitalization-only differences ("Memory configuration" vs. "Memory Configuration") no longer need fixing on Wikipedia.

Edit links: `§N` is a section of the page, opened with `…&action=edit&section=N`. Template names link to the template's edit page.

## Part 1: data errors and gaps

### 1.1 AMD Instinct: matrix numbers in the "Vector" FP16 and INT8 columns

[Template:AMD Radeon Instinct](https://en.wikipedia.org/w/index.php?title=Template:AMD_Radeon_Instinct&action=edit). The `Vector TFLOPS` FP16 and INT8 columns hold matrix-core (MFMA) throughput for most CDNA parts. For example, the MI300X shows 1307.4 FP16 and 2614.9 INT8, which are AMD's *matrix* figures, eight times its 163.4 FP32. The MI100, MI210, MI250, MI250X, MI300A, and MI325X look the same. These points float about a decade above everything else on Processing Power over Time. Please check them against AMD's spec sheets and move the matrix figures into a matrix column.

The MI250X and MI250 cells also hold two unlabeled values each (`28.16 47.87`), and it isn't clear what the pair means.

### 1.2 Dates that are only a year or a quarter

These parse to the first day of the year or quarter, which puts the 2026 parts on the gridline at the edge of the plot. A real launch date fixes that.

- Intel Arc Pro B65 and Arc Pro B70 (2026), and AMD Radeon AI Pro R9600 (2026).
- Probably also quarter-only, worth a look: Arc 5 A530M and A570M (Q3 2023), Arc Pro B60 (Q3 2025), Radeon 740M and 780M (ROG Ally entries, 2023), and the GeForce RTX 5050 and RTX 4060/4060 Ti rows dated on the 1st of a quarter month.

### 1.3 Missing values on recent parts

- **Radeon RX 9050** (Template:AMD Radeon RX 9000): no FLOPS or bandwidth.
- **NVIDIA B300** (Template:Nvidia Tesla): bandwidth but no FP32.
- **GeForce RTX 40 Laptop** rows: there is no memory bandwidth column. Clocks are given as ranges ("930-1620"), and the script takes the low end.
- **Arc 5 A530M and A570M**, **Radeon 740M and 780M**, and **PlayStation 5 Pro**: no FP32.

### 1.4 Typo

§24 GeForce RTX 20 series: the header reads `Half Precsion`.

### 1.5 NVS 420 and NVS 450 (no fix needed)

Wikipedia gives `2× 31.2` GFLOPS: two GPUs at 31.2 each. TechPowerUp gives 22.4 and 19.2. The 31.2 is 8 shaders × 1300 MHz × 3 FLOPs/clock (the MAD+MUL dual-issue convention Wikipedia uses throughout the Tesla-architecture rows); TechPowerUp counts differently. Both are dual-GPU boards and are now excluded from every plot, along with every other board Wikipedia marks with `2×`/`x2`. So nothing needs to change unless you want to switch conventions across the whole era.

## Part 2: structural cleanup (simplifies parsing, little visible change)

### 2.1 One header layout for FLOPS

The most common form is a two-row header: `Processing power (TFLOPS)` (or `(GFLOPS)`) over `Single precision | Double precision | Half precision`. Single-precision FLOPS alone currently arrive under 16 different header spellings. The ones that differ:

- §23 GeForce GTX 16 series: unit at the end (`Processing Power Single Precision (TFLOPS)`). Double precision is in GFLOPS while the others are in TFLOPS.
- §25 GeForce RTX 30 series and §26 GeForce RTX 40 series: `Single Precision (FP32)`, `Half Precision (FP16 1:1)`, `Double Precision (FP64 1:64)`.
- §27 GeForce RTX 50 series: `Single Precision FP32`, `Half Precision FP16 (1:1)`, `Double Precision FP64 (1:64)`.
- §14 GeForce 200, §16 GeForce 400, §17 GeForce 500, and §18 GeForce 600 series: the FP64 ratio is in the header (`Double Precision FP64 (1:8)`, `(1:12)`, `(1:24)`). That splits one quantity into three columns across tables. Put the ratio in a footnote or in the cells instead.
- §45 (GeForce 10 notebook section): `Single precision (Boost)`.
- Template:Nvidia Tesla: `Single precision (MAD or FMA)` and `Double precision (FMA)`.
- [Template:AMD Radeon RX 9000](https://en.wikipedia.org/w/index.php?title=Template:AMD_Radeon_RX_9000&action=edit): `Processing power TFLOPS` without parentheses.
- Most AMD templates say `Single`/`Double`/`Half` without "precision". That's consistent within AMD and harmless.

### 2.2 One header for core clock

Nine spellings feed "Core clock (MHz)". Suggested canonical form: `Clock rate` over `Core (MHz)`.

- NVIDIA mobile sections §34–§43: `Clock speed` / `Core (MHz)`.
- §44 GeForce 900M: `Clock speed` / `Average (MHz)`.
- §45–§47 and §51: `Clock speeds` / `Base core clock (MHz)`. The RTX 40 Laptop table has `Base core (MHz)`.
- Template:AMD Radeon HD 6xxxD and Template:AMD Radeon HD 6xxx (Ultra-mobile): `Core Clock rate (MHz)`.
- Template:AMD Radeon HD 7xxxG: `Clock rate (MHz)` / `Core (MHz)`.
- Template:AMD Radeon HD 7xxxD: `Core Clock (MHz)` / `Base`.
- Intel Arc Alchemist templates: `Clock rate (MHz)`.

### 2.3 Base and boost values in one cell

Intel Arc tables put base and boost in one cell on two lines (`1150` / *`2200`*), for clocks and for FLOPS. The script takes the first value. Separate Base and Boost columns, which most NVIDIA tables already have, would make the boost data usable. This is more invasive than the other items, so it's optional.

### 2.4 Combined columns (optional, more invasive)

AMD templates combine fields that are separate columns elsewhere: `Transistors & Die Size`, `Memory Bus type & width`, `Release Date & Price`, and `Architecture & Fab`. The script splits each with a regex. If you split them on Wikipedia, those regexes can go.

### 2.5 TDP header variants

In addition to R11–R13 in the renames file: `Combined TDP Max. (W)` (Template:AMD Radeon HD 6xxxD and Template:AMD Radeon HD 6xxx (Ultra-mobile)) and `TDP /idle (Watts)`.

## Fixed on our side (no Wikipedia change needed)

For the record, the parser now copes with these, so they don't need edits:

- `<br/>` line breaks (cells used to glue, e.g. `1150<br/>2200` → 11502200 MHz).
- Footnote markers with attributes (`Core config<sup id=…>1</sup>`).
- Case and whitespace differences in headers.
- Multi-GPU boards, detected from a leading `2×`/`2x` or a trailing `X2`.
