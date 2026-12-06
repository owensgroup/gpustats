#!/bin/sh
''''test -x "$(dirname "$0")/.venv/bin/python" && exec "$(dirname "$0")/.venv/bin/python" "$0" "$@"; exec python3 "$0" "$@" #'''
# ^ sh/Python polyglot shebang: sh execs ./.venv/bin/python if present, else python3.
# Python sees the second line as a triple-quoted string literal (a no-op statement).
# Test for the interpreter rather than exec'ing it with 2>/dev/null: that
# redirection outlives the exec and silently discards every traceback.

import pandas as pd
import numpy as np
import itertools
import requests
import re
import os
import json
from io import StringIO
from urllib.parse import quote
import altair as alt
from collections import Counter

pd.set_option("display.max_columns", None)

data = {
    "NVIDIA": {
        "urls": [
            "https://en.wikipedia.org/wiki/List_of_Nvidia_graphics_processing_units"
        ]
    },
    "AMD": {
        "urls": [
            "https://en.wikipedia.org/wiki/List_of_AMD_graphics_processing_units",
        ]
    },
    "Intel": {
        "urls": [
            "https://en.wikipedia.org/wiki/Intel_Xe",
            "https://en.wikipedia.org/wiki/Intel_Arc",
        ]
    },
}

# this matches a number at the end
referencesAtEnd = r"(?:\s*\[[a-z\d]+\])+(?:\d+,)?(?:\d+)?$"
# this does not
referencesOnlyAtEnd = r"(?:\s*\[[a-z\d]+\])+$"


def normalize_name(name):
    """Case- and whitespace-insensitive key for comparing column names."""
    return re.sub(r"\s+", " ", name).strip().lower()


def find_column(df, name):
    """Return the column of `df` named `name`, ignoring case and whitespace
    (an exact match wins), or None. Wikipedia editors recapitalize headers
    ("Memory configuration" -> "Memory Configuration"); exact matching made
    every such edit silently drop the column's data."""
    matches = find_columns(df, name)
    return matches[0] if matches else None


def matching_columns(df, pattern):
    """Columns of `df` whose whole name matches regex `pattern`, ignoring
    case and runs of whitespace."""
    return [
        c for c in df.columns
        if re.fullmatch(pattern, re.sub(r"\s+", " ", c).strip(), re.IGNORECASE)
    ]


# Source names that merge() was asked for and never found. Reported at the
# end of the run so a Wikipedia header change doesn't silently lose data.
merge_sources_requested = set()
merge_sources_found = set()


def find_columns(df, name):
    """Every column of `df` named `name` up to case and whitespace, exact
    match first. A concatenation of many tables can hold several spellings
    at once ("Model (Codename)" and "Model (codename)")."""
    key = normalize_name(name)
    matches = [c for c in df.columns if normalize_name(c) == key]
    return sorted(matches, key=lambda c: c != name)


def merge(df, dst, src, replaceNoWithNaN=False, delete=True, silentlySkip=True,
          transform=None):
    """Fill nulls in `dst` from `src`, then drop `src`. Every case/whitespace
    variant of `src` is merged; a variant that is `dst` itself is skipped.
    `transform` (e.g. a unit conversion) is applied to each variant before
    merging, so that no variant slips into `dst` unconverted."""
    merge_sources_requested.add(src)
    variants = find_columns(df, src)
    if not variants and not silentlySkip:
        raise KeyError(src)
    if variants:
        merge_sources_found.add(src)
    for col in variants:
        if col == dst:
            continue
        df[col] = df[col].replace("\u2014", np.nan)  # em-dash
        if transform is not None:
            df[col] = transform(df[col])
        if replaceNoWithNaN:
            df[col] = df[col].replace("No", np.nan)
        if dst not in df.columns:
            df[dst] = df[col]
        else:
            # No copy= argument: Copy-on-Write has been active since pandas
            # 3.0, so its lazy-copy behavior is the default.
            df[dst] = df[dst].fillna(df[col]).infer_objects()
        if delete:
            df = df.drop(columns=col)
    return df


# Map of unit suffix -> multiplier to reach the "base" unit. The base unit is
# context-dependent (MiB for cache, GFLOPS for compute) \u2014 callers pick a unit
# table compatible with their column.
UNIT_MIB = {  # base = MiB (binary)
    "KB": 1.0 / 1024.0, "KiB": 1.0 / 1024.0,
    "MB": 1.0,          "MiB": 1.0,
    "GB": 1024.0,       "GiB": 1024.0,
}


# Canonical forms for column names that vary across Wikipedia tables only by
# case or whitespace. Any incoming column whose case-and-whitespace-normalized
# form matches one of these gets renamed to the canonical (presentation-quality)
# form. The canonical form is what appears as a plot axis label, so keep it
# readable. Word-order variants (e.g. "Cache L2" vs "L2 Cache") aren't case
# differences and are NOT handled here — they're handled by explicit merges
# elsewhere.
CANONICAL_COLUMN_NAMES = {
    "Core clock (MHz)",
    "Core config",
    "Die size (mm2)",
    "Fab (nm)",
    "L2 Cache (MiB)",
    "Memory Bandwidth (GB/s)",
    "Memory Bus type",
    "Memory Bus width (bit)",
    "Memory Size (GB)",
    "Memory Size (GiB)",
    "Memory Size (KiB)",
    "Memory Size (MB)",
    "Memory Size (MiB)",
    "Model",
    "Release Price (USD)",
    "SM count",
    "TDP (Watts)",
    "Transistors (billion)",
    "Transistors (million)",
}
_canonical_lookup = {normalize_name(n): n for n in CANONICAL_COLUMN_NAMES}


def canonicalize_column(name):
    """Return the canonical form if `name` is a case/whitespace variant of a
    known canonical column; otherwise return `name` unchanged."""
    return _canonical_lookup.get(normalize_name(name), name)


def to_number(series, scale=1.0, unit_pattern=None, unit_table=None,
              anchored=True):
    """Extract a numeric value from each cell of `series` and return a float Series.

    Strips commas, then either:
      - extracts the leading number and applies `scale` (default), or
      - extracts (number, unit) and multiplies by unit_table[unit] when
        `unit_pattern` is given (e.g. "KB|MB|MiB|GB|GiB").

    `anchored` controls whether the number must be at the start of the cell
    (True) or can appear anywhere (False \u2014 first match wins)."""
    s = series.astype(str).str.replace(",", "")
    num_re = r"(\d*\.\d+|\d+)"
    if anchored:
        num_re = "^" + num_re
    if unit_pattern:
        m = s.str.extract(rf"{num_re}\s*({unit_pattern})", expand=True)
        return pd.to_numeric(m[0], errors="coerce") * m[1].map(unit_table)
    return (
        pd.to_numeric(s.str.extract(num_re, expand=False), errors="coerce")
        * scale
    )


for vendor in ["NVIDIA", "AMD", "Intel"]:
    # requests.get handles https
    html = ""
    for url in data[vendor]["urls"]:
        print(url)
        html = (
            html
            + requests.get(
                url,
                headers={
                    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/111.0.0.0 Safari/537.36"
                },
            ).text
        )
    # oddly, some dates look like:
    # <td><span class="sortkey" style="display:none;speak:none">000000002010-02-25-0000</span><span style="white-space:nowrap">Feb 25, 2010</span></td>
    html = re.sub(r'<span [^>]*style="display:none[^>]*>([^<]+)</span>', "", html)
    html = re.sub(r"<span[^>]*>([^<]+)</span>", r"\1", html)
    # pretty sure I don't need this next one (filter out <a href></a>)
    # html = re.sub(r"<a href=[^>]*>([^<]+)</a>", r"\1", html)
    # someone writes "1234" as "1&nbsp;234", sigh
    html = re.sub(r"(\d)&#160;(\d)", r"\1\2", html)
    html = re.sub(r"&thinsp;", "", html)  # delete thin space (thousands sep)
    html = re.sub(r"&#8201;", "", html)  # delete thin space (thousands sep)
    html = re.sub("\xa0", " ", html)  # non-breaking space -> ' '
    html = re.sub(r"&#160;", " ", html)  # non-breaking space -> ' '
    html = re.sub(r"&nbsp;", " ", html)  # non-breaking space -> ' '
    # line break -> ' '. Match every spelling: Wikipedia's HTML moved from
    # "<br />" to "<br/>", and an unmatched break glues a cell's lines together
    # ("1150<br/>2200" base/boost clocks became 11502200 MHz).
    html = re.sub(r"<br\s*/?>", " ", html, flags=re.IGNORECASE)
    html = re.sub("\u2012", "-", html)  # figure dash -> '-'
    html = re.sub("\u2013", "-", html)  # en-dash -> '-'
    html = re.sub("\u2014", "", html)  # delete em-dash (indicates empty cell)
    # <sup> may carry attributes (Wikipedia's current HTML gives footnote
    # markers an id), so every <sup> pattern below allows them. Matching only
    # a bare <sup> left all of the NVIDIA page's footnotes in place, turning
    # "Core config<sup>1</sup>" into the unrecognizable "Core config1".
    SUP = r"<sup(?:\s[^>]*)?>"
    html = re.sub(rf"mm{SUP}2</sup>", "mm2", html)  # mm^2 -> mm2
    html = re.sub("<span[^>]*>\u00d7</span>", "\u00d7", html)  # unwrap × from span styling
    # 10^n -> 10n, for any exponent and with optional space after the times
    # sign. This must precede the footnote strip below: that regex cannot tell
    # a real exponent from a reference marker, and would eat the n, silently
    # turning '58 x10<sup>9</sup>' into the unparseable '58 x 10'.
    html = re.sub(rf"\u00d7\s*10{SUP}(\d+)</sup>", "\u00d710\\1", html)
    html = re.sub(rf"{SUP}[\d\*]+</sup>", "", html)  # delete footnotes (num or *)
    # Editors occasionally typo a span attribute: colspan="2' instead of
    # colspan="2". pandas calls int() on the raw value, so one typo anywhere on
    # the page raises and we get no tables at all. Keep the leading integer (1
    # if there is none), and name the offenders -- they want fixing upstream.
    bad_spans = re.findall(r'\b(?:col|row)span\s*=\s*"(?!\d+")[^"]*"', html)
    if bad_spans:
        print(
            "  malformed span attributes (please fix on Wikipedia): "
            + ", ".join(sorted(set(bad_spans)))
        )
    html = re.sub(
        r'\b(col|row)span\s*=\s*"\s*(\d+)?[^"]*"',
        lambda m: f'{m.group(1)}span="{m.group(2) or 1}"',
        html,
    )
    # with open("/tmp/%s.html" % vendor, "wb") as f:
    #     f.write(html.encode("utf8"))

    try:
        dfs = pd.read_html(
            StringIO(html),
            match=re.compile("Launch|Release Date & Price|Release date"),
            parse_dates=True,
        )
    except ValueError as e:
        # Say which vendor and page broke; a bare pandas traceback doesn't.
        raise ValueError(
            f"{vendor}: no tables parsed from {', '.join(data[vendor]['urls'])}: {e}"
        ) from e
    # purge tables with <= 2 columns, because they're not real/helpful
    dfs = [df for df in dfs if len(df.columns.values) > 2]
    dfs = [
        df for df in dfs if df.columns[0] != "GeForce RTX"
    ]  ### XXX fix this is a weird transposed table
    #### dfs = [df.transpose(copy=True) if not df.empty and df.columns[0] == 'GeForce RTX' else df for df in dfs]

    for idx, df in enumerate(dfs):
        # Multi-index to index

        # column names that are duplicated should be unduplicated
        # 'Launch Launch' -> 'Launch'
        # TODO do this
        # ' '.join(a for a, b in itertools.zip_longest(my_list, my_list[1:]) if a != b)`
        # print(df.columns.values)
        df.columns = [
            " ".join(
                a
                for a, b in itertools.zip_longest(col, col[1:])
                if (a != b and not a.startswith("Unnamed: "))
            ).strip()
            for col in df.columns.values
        ]
        # df.columns = [' '.join(col).strip() for col in df.columns.values]

        # Combine neighboring columns that are named X and X.1
        deleteCombine = set()
        for left, right in zip(df.columns, df.columns[1:]):
            if (f"{left}.1" == right) or (f"{left} {left}.1" == right):
                df[left] = df[left] + " " + df[right]
                deleteCombine.add(right)
        df = df.drop(columns=list(deleteCombine))

        # Intel Xe has "Arc X" rows that get translated into column names, delete
        df.columns = [re.sub(r" Arc [\w]*$", "", col) for col in df.columns.values]
        # TODO this next one disappears
        # Get rid of 'Unnamed' column names
        # df.columns = [re.sub(' Unnamed: [0-9]+_level_[0-9]+', '', col)
        # for col in df.columns.values]
        # If a column-name word ends in a number or number,comma,number, delete
        # it (it's a footnote number). Words that are themselves identifiers
        # ending in digits are kept: cache levels ("L2") and number formats
        # ("FP32", "FP64", "INT8", "BF16", "TF32"). Stripping the latter turned
        # "FP32" and "FP64" into the same "FP", so the Instinct tables' FP32
        # column was unrecognizable and collided with the FP64 one.
        keep_word = re.compile(r"^(?:L\d|FP\d+|INT\d+|BF16|TF32)$")
        df.columns = [
            " ".join(
                word if keep_word.match(word) else re.sub(r"[\d,]+$", "", word)
                for word in col.split()
            )
            for col in df.columns.values
        ]
        # If a column-name word ends with one or more '[x]',
        # where 'x' is an upper- or lower-case letter or number, delete it
        df.columns = [
            " ".join(
                [re.sub(r"(?:\[[a-zA-Z0-9]+\])+$", "", word) for word in col.split()]
            )
            for col in df.columns.values
        ]
        # Get rid of hyphenation in column names
        df.columns = [col.replace("- ", "") for col in df.columns.values]
        # Get rid of space after slash in column names
        df.columns = [col.replace("/ ", "/") for col in df.columns.values]
        # Get rid of trailing space in column names
        df.columns = df.columns.str.strip()

        # Fold case/whitespace variants into a single canonical form so
        # downstream merges and plot axis labels stay consistent.
        df.columns = [canonicalize_column(c) for c in df.columns]

        # These columns are causing JSON problems, just delete them rather than fix it
        # undefined:17
        # "API compliance (version) OpenCL": NaN,
        #                                    ^
        # SyntaxError: Unexpected token N in JSON at position 442
        #   at JSON.parse (<anonymous>)
        #   at /Users/jowens/Documents/working/vega-lite/bin/vl2vg:14:42

        df = df.drop(
            columns=[
                "Supported API version OpenGL",
                "Fillrate Pixel (GP/s)",
                "Fillrate Texture (GT/s)",
                "API support (version) OpenGL",
                "API compliance (version) OpenGL",
            ],
            errors="ignore",
        )

        df["Vendor"] = vendor

        # ignore errors
        # syntax: from: to
        df = df.rename(
            columns={
                "Release date & price": "Release Date & Price",
                "Release date": "Launch",
                "Launch Date": "Launch",
                "Architecture & fab": "Architecture & Fab",
                "Architecture Fab": "Architecture & Fab",
                "Architecture (Fab)": "Architecture & Fab",
                "Processing power (TFLOPS) Bfloat16": "Processing power (TFLOPS) Half precision",
                "Die Size (mm2)": "Die size (mm2)",
            }
        )

        if ("Launch" not in df.columns.values) and (
            "Release Date & Price" in df.columns.values
        ):
            # take everything up to ####
            df["Launch"] = df["Release Date & Price"].str.extract(
                r"^(.*\d\d\d\d)", expand=False
            )
            # leaving this in as a string for now, will parse later
            df["Release Price (USD)"] = df["Release Date & Price"].str.extract(
                r"(\$[\d,]+)", expand=False
            )

        if "Launch" not in df.columns.values:
            print("Launch not in following df:\n", df)
        # make sure Launch is a string (dtype=object) before parsing it
        df["Launch"] = df["Launch"].apply(lambda x: str(x))
        df["Launch"] = df["Launch"].str.replace(referencesAtEnd, "", regex=True)
        # kill everything beyond the year
        df["Launch"] = df["Launch"].str.extract(r"^(.*?[\d]{4})", expand=False)
        # handle Q3 2023
        df["Launch"] = df["Launch"].str.replace(r"(Q\d) (\d+)", r"\2-\1", regex=True)
        df["Launch"] = df["Launch"].apply(lambda x: pd.to_datetime(x, errors="coerce"))
        # knock out any invalid launch dates
        df = df[df["Launch"].notna()]

        # if we have duplicate column names, we will see them here
        # pd.concat will fail if so
        if [c for c in Counter(df.columns).items() if c[1] > 1]:
            # so remove them
            # https://stackoverflow.com/questions/14984119/python-pandas-remove-duplicate-columns
            df = df.loc[:, ~df.columns.duplicated()]
        # this assignment is because I don't have a way to do the above line
        # in-place
        dfs[idx] = df

        # df.to_csv(f"/tmp/{vendor}-{idx}.csv", encoding="utf-8")

    data[vendor]["dfs"] = dfs

df = pd.concat(
    data["NVIDIA"]["dfs"] + data["AMD"]["dfs"] + data["Intel"]["dfs"],
    sort=False,
    ignore_index=True,
)

# print all columns
# print(list(df))

# merge related columns
merge_map = {
    "Processing power (GFLOPS) Single precision": [
        "Processing power (GFLOPS)",
    ],
    "Memory Bandwidth (GB/s)": [
        "Memory configuration Bandwidth (GB/s)",
    ],
    "TDP (Watts)": [
        "TDP (Watts) Max.",
        "TDP (W)",
        "Combined TDP Max. (W)",
        "TDP /idle (Watts)",
    ],
    "Model": [
        "Model (Codename)",
        "Model (Code name)",
        "Model name",
        "Model (Architecture)",
        "Code name (console model)",
        "Branding and Model",
        # "Chip (Device)",
        "Model: Mobility Radeon",  # replace when AMD page updated
    ],
    # Shader clock is a distinct, separately-clocked unit on older NVIDIA
    # GPUs and must NOT be merged in here.
    "Core clock (MHz)": [
        "Clock rate (MHz)",
        "Clock speeds Base core clock (MHz)",
        "Clock speeds Base core (MHz)",  # RTX 40 Laptop; cells are ranges
        "Clock rate Core (MHz)",
        "Clock speed Core (MHz)",
        "Clock speed Average (MHz)",
        "Core Clock rate (MHz)",
        "Clock rate (MHz) Core (MHz)",
        "Core Clock (MHz) Base",
    ],
    "Core config": [
        "Shaders Core config",
    ],
    "Transistors Die Size": [
        "Transistors & die size",
    ],
    "Memory Size (MB)": [
        "Memory Size (MiB)",
        "Memory configuration Size (MB)",
    ],
    "Memory Size (GB)": [
        "Memory Size (GiB)",
        "Memory configuration Size (GB)",
    ],
    "Memory Bus type": [
        "Memory RAM type",
        "Memory Type",
        "Memory configuration DRAM type",
        "Memory configuration Bus type",
    ],
    "Memory Bus width (bit)": [
        "Memory configuration Bus width (bit)",
    ],
    "Release Price (USD)": [
        "Release price (USD) MSRP",
    ],
}
for dst, srcs in merge_map.items():
    for src in srcs:
        df = merge(df, dst, src)

df = df.copy()  # this unfragments the df, better performance
# get only the number out of {TBP,TDP}
for col in ["TBP", "TDP"]:
    df[f"{col} (extracted)"] = pd.to_numeric(
        df[col].str.extract(r"(\d+)", expand=False)
    )
    df = merge(df, "TDP (Watts)", f"{col} (extracted)")

# Normalize L2 cache columns into "L2 Cache (MiB)". Wikipedia uses many
# spellings; NVIDIA puts units in the column header, Intel puts them in cells.
# MB is treated as MiB (within ~5%, matches existing convention).
for src, scale in [
    ("Cache L2 (MiB)", 1.0),
    ("Cache L2 (MB)", 1.0),
    ("Cache L2 (KB)", 1.0 / 1024.0),
]:
    df = merge(df, "L2 Cache (MiB)", src,
               transform=lambda s, scale=scale: to_number(s, scale=scale))
for src in ["L2 cache", "Cache L2"]:
    df = merge(
        df, "L2 Cache (MiB)", src,
        transform=lambda s: to_number(
            s, unit_pattern="KB|KiB|MB|MiB|GB|GiB",
            unit_table=UNIT_MIB, anchored=False,
        ),
    )

df["Release Price (USD)"] = df["Release Price (USD)"].str.extract(
    r"^\$?([\d,]+)", expand=False
)

# Drop multi-GPU boards (two or more GPUs on one card): they aren't one GPU,
# and their cells hold per-GPU values ("2\u00d7 31.2") that parse as "2".
# Wikipedia marks them with a leading "2\u00d7"/"2x" ("2\u00d7 8:8:4", "2xG98")
# or a trailing "X2"/"\u00d72" ("Radeon HD 4870 X2", "295X2") in any of these
# columns. Case matters: the leading x is lowercase with no space so that
# "6 Xe cores" is not "6\u00d7", and a hyphen before a trailing X ("GN21-X4",
# an NVIDIA code name) means it is part of a name.
multi_gpu = r"^[2-9](?:\s*\u00d7|x)|(?<!-)[xX\u00d7]\s*[2-9]$"
is_multi = pd.Series(False, index=df.index)
for col in ["Model", "Code name", "Core config", "Transistors (million)",
            "Die size (mm2)"]:
    is_multi |= df[col].astype("string").str.contains(
        multi_gpu, na=False
    )
print(f"dropping {is_multi.sum()} multi-GPU boards")
dropped_multi_gpu = df.loc[is_multi, ["Vendor", "Model"]]
df = df[~is_multi]

# Normalize per-precision FLOPS columns into "Processing power (GFLOPS) {prec}
# precision". Wikipedia spells these headers many ways ("Single precision
# (base)", "Singleprecision", "Single Precision FP32 (1:1)", "Single Precision
# (FP32)", "Processing Power Single Precision (TFLOPS)", "(TFLOPS) Single
# precision (MAD or FMA)", ...), so rather than list them all, take every
# "Processing power" column that names the precision and scale it by the unit
# in its name. Tensor-core/XMX throughput is a different quantity and is
# excluded. Boost-clock columns go last so the base-clock figure wins when a
# table has both (merge() keeps the first non-null value).
FLOPS_SCALE = {"tflops": 1000.0, "gflops": 1.0}
FP_NAME = {"Single": "FP32", "Double": "FP64", "Half": "FP16"}


def flops_sources(df, prec, dst):
    """(column, scale-to-GFLOPS) pairs holding `prec`-precision FLOPS."""
    name_re = re.compile(rf"^processing power\b.*\b{prec}\s*(?:precision)?\b", re.I)
    sources = []
    for col in df.columns:
        if col == dst or not name_re.search(col) or re.search(r"tensor|xmx", col, re.I):
            continue
        units = [u for u in FLOPS_SCALE if u in col.lower()]
        if len(units) != 1:
            print(f"  FLOPS column with no clear unit, skipped: {col!r}")
            continue
        sources.append((col, FLOPS_SCALE[units[0]]))
    # AMD Instinct: "Vector TFLOPS FP32" (vector ALUs, not matrix cores)
    sources += [(c, 1000.0) for c in matching_columns(df, rf"Vector TFLOPS {FP_NAME[prec]}")]
    return sorted(sources, key=lambda cs: "boost" in cs[0].lower())


for prec in ["Single", "Double", "Half"]:
    dst = f"Processing power (GFLOPS) {prec} precision"
    for src, scale in flops_sources(df, prec, dst):
        if src not in df.columns:
            continue  # already merged as a case variant of an earlier source
        # GFLOPS cells are merged as-is: they may hold cross-precision refs
        # ("1/16 SP") resolved below, and the final cleanup extracts numbers.
        df = merge(
            df, dst, src,
            transform=None if scale == 1.0
            else lambda s, scale=scale: to_number(s, scale=scale),
        )

# Cross-precision refs ("1/16 SP", "2x SP"), final cleanup, and rename.
# Single precision is processed first so spcol is set before Half/Double
# consult it.
for prec in ["Single", "Double", "Half"]:
    dst = f"Processing power (GFLOPS) {prec} precision"
    spcol = "Single-precision GFLOPS"
    if prec != "Single":
        df.loc[df[dst] == "1/16 SP", dst] = pd.to_numeric(df[spcol]) / 16
        df.loc[df[dst] == "2x SP", dst] = pd.to_numeric(df[spcol]) * 2

    # final cleanup: any remaining string values in dst (e.g. from the
    # earlier merge_map pass) get normalized
    df[dst] = to_number(df[dst], scale=1.0)
    df = df.rename(columns={dst: f"{prec}-precision GFLOPS"})

# remove references from end of model/transistor names. This has to happen
# before the die-size split below fills numbers into Transistors (million):
# .str.replace() on an object column yields NaN for every non-string element,
# so stripping references afterwards would erase whatever we just filled in.
for col in ["Model", "Transistors (million)"]:
    df[col] = df[col].str.replace(referencesAtEnd, "", regex=True)
    # then take 'em out of the middle too
    df[col] = df[col].str.replace(r"\[\d+\]", "", regex=True)

# split out 'transistors die size', a count and a die size in one cell
# examples: '292\u00d7106 59 mm2', '53.9 billion 357 mm2', '57.7\u00d7109 ~531 mm2',
#           '12.5\u00d7109 495mm2', '53.9 billion 356.5 mm2'
# Editors spell the multiplier several ways and are inconsistent about the '~',
# the decimal point, and the space before 'mm2', so take them all in one pass
# rather than one regex per spelling.
TRANSISTOR_SCALE = {
    "\u00d7106": 1e6,
    "\u00d7109": 1e9,
    "M": 1e6,
    "B": 1e9,
    "million": 1e6,
    "billion": 1e9,
}
dftds = df["Transistors Die Size"].str.extract(
    # longest alternative first, so 'billion' wins over 'B'
    r"^([\d\.]+)\s*(%s)\s+~?([\d\.]+)\s*mm2"
    % "|".join(sorted(TRANSISTOR_SCALE, key=len, reverse=True)),
    expand=True,
)
transistors = pd.to_numeric(dftds[0], errors="coerce") * dftds[1].map(
    TRANSISTOR_SCALE
)
df["Transistors (million)"] = df["Transistors (million)"].fillna(
    transistors / 1e6
)
df["Transistors (billion)"] = df["Transistors (billion)"].fillna(
    transistors / 1e9
)
df["Die size (mm2)"] = df["Die size (mm2)"].fillna(
    pd.to_numeric(dftds[2], errors="coerce")
)

# Simple treatment of multiple columns: just grab the first number
for col in [
    "Core clock (MHz)",
    "Memory Bus width (bit)",
    "Memory Size (KiB)",
    "Memory Size (MB)",
    "Memory Size (GB)",
]:
    df[col] = to_number(df[col], anchored=False)

# strip out bit width from combined column
df = merge(df, "Memory Bus type & width (bit)", "Memory Bus type & width")
df["bus"] = df["Memory Bus type & width (bit)"].str.extract(r"(\d+)-bit", expand=False)
df["bus"] = df["bus"].fillna(pd.to_numeric(df["bus"], errors="coerce"))
df = merge(df, "Memory Bus width (bit)", "bus", delete=False)
# collate memory bus type and take first word only, removing chud as
# appropriate
df = merge(df, "Memory Bus type", "Memory Bus type & width (bit)", delete=False)
df["Memory Bus type"] = df["Memory Bus type"].str.split(" ").str[0]
df["Memory Bus type"] = df["Memory Bus type"].str.split(",").str[0]
df["Memory Bus type"] = df["Memory Bus type"].str.split("/").str[0]
df["Memory Bus type"] = df["Memory Bus type"].str.split("[").str[0]
df.loc[df["Memory Bus type"] == "EDO", "Memory Bus type"] = "EDO VRAM"


# merge and numerify {transistor counts, memory size}
for to, frm in [
    ("Transistors (billion)", "Transistors (million)"),
    ("Memory Size (MB)", "Memory Size (KiB)"),
    ("Memory Size (GB)", "Memory Size (MB)"),
]:
    df[to] = df[to].fillna(pd.to_numeric(df[frm], errors="coerce") / 1000.0)
    df[to] = pd.to_numeric(df[to], errors="coerce")

# extract shader (processor) counts
# df = merge(df, 'Core config',
#            'Core config (SM/SMP/Streaming Multiprocessor)',
#            delete=False)
# Intel-specific: extract then get rid of "N Xe cores"
df["Xe cores"] = df["Core config"].str.extract(r"^(\d)+ Xe cores", expand=False)
df["Core config"] = df["Core config"].str.replace(r"^\d+ Xe cores ", "", regex=True)
df["Pixel/unified shader count"] = df["Core config"].str.split(":").str[0]
# this converts core configs like "120(24x5)" to "120"
df["Pixel/unified shader count"] = (
    df["Pixel/unified shader count"].str.split("(").str[0]
)
# now convert text to numbers
df["Pixel/unified shader count"] = pd.to_numeric(
    df["Pixel/unified shader count"], downcast="integer", errors="coerce"
)
df = merge(df, "Pixel/unified shader count", "Stream processors")
df = merge(df, "Pixel/unified shader count", "Shading units")  # Intel
# note there might be zeroes

# Extract Xe core counts from Intel Xe tables
for col, pattern in [
    ("Core config", r"(\d+) Xe cores"),  # Alchemist (Xe)
    ("Core Core Config", r"(\d+) Xe2-cores"),  # Battlemage (Xe2)
]:
    if col := find_column(df, col):
        df["SM count (extracted)"] = df[col].str.extract(pattern, expand=False)
        df = merge(df, "SM count", "SM count (extracted)")
df["SM count (extracted)"] = df["Core config"].str.extract(
    r"\((\d+ SM[MX])\)", expand=False
)
df = merge(df, "SM count", "SM count (extracted)")
# AMD has CUs
df["SM count (extracted)"] = df["Core config"].str.extract(r"(\d+) CU", expand=False)
df = merge(df, "SM count", "SM count (extracted)")
df["SM count (extracted)"] = df["Core config"].str.extract(r"\((\d+)\)", expand=False)
df = merge(df, "SM count", "SM count (extracted)")
df = merge(df, "SM count", "Execution units")  # Intel

# Simple treatment of fab: just grab the first number
df = merge(df, "Fab (nm)", "Process")
df["Fab (nm)"] = df["Fab (nm)"].apply(lambda x: str(x))
df["Fab (nm)"] = df["Fab (nm)"].str.replace(referencesOnlyAtEnd, "", regex=True)
df["Fab (nm)"] = df["Fab (nm)"].str.extract(r"(\d+)")
# merge in AMD fab stats
for pat in [r"(\d+) nm", r"(?:TSMC N|GloFo |GF |TSMC CLN|Samsung )(\d+)"]:
    df["Fab (extracted)"] = df["Architecture & Fab"].str.extract(pat, expand=False)
    df = merge(df, "Fab (nm)", "Fab (extracted)")

# take first number from "release price" after deleting $ and ,
df["Release Price (USD)"] = (
    df["Release Price (USD)"]
    .str.replace(r"[,\$]", "", regex=True)
    .str.split(" ")
    .str[0]
)

# patch up weird Radeon Pro V series data
# works around Pandas bug https://github.com/pandas-dev/pandas/issues/58461
df.loc[df["Model"] == "Radeon Pro V520 (Navi 12)", "TDP (Watts)"] = 225
df.loc[df["Model"] == "Radeon Pro V620 (Navi 21)", "TDP (Watts)"] = 300

# this cleans up columns to make sure they're not mixed float/text
# also was useful to make sure columns can be converted to Arrow without errors
for col in [
    "Memory Bandwidth (GB/s)",
    "Memory Size (GB)",
    "L2 Cache (MiB)",
    "TDP (Watts)",
    "Fab (nm)",
    "Release Price (USD)",
    "Core clock (MHz)",
]:
    df[col] = pd.to_numeric(df[col], errors="coerce")
    df[col] = df[col].astype(float)

unfound = sorted(merge_sources_requested - merge_sources_found)
if unfound:
    print(
        "merge sources not found in any table (renamed on Wikipedia? "
        "or obsolete and removable):\n  " + "\n  ".join(unfound)
    )

# compute new columns
df["Arithmetic intensity (FLOP/B)"] = pd.to_numeric(
    df["Single-precision GFLOPS"], errors="coerce"
) / pd.to_numeric(df["Memory Bandwidth (GB/s)"], errors="coerce")
df["Single precision GFLOPS/Watt"] = pd.to_numeric(
    df["Single-precision GFLOPS"], errors="coerce"
) / pd.to_numeric(df["TDP (Watts)"], errors="coerce")
df["Single precision GFLOPS/USD"] = (
    pd.to_numeric(df["Single-precision GFLOPS"], errors="coerce")
    / df["Release Price (USD)"]
)
df["Watts/mm2"] = pd.to_numeric(df["TDP (Watts)"], errors="coerce") / pd.to_numeric(
    df["Die size (mm2)"], errors="coerce"
)
df["Transistor Density (B/mm2)"] = pd.to_numeric(
    df["Transistors (billion)"], errors="coerce"
) / pd.to_numeric(df["Die size (mm2)"], errors="coerce")
df["Single-precision GFLOPS/mm2"] = pd.to_numeric(
    df["Single-precision GFLOPS"], errors="coerce"
) / pd.to_numeric(df["Die size (mm2)"], errors="coerce")
df["Memory Bandwidth per Pin (GB/s)"] = pd.to_numeric(
    df["Memory Bandwidth (GB/s)"], errors="coerce"
) / pd.to_numeric(df["Memory Bus width (bit)"], errors="coerce")
df["L2 to DRAM Ratio"] = (
    0.001
    * pd.to_numeric(df["L2 Cache (MiB)"], errors="coerce")
    / pd.to_numeric(df["Memory Size (GB)"], errors="coerce")
)

# mark mobile processors
df["GPU Type"] = np.where(
    df["Model"].str.contains(r" [\d]+M[X]?|\(Notebook\)"), "Mobile", "Desktop"
)
# we end up with a lot of "nan" that cause problems during JSON serialization
# df = df.fillna(value="")
# df = df.replace("nan", "")

# print(df.columns.values)

# alt.values=c("amd"="#ff0000",
#   "nvidia"="#76b900",
#   "intel"="#0860a8",

VENDORS = ["AMD", "NVIDIA", "Intel"]
colormap = alt.Scale(domain=VENDORS, range=["#ff0000", "#76b900", "#0071c5"])
# The shape scale gets the same domain as the color scale, so a chart that
# encodes Vendor in both channels shows one merged Vendor legend, not two.
vendor_shape = alt.Shape("Vendor:N", scale=alt.Scale(domain=VENDORS))

dfpr = pd.DataFrame(
    pd.melt(
        df,
        id_vars=["Launch", "Model", "GPU Type", "Vendor"],
        value_vars=[
            "Single-precision GFLOPS",
            "Double-precision GFLOPS",
            "Half-precision GFLOPS",
        ],
        var_name="Datatype",
        value_name="Processing power (GFLOPS)",
    ),
)

config_default = {
    "df": df,
    "x": "Launch:T",
    "xscale": "linear",
    "yscale": "log",
    "shape": vendor_shape,
    "selection_color_fields": [],
    "selection_shape_fields": [],
    "tooltip": ["Launch:T", "Vendor:N", "Model:N"],
}

vendor_colormap = alt.Color(
    "Vendor:N",
    scale=colormap,
)

# if we need to knock out a set of null rows:
# "df": df[df["Fab (nm)"].notnull()],

config = {
    "bw": {
        "df": df[df["Memory Bandwidth (GB/s)"].notnull()],
        "title": "Memory Bandwidth over Time",
        "y": "Memory Bandwidth (GB/s):Q",
        "color": "Memory Bus type:N",
        "selection_color_fields": ["Memory Bus type"],
        "selection_shape_fields": ["Vendor"],
        "tooltip": [
            "Memory Bus type",
            "Memory Bandwidth (GB/s)",
            "Memory Bus width (bit)",
        ],
    },
    "bus": {
        "title": "Memory Bus Width over Time",
        "y": "Memory Bus width (bit):Q",
        "color": "Memory Bus type:N",
        "tooltip": ["Memory Bus type", "Memory Bus width (bit)"],
    },
    "memsz": {
        "title": "Memory Capacity over Time",
        "y": "Memory Size (GB):Q",
        "color": "Memory Bus type:N",
        "tooltip": ["Memory Size (GB)", "Memory Bus type"],
    },
    "l2": {
        "df": df[df["L2 Cache (MiB)"].notnull()],
        "title": "L2 Cache Size over Time",
        "y": "L2 Cache (MiB):Q",
        "color": "Memory Bus type:N",
        "tooltip": ["L2 Cache (MiB)"],
    },
    "l2dram": {
        "df": df[df["L2 to DRAM Ratio"].notnull()],
        "title": "L2 to DRAM Ratio",
        "y": "L2 to DRAM Ratio:Q",
        "color": "Memory Bus type:N",
        "tooltip": ["L2 Cache (MiB)", "Memory Size (GB)", "L2 to DRAM Ratio"],
    },
    "bwpin": {
        "df": df[df["Memory Bandwidth per Pin (GB/s)"].notnull()],
        "title": "Memory Bandwidth per Pin over Time",
        "y": "Memory Bandwidth per Pin (GB/s):Q",
        "color": "Memory Bus type:N",
        "tooltip": [
            "Memory Bus type",
            "Memory Bandwidth (GB/s)",
            "Memory Bus width (bit)",
        ],
    },
    "pr": {
        "title": "Processing Power over Time",
        "df": dfpr[dfpr["Processing power (GFLOPS)"].notnull()],
        "y": "Processing power (GFLOPS):Q",
        "color": "Datatype:N",
        "tooltip": ["Datatype", "Processing power (GFLOPS)"],
        "trend_groupby": "Datatype",  # one fit per precision
        "frontier_label": "Fastest GPUs (yearly max)",
    },
    "sm": {
        "df": df[df["SM count"].notnull()],
        "title": "SM count over Time",
        "y": "SM count:Q",
        "shape": "GPU Type",
        "color": vendor_colormap,
        "tooltip": ["SM count"],
    },
    "sh": {
        "title": "Shader count over Time",
        "df": df[
            df["Pixel/unified shader count"].notnull()
            & (df["Pixel/unified shader count"] != 0)
        ],
        "y": "Pixel/unified shader count:Q",
        "shape": "GPU Type",
        "color": vendor_colormap,
        "tooltip": ["Pixel/unified shader count"],
    },
    "die": {
        "df": df[df["Die size (mm2)"].notnull()],
        "title": "Die Size over Time",
        "y": "Die size (mm2):Q",
        "shape": "GPU Type",
        "color": vendor_colormap,
        "tooltip": ["Die size (mm2)"],
    },
    "xt": {
        "df": df[df["Transistors (billion)"].notnull()],
        "title": "Transistor Count over Time",
        "y": "Transistors (billion):Q",
        "shape": "GPU Type",
        "color": vendor_colormap,
        "tooltip": ["Transistors (billion)"],
    },
    "fab": {
        "title": "Feature size over Time",
        "y": "Fab (nm):Q",
        "color": vendor_colormap,
        "tooltip": ["Fab (nm)"],
        "frontier": "min",  # smaller is better
        "frontier_label": "Finest process (yearly min)",
    },
    "clk": {
        "title": "Clock rate over Time",
        "df": df[df["Core clock (MHz)"].notnull()],
        "y": "Core clock (MHz):Q",
        "yscale": "linear",
        "shape": "GPU Type",
        "color": vendor_colormap,
        "tooltip": ["Core clock (MHz)", "GPU Type"],
    },
    "cost": {
        "df": df[df["Release Price (USD)"].notnull()],
        "title": "Release price over Time",
        "y": "Release Price (USD):Q",
        "color": vendor_colormap,
        "shape": "GPU Type",
        "tooltip": ["Release Price (USD)"],
    },
    "fperdollar": {
        "df": df[df["Single precision GFLOPS/USD"].notnull()],
        "title": "GFLOPS per Dollar over Time",
        "y": "Single precision GFLOPS/USD:Q",
        "yscale": "linear",
        "color": vendor_colormap,
        "shape": "GPU Type",
        "tooltip": [
            "Single-precision GFLOPS",
            "Release Price (USD)",
            "Single precision GFLOPS/USD",
        ],
    },
    "fpw": {
        "df": df[df["Single precision GFLOPS/Watt"].notnull()],
        "title": "GFLOPS per Watt over Time",
        "color": "Fab (nm):N",
        "y": "Single precision GFLOPS/Watt:Q",
        "shape": vendor_shape,
        "tooltip": [
            "Fab (nm)",
            "Single-precision GFLOPS",
            "TDP (Watts)",
            "Single precision GFLOPS/Watt",
        ],
    },
    "fpwsp": {
        "title": "GFLOPS per Watt vs. Peak Processing Power",
        "color": "Fab (nm):N",
        "x": "Single-precision GFLOPS:Q",
        "xscale": "log",
        "y": "Single precision GFLOPS/Watt:Q",
        "shape": vendor_shape,
        "tooltip": [
            "Fab (nm)",
            "Single-precision GFLOPS",
            "TDP (Watts)",
            "Single precision GFLOPS/Watt",
        ],
    },
    "fpwbw": {
        "title": "GFLOPS per Watt vs. Memory Bandwidth",
        "color": "Fab (nm):N",
        "x": "Memory Bandwidth (GB/s):Q",
        "xscale": "log",
        "y": "Single precision GFLOPS/Watt:Q",
        "shape": vendor_shape,
        "tooltip": ["Fab (nm)", "Memory Bandwidth (GB/s)"],
    },
    "ai": {
        "title": "Arithmetic Intensity over Time",
        "df": df[df["Arithmetic intensity (FLOP/B)"].notnull()],
        "color": vendor_colormap,
        "y": "Arithmetic intensity (FLOP/B):Q",
        "shape": "GPU Type",
        "tooltip": [
            "Arithmetic intensity (FLOP/B)",
            "Single-precision GFLOPS",
            "Memory Bandwidth (GB/s)",
        ],
    },
    "aisp": {
        "title": "Arithmetic Intensity vs. Peak Processing Power",
        "color": "Fab (nm):N",
        "x": "Single-precision GFLOPS:Q",
        "xscale": "log",
        "y": "Arithmetic intensity (FLOP/B):Q",
        "shape": vendor_shape,
        "tooltip": [
            "Fab (nm)",
            "Single-precision GFLOPS",
            "Memory Bandwidth (GB/s)",
        ],
    },
    "aibw": {
        "title": "Arithmetic Intensity vs. Memory Bandwidth",
        "color": "Fab (nm):N",
        "x": "Memory Bandwidth (GB/s):Q",
        "xscale": "log",
        "y": "Arithmetic intensity (FLOP/B):Q",
        "shape": vendor_shape,
        "tooltip": [
            "Fab (nm)",
            "Single-precision GFLOPS",
            "Memory Bandwidth (GB/s)",
        ],
    },
    "pwr": {
        "df": df[df["TDP (Watts)"].notnull()],
        "title": "Power over Time",
        "y": "TDP (Watts)",
        "shape": vendor_shape,
        "color": "Fab (nm):N",
        "tooltip": ["Fab (nm)", "TDP (Watts)"],
    },
    "pwrdens": {
        "df": df[df["Watts/mm2"].notnull()],
        "title": "Power density over Time",
        "y": "Watts/mm2",
        "yscale": "linear",
        "shape": vendor_shape,
        "color": "Fab (nm):N",
        "tooltip": ["Fab (nm)", "TDP (Watts)", "Die size (mm2)", "Watts/mm2"],
    },
    "transdens": {
        "df": df[df["Transistor Density (B/mm2)"].notnull()],
        "title": "Transistor density over Time",
        "y": "Transistor Density (B/mm2)",
        "shape": vendor_shape,
        "color": "Fab (nm):N",
        "tooltip": [
            "Fab (nm)",
            "Transistor Density (B/mm2)",
            "Die size (mm2)",
        ],
    },
    "tdpvsdens": {
        "title": "GFLOPS per Area vs. GFLOPS per Watt",
        "x": "Single precision GFLOPS/Watt:Q",
        "xscale": "log",
        "y": "Single-precision GFLOPS/mm2:Q",
        "color": "Fab (nm):N",
        "shape": vendor_shape,
        "tooltip": [
            "Fab (nm)",
            "Die size (mm2)",
            "Transistor Density (B/mm2)",
            "Single-precision GFLOPS",
            "TDP (Watts)",
            "Die size (mm2)",
            "Single precision GFLOPS/Watt",
            "Single-precision GFLOPS/mm2",
        ],
    },
}

# merge in defaults
# first prepend default for appropriate fields
for key in config:
    for field in ["tooltip"]:
        if field in config[key] and field in config_default:
            config[key][field] = config_default[field] + config[key][field]
for key in config:
    # d | other: The values of other take priority when d and other share keys.
    config[key] = config_default | config[key]
script_dir = os.path.dirname(os.path.realpath("__file__"))
rel_path = "plots"
outputdir = os.path.join(script_dir, rel_path)


def stripShorthand(str):
    if str[-2] == ":" and str[-1].isupper():
        str = str[:-2]
    if str[0] == "[" and str[-1] == "]":
        str = str[1:-1]
    return str


def used_columns(c):
    """Column names a chart's encodings reference. Each field is either a
    shorthand string ("Launch:T") or an Altair channel object (alt.Color)."""
    fields = [c["x"], c["y"], c["color"], c["shape"], *c["tooltip"]]
    if c.get("trend_groupby"):
        fields.append(c["trend_groupby"])
    names = [f if isinstance(f, str) else f.shorthand for f in fields]
    return list(dict.fromkeys(stripShorthand(n) for n in names))


def trim_df(c):
    """Keep only the columns the chart uses. Altair embeds the whole
    DataFrame in every output file, and serializing hundreds of unused
    columns dominated runtime (and made each HTML file ~19 MB)."""
    cols = used_columns(c)
    missing = [col for col in cols if col not in c["df"].columns]
    if missing:
        print(f"  {c['title']}: can't trim, unknown columns {missing}")
        return c["df"]
    return c["df"][cols]


# Trend lines on every "over Time" chart: exponential growth, fit as a
# straight line to log10(value) against launch date by least squares, over
# GPUs launched in TREND_START or later. Two fits per series:
#   - all GPUs, which describes the typical part;
#   - the best GPU of each calendar year (largest value, or smallest where
#     smaller is better, e.g. feature size), which describes the leading edge.
# The HTML shows both, each toggled by clicking its legend entry; the
# "with trend" PDF shows only the all-GPU fit.
TREND_START = pd.Timestamp("2008-01-01")
TREND_ALL = "All GPUs"
TREND_COLORS = ["#222222", "#8e24aa"]  # all GPUs: near-black; yearly best: purple
TREND_MIN_POINTS = 5
TREND_PARAM = "trend"


def decimal_year(dates):
    return dates.dt.year + (dates.dt.dayofyear - 1) / 365.25


def growth_text(slope):
    """'+36%/yr' and '2× every 2.2 yr' for a log10-per-year slope."""
    rate = f"{10**slope - 1:+.0%}/yr"
    if slope > 0:
        return rate, f"2× every {np.log10(2) / slope:.1f} yr"
    if slope < 0:
        return rate, f"½× every {np.log10(2) / -slope:.1f} yr"
    return rate, "no change"


def frontier_label(c):
    return c.get("frontier_label") or (
        "Yearly min" if c.get("frontier") == "min" else "Yearly max"
    )


def trend_frame(c):
    """Fitted trend lines for chart `c`, one row per drawn point, or None if
    the chart is not over time. Text columns describe each fit for labels
    and tooltips."""
    if c["x"] != "Launch:T":
        return None
    yname = stripShorthand(c["y"])
    data = c["df"][["Launch", yname] + ([c["trend_groupby"]] if c.get("trend_groupby") else [])].copy()
    data[yname] = pd.to_numeric(data[yname], errors="coerce")
    data = data[(data["Launch"] >= TREND_START) & (data[yname] > 0)]
    groups = data.groupby(c["trend_groupby"]) if c.get("trend_groupby") else [("", data)]
    pick = "idxmin" if c.get("frontier") == "min" else "idxmax"
    rows = []
    for series, g in groups:
        best = g.loc[getattr(g.groupby(g["Launch"].dt.year)[yname], pick)()]
        for kind, pts in [(TREND_ALL, g), (frontier_label(c), best)]:
            if len(pts) < TREND_MIN_POINTS:
                continue
            t = decimal_year(pts["Launch"])
            logy = np.log10(pts[yname])
            slope, intercept = np.polyfit(t, logy, 1)
            r2 = np.corrcoef(t, logy)[0, 1] ** 2
            rate, doubling = growth_text(slope)
            # name the series on charts with several ("Single-precision
            # GFLOPS" -> "Single"), or the labels can't be told apart
            name = f"{str(series).split('-')[0].split(' ')[0]}: " if series != "" else ""
            # many points, so the line also curves correctly on linear axes
            dates = pd.Series(pd.date_range(pts["Launch"].min(), pts["Launch"].max(), periods=40))
            rows.append(pd.DataFrame({
                "Launch": dates,
                yname: 10 ** (intercept + slope * decimal_year(dates)),
                "Trend": kind,
                "Series": series,
                "Growth": rate,
                "Doubling": doubling,
                "Label": f"{name}{rate}\n{doubling}",
                "R²": round(r2, 2),
                "GPUs fit": len(pts),
                "Fit span": f"{pts['Launch'].min().year}–{pts['Launch'].max().year}",
            }))
    return pd.concat(rows, ignore_index=True) if rows else None


def trend_layers(c, fits, kinds, toggle):
    """Line + label layers for the fits in `fits` whose kind is in `kinds`.
    With `toggle`, clicking a kind's legend entry shows/hides its lines and
    labels, and the legend entry fades while they are hidden."""
    fits = fits[fits["Trend"].isin(kinds)]
    x = alt.X(c["x"], scale=alt.Scale(type=c["xscale"]))
    y = alt.Y(stripShorthand(c["y"]) + ":Q", scale=alt.Scale(type=c["yscale"]))
    colors = dict(zip([TREND_ALL, frontier_label(c)], TREND_COLORS))
    stroke_scale = alt.Scale(domain=kinds, range=[colors[k] for k in kinds])
    tooltip = ["Trend:N"] + (["Series:N"] if c.get("trend_groupby") else []) + [
        "Growth:N", "Doubling:N", "R²:Q", "GPUs fit:Q", "Fit span:N"]

    if toggle:
        param = alt.selection_point(
            name=TREND_PARAM,
            fields=["Trend"],
            bind="legend",
            toggle="true",  # every click flips that entry (default needs shift)
            clear=False,  # don't let a double-click hide everything
            # Vega-Lite fades the legend entries that are not selected, but
            # treats an empty selection as "all selected". A placeholder
            # value with no legend entry or data keeps the selection from
            # ever emptying, so with every trend switched off, every entry
            # still fades.
            value=[{"Trend": k} for k in kinds] + [{"Trend": "(placeholder)"}],
        )
        shown = alt.condition(param, alt.value(1.0), alt.value(0.0), empty=False)
        legend = alt.Legend(
            title=f"Trend since {TREND_START.year} (click to toggle)",
            symbolStrokeWidth=3,
        )
    else:
        shown = alt.value(1.0)
        legend = alt.Legend(title=f"Trend since {TREND_START.year}", symbolStrokeWidth=3)

    base = alt.Chart(fits).encode(
        x=x, y=y, detail=["Series:N", "Trend:N"], opacity=shown
    )
    casing = base.mark_line(color="white", strokeWidth=6)  # keeps lines legible over points
    line = base.mark_line(strokeWidth=2.5).encode(
        stroke=alt.Stroke("Trend:N", scale=stroke_scale, legend=legend),
        tooltip=tooltip,
    )
    if toggle:
        line = line.add_params(param)

    layers = [casing, line]
    lines = fits.groupby(["Trend", "Series"])
    for kind in kinds:
        color = colors[kind]
        # All-GPU labels go below the right end of their line; yearly-best
        # labels above the left end of theirs. The two kinds' lines end near
        # each other, so labels at the same end would collide.
        all_gpus = kind == TREND_ALL
        anchors = lines.tail(1) if all_gpus else lines.head(1)
        style = dict(
            align="right" if all_gpus else "left",
            baseline="top" if all_gpus else "bottom",
            dx=-2 if all_gpus else 2, dy=8 if all_gpus else -8,
            fontSize=14, fontWeight="bold", lineBreak="\n",
        )
        text = alt.Chart(anchors[anchors["Trend"] == kind]).encode(
            x=x, y=y, text="Label:N", opacity=shown, tooltip=tooltip
        )
        layers += [
            text.mark_text(**style, stroke="white", strokeWidth=4, strokeJoin="round"),
            text.mark_text(**style, color=color),
        ]
    return layers


readme = f"""# GPU Statistics

Data sourced from [Wikipedia's NVIDIA GPUs page](https://en.wikipedia.org/wiki/List_of_Nvidia_graphics_processing_units), [Wikipedia's AMD GPUs page](https://en.wikipedia.org/wiki/List_of_AMD_graphics_processing_units), [Wikipedia's Intel Xe page](https://en.wikipedia.org/wiki/Intel_Xe), and [Wikipedia's Intel Arc page](https://en.wikipedia.org/wiki/Intel_Arc). Boards with more than one GPU (e.g., GeForce GTX 690, Radeon Pro Duo) are left out.

## Trend lines

Every plot over time has exponential trend lines fit to GPUs launched in {TREND_START.year} or later. Each fit is a least-squares straight line through log(value) against launch date. Its label gives the annual growth rate and the doubling (or halving) time. There are two fits per data series:

- **{TREND_ALL}** fits every GPU, so it describes the typical part.
- **Yearly max** fits only the best GPU launched in each calendar year, so it describes the leading edge. On Processing Power this is labeled "fastest GPUs"; on Feature size the best is the smallest, so it is the yearly minimum.

In the HTML plots, click a trend's legend entry to hide or show it; hover over a line for its R² and the number of GPUs fit. Each over-time plot has two PDFs: one without trend lines and one with the {TREND_ALL} trend.

## Plots

"""

for key in config:
    color_selection = alt.selection_point(encodings=["color"], bind="legend")
    shape_selection = alt.selection_point(encodings=["shape"], bind="legend")
    combined_selection = alt.PredicateComposition(
        {"and": [color_selection, shape_selection]}
    )

    c = config[key]
    title = c["title"]
    base = (
        alt.Chart(trim_df(c))
        .encode(
            x=alt.X(
                c["x"],
                scale=alt.Scale(type=c["xscale"]),
            ),
            y=alt.Y(
                c["y"],
                scale=alt.Scale(type=c["yscale"]),
            ),
        )
    )
    points = (
        base.mark_point()
        .encode(
            color=c["color"],
            shape=c["shape"],
            opacity=alt.condition(combined_selection, alt.value(1.0), alt.value(0.1)),
            tooltip=c["tooltip"],
        )
        .interactive()
        .add_params(color_selection)
        .add_params(shape_selection)
    )

    def finish(*layers):
        # trend lines use the stroke channel, so their legend stays separate
        # from the points' color legend without any scale resolution
        return alt.layer(*layers).properties(width=1213, height=750, title=title)

    fits = trend_frame(c)
    # percent-encode: Markdown link targets can't contain spaces
    def link(text, filename):
        return f"[{text}](plots/{quote(filename)})"

    links = [link("html", f"{title}.html"), link("pdf", f"{title}.pdf")]
    finish(points).save(os.path.join(outputdir, title + ".pdf"), engine="vl-convert")
    if fits is None:
        finish(points).save(os.path.join(outputdir, title + ".html"), inline=True)
    else:
        kinds = [TREND_ALL, frontier_label(c)]
        finish(points, *trend_layers(c, fits, kinds, toggle=True)).save(
            os.path.join(outputdir, title + ".html"), inline=True
        )
        finish(points, *trend_layers(c, fits, [TREND_ALL], toggle=False)).save(
            os.path.join(outputdir, title + " with trend.pdf"), engine="vl-convert"
        )
        links.append(link("pdf with trend", f"{title} with trend.pdf"))
    readme += f"- {title} [{', '.join(links)}]\n"

with open(os.path.join(outputdir, "../README.md"), "w") as f:
    f.write(readme)

# print particular row
# pd.set_option("display.max_columns", None)
# row = df[df["Model"] == "NAME OF MODEL"]
# row = row[row.columns[~row.isnull().all()]]
# print(row)

# df.to_csv("/tmp/gpu.csv", encoding="utf-8")

# if we're looking for a particular value, here's how we find it:
# search_val = "1066"
# for col in df.columns:
#     try:
#         if df[col].dtype.kind == "O":
#             idx = df[col].tolist().index(search_val)
#             print(f"val: {search_val}, col: {col}, index: {idx}")
#     except valueError:
#         pass
