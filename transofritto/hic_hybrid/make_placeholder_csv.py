#!/usr/bin/env python
"""Create placeholder augmented CSVs (same columns + ``HiC`` = 0.0) for smoke tests.

The real augmented CSVs (``<project>/data/<cell>_genomic_hic.csv``) are produced by the
data-scientist agent with the actual Hi-C signal.  This helper only writes throw-away
copies under ``<project>/data/tmp/`` and never touches the repo CSVs.

    python transofritto/hic_hybrid/make_placeholder_csv.py --cell H1
    # -> <project>/data/tmp/H1_genomic_hic0.csv
"""

from __future__ import annotations

import argparse
import os
import sys

if __package__ in (None, ""):
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

import pandas as pd

from transofritto.hic_hybrid.data import HIC_COL
from transofritto.hic_hybrid.paths import PROJECT_TMP_DIR, REPO_DATA_DIR


def make_placeholder(cell: str, src: str | None = None, out_dir: str | None = None,
                     hic_value: float = 0.0, tag: str = "hic0") -> str:
    src = src or str(REPO_DATA_DIR / f"{cell}_genomic.csv")
    out_dir = out_dir or str(PROJECT_TMP_DIR)
    os.makedirs(out_dir, exist_ok=True)
    df = pd.read_csv(src)
    if HIC_COL in df.columns:
        raise ValueError(f"{src} already has a {HIC_COL} column; refusing to overwrite with placeholder")
    # insert right after the 9 Soffritto features (before target_*), matching the likely
    # layout of the augmented CSV (selection is by name, so order is not critical).
    cols = list(df.columns)
    insert_at = cols.index("target_1") if "target_1" in cols else len(cols)
    df.insert(insert_at, HIC_COL, float(hic_value))
    out = os.path.join(out_dir, f"{cell}_genomic_{tag}.csv")
    df.to_csv(out, index=False)
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cell", type=str, default="H1")
    p.add_argument("--cells", nargs="+", type=str, default=None)
    p.add_argument("--src", type=str, default=None)
    p.add_argument("--out_dir", type=str, default=None)
    p.add_argument("--hic_value", type=float, default=0.0)
    p.add_argument("--tag", type=str, default="hic0")
    a = p.parse_args(argv)
    cells = a.cells or [a.cell]
    for c in cells:
        out = make_placeholder(c, src=a.src if len(cells) == 1 else None, out_dir=a.out_dir,
                               hic_value=a.hic_value, tag=a.tag)
        print(f"[placeholder] wrote {out} (HiC={a.hic_value})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
