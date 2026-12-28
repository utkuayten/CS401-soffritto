"""Cell-line registry: chromosomes, CSV paths, feature/target columns, official teachers.

All five cell lines share the same 9 base feature columns (fixed order = Soffritto teacher
columns).  ``10f`` = the 9 base columns + one Hi-C column (default ``HiC`` = hic_eig100)
as the 10th input channel.  Targets are ``target_1..target_16`` (fractions summing to 1).
Human cell lines have chromosomes 1-22; mouse cell lines (mESC, mNPC) 1-19.
"""

from __future__ import annotations

import os
from typing import Dict, List, Optional, Tuple

from .paths import DOWNLOADS_TEACHERS_DIR, OFFICIAL_TEACHERS_DIR, PROJECT_DATA_DIR, TEACHER_VALIDATION_DIR

CELLS: Tuple[str, ...] = ("H1", "H9", "HCT116", "mESC", "mNPC")
MOUSE_CELLS: Tuple[str, ...] = ("mESC", "mNPC")
HUMAN_CELLS: Tuple[str, ...] = ("H1", "H9", "HCT116")

VAL_CHROM: int = 6
TEST_CHROM: int = 9
# leave-one-chromosome-out (LOCO): validation chromosome per pre-registered outer fold
LOCO_VAL_CHROM_FOR_FOLD6: int = 5

BASE_FEATURE_COLS: List[str] = [
    "H3K27ac", "H3K27me3", "H3K36me3", "H3K4me1", "H3K4me3", "H3K9me3",
    "GC_content", "gene_density", "2-stage",
]
TARGET_COLS: List[str] = [f"target_{i}" for i in range(1, 17)]
N_CLASSES: int = 16
HIC_COL_CHOICES: Tuple[str, ...] = ("HiC", "HiC_eig50", "HiC_eig250", "HiC_locoe50", "HiC_insul50", "HiC_eig250m")
DEFAULT_HIC_COL: str = "HiC"
# Hi-C column actually present per cell (checked against the CSV headers)
CELL_HIC_COLS: Dict[str, Tuple[str, ...]] = {
    "H1": ("HiC", "HiC_locoe50", "HiC_eig250", "HiC_insul50", "HiC_eig50"),
    "H9": ("HiC", "HiC_locoe50", "HiC_eig250", "HiC_eig50"),
    "HCT116": ("HiC", "HiC_locoe50", "HiC_eig250", "HiC_eig50"),
    "mESC": ("HiC", "HiC_locoe50", "HiC_eig250", "HiC_eig250m", "HiC_insul50", "HiC_eig50"),
    "mNPC": ("HiC", "HiC_locoe50", "HiC_eig250", "HiC_eig250m", "HiC_insul50", "HiC_eig50"),
}


def cell_chroms(cell: str) -> List[int]:
    """Chromosomes available for a cell: 1..22 (human) or 1..19 (mouse)."""
    if cell in MOUSE_CELLS:
        return list(range(1, 20))
    if cell in HUMAN_CELLS:
        return list(range(1, 23))
    raise KeyError(f"unknown cell {cell!r}; known: {CELLS}")


def cell_index(cell: str) -> int:
    return CELLS.index(cell)


def cell_csv(cell: str) -> str:
    """Path of the augmented genomic+Hi-C CSV in the project data dir."""
    p = PROJECT_DATA_DIR / f"{cell}_genomic_hic.csv"
    if not p.is_file():
        raise FileNotFoundError(f"CSV not found: {p}")
    return str(p)


def feature_cols(n_features: int, hic_col: str = DEFAULT_HIC_COL) -> List[str]:
    """Ordered model input columns: 9 base cols (9f) or 9 base + hic_col (10f)."""
    nf = int(n_features)
    if nf == 9:
        return list(BASE_FEATURE_COLS)
    if nf == 10:
        if hic_col not in HIC_COL_CHOICES:
            raise ValueError(f"hic_col must be one of {HIC_COL_CHOICES}, got {hic_col!r}")
        return list(BASE_FEATURE_COLS) + [hic_col]
    raise ValueError(f"n_features must be 9 or 10, got {n_features}")


# ---------------------------------------------------------------------------
# Official Soffritto checkpoints (canonical copies + hyper-parameters)
# ---------------------------------------------------------------------------
# kind: "intra" = intra-cell-line model (teacher for the intra protocol);
#       "left_out" = leave-one-cell-line-out model (teacher for LOCLO of that held-out cell).
# hidden/layers as verified from state_dict + official *_hyperparameters.json (audit C2).
OFFICIAL_TEACHERS: Dict[Tuple[str, str], Dict[str, object]] = {
    ("intra", "H1"): {"hidden": 64, "layers": 4, "file": "H1_intra_cell_line_model.pth", "params": 338448},
    ("intra", "H9"): {"hidden": 128, "layers": 4, "file": "H9_intra_cell_line_model.pth", "params": 1332240},
    ("intra", "HCT116"): {"hidden": 64, "layers": 4, "file": "HCT116_intra_cell_line_model.pth", "params": 338448},
    ("intra", "mESC"): {"hidden": 32, "layers": 4, "file": "mESC_intra_cell_line_model.pth", "params": 87312},
    ("intra", "mNPC"): {"hidden": 16, "layers": 4, "file": "mNPC_intra_cell_line_model.pth", "params": 23184},
    ("left_out", "H1"): {"hidden": 32, "layers": 3, "file": "H1_left_out_model.pth", "params": 62224},
    ("left_out", "H9"): {"hidden": 64, "layers": 4, "file": "H9_left_out_model.pth", "params": 338448},
    ("left_out", "HCT116"): {"hidden": 32, "layers": 3, "file": "HCT116_left_out_model.pth", "params": 62224},
    ("left_out", "mESC"): {"hidden": 32, "layers": 3, "file": "mESC_left_out_model.pth", "params": 62224},
    ("left_out", "mNPC"): {"hidden": 64, "layers": 3, "file": "mNPC_left_out_model.pth", "params": 239120},
}


def official_teacher_source(kind: str, cell: str) -> str:
    """Original (read-only) source path of an official Soffritto checkpoint."""
    if kind == "intra":
        if cell == "H1":
            return str(PROJECT_DATA_DIR / "teachers" / "H1_intra_cell_line_model.pth")
        return os.path.join(DOWNLOADS_TEACHERS_DIR, f"{cell}_intra_cell_line_model.pth")
    if kind == "left_out":
        if cell == "H1":
            return str(TEACHER_VALIDATION_DIR / "H1_left_out_model.pth")
        return os.path.join(DOWNLOADS_TEACHERS_DIR, f"{cell}_left_out_model.pth")
    raise ValueError(f"kind must be 'intra' or 'left_out', got {kind!r}")


def official_teacher_path(kind: str, cell: str) -> str:
    """Canonical project copy of an official checkpoint (see setup_official_teachers.py)."""
    return str(OFFICIAL_TEACHERS_DIR / str(OFFICIAL_TEACHERS[(kind, cell)]["file"]))


def official_teacher_hparams_json(kind: str, cell: str) -> str:
    p = official_teacher_path(kind, cell)
    return os.path.splitext(p)[0] + "_hyperparameters.json"
