"""Project paths + teacher checkpoint registry for the Hi-C hybrid package.

The package lives in the repo clone at
``<project>/transofritto/repo/transofritto/hic_hybrid`` where ``<project>`` is
``/Users/ozgun/ivmeX/Default Project/transofritto`` (override with env var
``TRANSOFRITTO_PROJECT_DIR``).  Data, runs and experiment records live in the project
tree (outside the repo clone); only code lives in the repo.
"""

from __future__ import annotations

import os
from pathlib import Path

PROJECT_DIR = Path(os.environ.get("TRANSOFRITTO_PROJECT_DIR",
                                  "/Users/ozgun/ivmeX/Default Project/transofritto"))
REPO_DIR = Path(__file__).resolve().parents[2]                 # <repo>
REPO_TRANSOFRITTO_DIR = Path(__file__).resolve().parents[1]    # <repo>/transofritto
REPO_DATA_DIR = REPO_TRANSOFRITTO_DIR / "data"                 # repo genomic CSVs (read-only use!)

PROJECT_DATA_DIR = PROJECT_DIR / "data"
PROJECT_TMP_DIR = PROJECT_DATA_DIR / "tmp"
PROJECT_RUNS_DIR = PROJECT_DIR / "runs"
PROJECT_SCRIPTS_DIR = PROJECT_DIR / "scripts"
TEACHERS_DIR = PROJECT_DATA_DIR / "teachers"                   # local copies of teacher ckpts
EXP_ROOT_DEFAULT = PROJECT_DIR.parent / ".ivmex" / "experiments"

# Soffritto published checkpoints (read-only source)
DOWNLOADS_TEACHERS_DIR = Path("/Users/ozgun/Downloads/Soffritto-main 2/trained_models")

# Intra-cell-line Soffritto teachers (9 -> 16, hidden/layers from *_hyperparameters.json).
# H1: the H1 intra-cell-line checkpoint is NOT in the published Downloads folder; it was
# recovered from the repo git history (commit 9185793 / 4770eaa,
# transofritto/data/trained_models/H1_intra_cell_line_model.pth, hidden 64 / layers 4)
# and copied to <project>/data/teachers/.  Validated on chr9: KL 0.0388, Spearman 0.931.
TEACHER_REGISTRY = {
    "H1": {"ckpt": str(TEACHERS_DIR / "H1_intra_cell_line_model.pth"), "hidden": 64, "layers": 4},
    "H9": {"ckpt": str(DOWNLOADS_TEACHERS_DIR / "H9_intra_cell_line_model.pth"), "hidden": 128, "layers": 4},
    "HCT116": {"ckpt": str(DOWNLOADS_TEACHERS_DIR / "HCT116_intra_cell_line_model.pth"), "hidden": 64, "layers": 4},
    "mESC": {"ckpt": str(DOWNLOADS_TEACHERS_DIR / "mESC_intra_cell_line_model.pth"), "hidden": 32, "layers": 4},
    "mNPC": {"ckpt": str(DOWNLOADS_TEACHERS_DIR / "mNPC_intra_cell_line_model.pth"), "hidden": 16, "layers": 4},
}


def default_data_csv(cell: str) -> str:
    """Augmented Hi-C CSV if present in <project>/data, else repo CSV (no HiC column)."""
    aug = PROJECT_DATA_DIR / f"{cell}_genomic_hic.csv"
    if aug.is_file():
        return str(aug)
    return str(REPO_DATA_DIR / f"{cell}_genomic.csv")
