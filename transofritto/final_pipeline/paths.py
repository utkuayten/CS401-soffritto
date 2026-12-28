"""Paths for the ``final_pipeline`` package (unified all-cell / all-protocol pipeline).

Code lives in the repo clone (``<project>/repo/transofritto/final_pipeline``); data, runs,
official teacher copies and the release manifest live in the project tree (outside the repo).
"""

from __future__ import annotations

from transofritto.hic_hybrid.paths import (  # noqa: F401  (re-exported)
    EXP_ROOT_DEFAULT,
    PROJECT_DATA_DIR,
    PROJECT_DIR,
    PROJECT_RUNS_DIR,
    REPO_DIR,
    REPO_TRANSOFRITTO_DIR,
    TEACHERS_DIR,
    default_data_csv,
)

PACKAGE_NAME = "final_pipeline"
import os
from pathlib import Path

FINAL_RUNS_DIR = PROJECT_RUNS_DIR / "final_pipeline"
OFFICIAL_TEACHERS_DIR = PROJECT_DATA_DIR / "teachers" / "official"
# env overrides exist so smoke tests / alternate layouts do not touch the real caches
TEACHER_CACHE_DIR = Path(os.environ.get("FINAL_PIPELINE_TEACHER_CACHE", str(FINAL_RUNS_DIR / "_teacher_cache")))
LOCO_TEACHERS_DIR = Path(os.environ.get("FINAL_PIPELINE_LOCO_TEACHERS_DIR", str(FINAL_RUNS_DIR / "loco_teachers")))
HPO_DIR = FINAL_RUNS_DIR / "_hpo"
SMOKE_DIR = FINAL_RUNS_DIR / "_smoke"
BASELINE_OFFICIAL_DIR = FINAL_RUNS_DIR / "baseline_official"
RELEASE_DIR = PROJECT_DIR / "release"
WEIGHTS_DIR = RELEASE_DIR / "weights"

# official published Soffritto checkpoints (read-only source folder)
DOWNLOADS_DIR = "/Users/ozgun/Downloads/Soffritto-main 2"
DOWNLOADS_TEACHERS_DIR = DOWNLOADS_DIR + "/trained_models"
TEACHER_VALIDATION_DIR = PROJECT_RUNS_DIR / "teacher_validation"

__all__ = [name for name in dir() if not name.startswith("_")]
