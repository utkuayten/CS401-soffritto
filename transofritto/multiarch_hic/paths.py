"""Paths for the ``multiarch_hic`` package (reuses ``hic_hybrid.paths`` conventions).

Code lives in the repo clone: ``<project>/transofritto/repo/transofritto/multiarch_hic``.
Data, runs and experiment records live in the project tree (outside the repo clone).
"""

from __future__ import annotations

from pathlib import Path

from transofritto.hic_hybrid.paths import (  # noqa: F401  (re-exported for convenience)
    EXP_ROOT_DEFAULT,
    PROJECT_DATA_DIR,
    PROJECT_DIR,
    PROJECT_RUNS_DIR,
    REPO_DIR,
    REPO_TRANSOFRITTO_DIR,
    TEACHERS_DIR,
    TEACHER_REGISTRY,
    default_data_csv,
)

PACKAGE_NAME = "multiarch_hic"
MULTIARCH_RUNS_DIR = PROJECT_RUNS_DIR / PACKAGE_NAME
SMOKE_ROOT = MULTIARCH_RUNS_DIR / "_smoke"
BENCH_ROOT = MULTIARCH_RUNS_DIR / "_bench"
SUITE_LOG_DIR = MULTIARCH_RUNS_DIR / "_suite_logs"
TEACHER_REF_JSON = PROJECT_RUNS_DIR / "teacher_validation" / "teacher_ref_kl_by_cell_chr6_chr9.json"

__all__ = [
    "PROJECT_DIR", "REPO_DIR", "PROJECT_RUNS_DIR", "PROJECT_DATA_DIR", "TEACHERS_DIR",
    "EXP_ROOT_DEFAULT", "TEACHER_REGISTRY", "default_data_csv", "PACKAGE_NAME",
    "MULTIARCH_RUNS_DIR", "SMOKE_ROOT", "BENCH_ROOT", "SUITE_LOG_DIR", "TEACHER_REF_JSON",
]
