"""Paths for the ``archzoo_hic`` package (reuses ``hic_hybrid.paths`` conventions)."""

from __future__ import annotations

from transofritto.hic_hybrid.paths import (  # noqa: F401  (re-exported for convenience)
    EXP_ROOT_DEFAULT,
    PROJECT_DATA_DIR,
    PROJECT_DIR,
    PROJECT_RUNS_DIR,
    REPO_DIR,
    TEACHERS_DIR,
    TEACHER_REGISTRY,
    default_data_csv,
)

PACKAGE_NAME = "archzoo_hic"
ARCHZOO_RUNS_DIR = PROJECT_RUNS_DIR / "archzoo"
STACK_HPO_DIR = ARCHZOO_RUNS_DIR / "_hpo_stack"
STACK_BENCH_DIR = ARCHZOO_RUNS_DIR / "_bench"
SMOKE_DIR = ARCHZOO_RUNS_DIR / "_smoke"
MULTIARCH_RUNS_DIR = PROJECT_RUNS_DIR / "multiarch_hic"

__all__ = [
    "PROJECT_DIR", "REPO_DIR", "PROJECT_RUNS_DIR", "PROJECT_DATA_DIR", "TEACHERS_DIR",
    "EXP_ROOT_DEFAULT", "TEACHER_REGISTRY", "default_data_csv", "PACKAGE_NAME",
    "ARCHZOO_RUNS_DIR", "STACK_HPO_DIR", "STACK_BENCH_DIR", "SMOKE_DIR", "MULTIARCH_RUNS_DIR",
]
