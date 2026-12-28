"""final_pipeline — unified all-cell / all-protocol training, testing and release pipeline.

Modules: cells (registry), data (protocol builder), teachers (frozen Soffritto teacher
resolution + cache), models (unified model registry), core (train/eval loops), train,
evaluate (standalone reproducible testing), evaluate_official (official Soffritto baselines),
hpo (val-only Optuna studies), setup_official_teachers, make_manifest, smoke_pipeline.
"""

from .paths import (BASELINE_OFFICIAL_DIR, EXP_ROOT_DEFAULT, FINAL_RUNS_DIR, HPO_DIR,  # noqa: F401
                    LOCO_TEACHERS_DIR, OFFICIAL_TEACHERS_DIR, RELEASE_DIR, SMOKE_DIR,
                    TEACHER_CACHE_DIR, WEIGHTS_DIR)
