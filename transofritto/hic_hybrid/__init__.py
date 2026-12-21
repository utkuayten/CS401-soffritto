"""Hi-C + Informer + frozen Soffritto BiLSTM teacher hybrid training package.

Modules
-------
data.py               chromosome-boundary-aware Dataset/loaders (10 encoder features incl. HiC)
model.py              SoffrittoTeacher, load_teacher, HiCHybrid (Informer + decoder-history modes)
informer_core/        self-contained copy of the repo's Informer modules
exp.py                training loop, evaluation metrics, checkpoints, .ivmex run records
train_hic_hybrid.py   argparse CLI for a single run
optuna_search.py      resumable Optuna TPE search (sqlite storage, n_jobs=1)
validate_teachers.py  teacher checkpoint load check + chr9 test KL/Spearman report
mem_sweep.py          MPS batch-size memory / speed sweep
make_placeholder_csv.py  placeholder HiC=0 CSVs for smoke tests (data/tmp only)
"""

__version__ = "0.1.0"
