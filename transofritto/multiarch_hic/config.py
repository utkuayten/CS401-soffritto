"""Default configurations (repo-tuned) for the 4 architectures.

Architecture hyperparameters are the repo's genomic-tuned values:
  * Soffritto   : hidden 64 / layers 4 (= frozen H1 intra teacher), lr 1e-3, wd 0.01, chunk 32
                  (repo/soffritto/train_intra_cell_line.py + data/teachers/H1_*_hyperparameters.json)
  * iTransformer: repo/iTransformer/train_intra_cell.py defaults (d_model 256, n_heads 2,
                  e_layers 2, d_ff 2048, dropout 0.1572093622, lr 4.952468083e-4, batch 128)
  * PatchTST    : repo/PatchTST/PatchTST_supervised/run_longExp.py defaults (d_model 64,
                  n_heads 8, e_layers 2, d_ff 1024, dropout 0.2474417505, patch_len 8, stride 2,
                  fc_dropout 0.001834363147, head_dropout 0.006436888576, revin 0,
                  decomposition 1, kernel_size 25, lr 4.894470598e-4, wd 0.00555477304)
  * Autoformer  : run_longExp.py parser defaults (d_model 64, n_heads 8, e_layers 2,
                  d_layers 1, d_ff 1024, moving_avg 25, factor 5,
                  lr 4.894470598e-4, wd 0.00555477304, embed timeF, freq w) with
                  **dropout 0.0** (was 0.2474417505).  The 0.2474 dropout was tuned for
                  PatchTST and made Autoformer diverge / behave pathologically in eval mode
                  (README §10); dropout 0.0 was chosen by validation-only tuning on H1 chr6
                  (`tune_autoformer.py`, `runs/multiarch_hic/_tune_autoformer/TRIALS.md`).

Common geometry for every model: ``seq_len=32, label_len=16, pred_len=1``.
Batch size: 128 for all three windowed architectures (the repo defaults are 128 for
iTransformer and 512 for PatchTST/Autoformer; 128 is used uniformly for MPS memory safety and
so every windowed architecture has the same 363 optimizer steps per epoch on H1).
LR schedule: constant by default (``--lr_schedule`` supports cosine / warmup_cosine / step).
Epoch budgets (long-budget defaults, set after the speed/batch benchmark, see README §6):
Soffritto 200/patience 30; Autoformer 150/25; iTransformer 150/25; PatchTST 100/20.
Batch size stays 128 for every windowed architecture (256/512 gave <=13% gain or were
slower; 2-process MPS concurrency gave only ~1.1x throughput -> sequential).
"""

from __future__ import annotations

from typing import Any, Dict, List

SEEDS_DEFAULT: List[int] = [42, 43, 44]

# Teacher-history conditioning head (shared design for iTransformer & PatchTST;
# unused in Autoformer teacher-history mode, which feeds teacher prob history directly
# into its decoder initialisation instead).
COND_DEFAULTS: Dict[str, Any] = dict(d_cond=64, n_heads=4, n_layers=1, d_ff=128, dropout=0.0)

ARCH_DEFAULTS: Dict[str, Dict[str, Any]] = {
    "soffritto": dict(
        hidden_dim=64, num_layers=4,
        lr=1e-3, weight_decay=0.01, batch_size=32, grad_clip=1.0,
        epochs=200, patience=30,
    ),
    # Autoformer: repo parser defaults (d_model 64, n_heads 8, e 2 / d 1, d_ff 1024,
    # moving_avg 25, factor 5, lr 4.894470598e-4, wd 5.55477304e-3, batch 128) with ONE change:
    # dropout 0.0 instead of the PatchTST-tuned 0.2474 (validation-only tuning on H1 chr6:
    # dropout 0.2474 -> training divergence / pathological eval-mode output; dropout 0.0 is
    # stable, val chr6 0.164 (9f) / 0.178 (10f) in the tuning trials, see
    # runs/multiarch_hic/_tune_autoformer/TRIALS.md and README §10).
    "autoformer": dict(
        d_model=64, n_heads=8, e_layers=2, d_layers=1, d_ff=1024, moving_avg=25, factor=5,
        dropout=0.0, embed_type=1, embed="timeF", freq="w", activation="gelu",
        lr=4.894470598e-4, weight_decay=0.00555477304, batch_size=128, grad_clip=1.0,
        epochs=150, patience=25,
    ),
    "itransformer": dict(
        d_model=256, n_heads=2, e_layers=2, d_ff=2048, dropout=0.1572093622, factor=2,
        embed="timeF", freq="w", use_norm=0, activation="gelu",
        lr=4.952468083e-4, weight_decay=0.0, batch_size=128, grad_clip=1.0,
        epochs=150, patience=25,
    ),
    "patchtst": dict(
        d_model=64, n_heads=8, e_layers=2, d_ff=1024, dropout=0.2474417505,
        fc_dropout=0.001834363147, head_dropout=0.006436888576, patch_len=8, stride=2,
        padding_patch="None", revin=0, affine=0, subtract_last=0, decomposition=1,
        kernel_size=25, individual=0,
        lr=4.894470598e-4, weight_decay=0.00555477304, batch_size=128, grad_clip=1.0,
        epochs=100, patience=20,
    ),
}

# keys that are optimisation / training-loop settings (not model constructor kwargs)
SOFFRITTO_KEYS = {"hidden_dim", "num_layers"}
ARCH_HPARAM_KEYS: Dict[str, List[str]] = {
    "soffritto": ["hidden_dim", "num_layers"],
    "autoformer": ["d_model", "n_heads", "e_layers", "d_layers", "d_ff", "moving_avg", "factor",
                   "dropout", "embed_type", "embed", "freq", "activation"],
    "itransformer": ["d_model", "n_heads", "e_layers", "d_ff", "dropout", "factor", "embed",
                     "freq", "use_norm", "activation"],
    "patchtst": ["d_model", "n_heads", "e_layers", "d_ff", "dropout", "fc_dropout",
                 "head_dropout", "patch_len", "stride", "padding_patch", "revin", "affine",
                 "subtract_last", "decomposition", "kernel_size", "individual"],
}

ARCHS: List[str] = ["soffritto", "autoformer", "itransformer", "patchtst"]
WINDOW_ARCHS: List[str] = ["autoformer", "itransformer", "patchtst"]
MODES: List[str] = ["plain", "teacher_history"]
MODE_SHORT = {"plain": "plain", "teacher_history": "teacher"}


def arch_hyperparams(arch: str, overrides: Dict[str, Any] = None) -> Dict[str, Any]:
    """Architecture-only hyperparameters (constructor kwargs) with overrides applied."""
    ov = {k: v for k, v in (overrides or {}).items() if v is not None}
    base = {k: ARCH_DEFAULTS[arch][k] for k in ARCH_HPARAM_KEYS[arch] if k in ARCH_DEFAULTS[arch]}
    unknown = [k for k in ov if k not in base]
    if unknown:
        raise ValueError(f"Unknown {arch} hyperparameter(s): {unknown}. "
                         f"Allowed: {sorted(base)}")
    base.update({k: ov[k] for k in ov})
    return base


def default_run_id(arch: str, n_features: int, mode: str, seed: int, prefix: str = "mh") -> str:
    return f"{prefix}_{arch}_{int(n_features)}f_{MODE_SHORT[mode]}_s{int(seed)}"


def suite_run_id(arch: str, n_features: int, mode: str, seed: int) -> str:
    """Canonical run ids of the 42-run suite (14 conditions x 3 seeds)."""
    return default_run_id(arch, n_features, mode, seed, prefix="mh")


def suite_conditions() -> List[Dict[str, Any]]:
    """The 14 conditions: Soffritto 2 (9f/10f, plain only) + 3 arches x 4 (9f/10f x plain/teacher)."""
    conds: List[Dict[str, Any]] = []
    for nf in (9, 10):
        conds.append({"arch": "soffritto", "n_features": nf, "mode": "plain"})
    for arch in ("autoformer", "itransformer", "patchtst"):
        for nf in (9, 10):
            for mode in ("plain", "teacher_history"):
                conds.append({"arch": arch, "n_features": nf, "mode": mode})
    return conds
