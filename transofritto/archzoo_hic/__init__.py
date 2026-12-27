"""archzoo_hic — teacher-stacked residual corrector (Option 1) + ensembling / EMA / SWA /
5-fold chromosome CV (Option 2) for the Transofritto Hi-C project.

Self-contained additions on top of the existing honest harness (``hic_hybrid`` /
``multiarch_hic`` are imported, never modified):

* ``stack_model.py``  — residual corrector network over frozen teacher log-probs + features
* ``stack_data.py``   — full-chromosome arrays, frozen teacher log-prob cache, halo segments
* ``stack_train.py``  — training / evaluation of the stacked residual corrector (honest)
* ``tune_stack.py``   — Optuna HPO on val chr6 only (no test split built)
* ``ensemble_offline.py`` — offline probability / log-prob ensembling of saved predictions
* ``train_ema_soffritto.py`` — Soffritto full-chromosome trainer + EMA / SWA weight averaging
* ``cv5_soffritto.py`` — 5-fold chromosome CV trainer + fold ensemble
* ``record.py``       — .ivmex experiment record helpers
* ``bench_stack.py``  — memory / throughput benchmark for the residual corrector

Honest protocol (identical to ``hic_hybrid`` / ``multiarch_hic``): train on chromosomes
1..22 except 6 and 9; scalers fit on the training chromosomes only; select / early-stop on
val chr6 full-chromosome KL; test chr9 is evaluated ONCE at the end of a final run with the
best-val checkpoint and never inspected during HPO or selection.  No ground-truth target
ever enters a model forward (features + frozen teacher outputs only).
"""

__all__ = ["paths"]
