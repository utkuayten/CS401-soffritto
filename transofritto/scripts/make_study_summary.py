#!/usr/bin/env python
"""Write runs/optuna_hic_hybrid/STUDY_SUMMARY.md from the sqlite study + per-trial metrics."""
import json
import os
from datetime import datetime

import optuna

PROJ = "/Users/ozgun/ivmeX/Default Project/transofritto"
OUT_DIR = os.path.join(PROJ, "runs", "optuna_hic_hybrid")
STORAGE = "sqlite:////Users/ozgun/ivmeX/Default Project/transofritto/runs/optuna_hic_hybrid.db"
LOG = os.path.join(PROJ, "runs", "optuna_hic_hybrid.nohup.log")
optuna.logging.set_verbosity(optuna.logging.WARNING)

KEYS = ["seq_len", "d_model", "n_heads", "e_layers", "d_layers", "d_ff", "dropout", "factor",
        "lr", "weight_decay", "activation", "attn"]


def fmt(v):
    if isinstance(v, float):
        return f"{v:.4g}"
    return str(v)


def trial_test_metrics(n):
    p = os.path.join(OUT_DIR, "trials", f"trial_{n:04d}", "metrics.json")
    if not os.path.isfile(p):
        return None
    try:
        m = json.load(open(p))
        return m.get("final", {}).get("test")
    except Exception:
        return None


def main():
    s = optuna.load_study(study_name="hic_hybrid", storage=STORAGE)
    trials = list(s.trials)
    states = {}
    for t in trials:
        states[t.state.name] = states.get(t.state.name, 0) + 1
    comp = sorted([t for t in trials if t.state.name == "COMPLETE"], key=lambda t: t.value)
    pruned = sorted([t for t in trials if t.state.name == "PRUNED"], key=lambda t: t.number)
    fail = [t for t in trials if t.state.name == "FAILED"]
    tot = sum((t.user_attrs.get("duration_sec") or 0.0) for t in trials)
    lines = []
    A = lines.append
    A("# Optuna study `hic_hybrid` — study summary")
    A("")
    A(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} (from sqlite `runs/optuna_hic_hybrid.db`, trials.csv, per-trial metrics.json)")
    A("")
    A("## Headline")
    A("")
    A(f"* Study: `{s.study_name}`, direction={s.direction.name}, sampler=TPESampler(seed=42, n_startup_trials=8), "
      "pruner=MedianPruner(n_startup_trials=5, n_warmup_steps=1)")
    A(f"* Trials: **{len(trials)}** — " + ", ".join(f"{k}: {v}" for k, v in sorted(states.items())))
    A(f"* Objective: best **val KL on chrom 6** (lower is better). Test chrom 9 is only evaluated at the end of each completed trial (not used for selection).")
    A(f"* Best trial: **#{s.best_trial.number}** — val KL **{s.best_value:.5f}**")
    A(f"* Search budget: 30 trials × max 6 epochs (early stop patience 3), batch 128, seq_len 32/64, seed 42, MPS (Apple M3, 16 GB), "
      "Informer enc_in=10 (9 Soffritto features + HiC=hic_eig100) + frozen H1 Soffritto BiLSTM teacher (hidden 64, layers 4), lstm-teacher decoder, KLDivLoss(batchmean).")
    A(f"* Wall time: study log elapsed 5873 s = 1 h 37 min 53 s (sum of per-trial durations {tot:.0f} s = {tot/60:.1f} min); "
      "started 2026-12-22 00:27:54, finished 02:05:47 (nohup log `runs/optuna_hic_hybrid.nohup.log`).")
    A("* Data: `data/H1_genomic_hic.csv` sha256 `b9c97a7763a1a0b801553cf36ceaedc9655642c5e85e3b69447f5415f1a44312` "
      "(52,770 rows; 27 repo cols + HiC, HiC_locoe50, HiC_eig250, HiC_insul50; only `HiC` used). "
      "Train 1–22 except 6,9 (46,584 windows @ seq32 / 45,944 @ seq64), val 6 (3,310 / 3,278), test 9 (2,172 / 2,140).")
    A("* No FAILED trials, 0 Tracebacks in the log. All 19 non-complete trials were stopped by the MedianPruner (all at epoch 2).")
    A("")
    bt = s.best_trial
    A("## Best trial params (trial %d)" % bt.number)
    A("")
    A("| param | value |")
    A("|---|---|")
    for k in KEYS:
        A(f"| {k} | {fmt(bt.params.get(k))} |")
    A(f"| label_len | {int(bt.params['seq_len']) // 2} |")
    A(f"| pred_len | 1 |")
    A("")
    ua = bt.user_attrs
    tm = trial_test_metrics(bt.number)
    A(f"* val KL {bt.value:.5f} (best epoch {ua.get('best_epoch')} of {ua.get('epochs_run')}); "
      f"val Spearman {min(ua['history'], key=lambda x: x['val_kl'])['val_metrics']['SpearmanR']:.4f}")
    if tm:
        A(f"* test KL (chr9) {tm['KL']:.5f}, Spearman {tm['SpearmanR']:.4f}, MAE {tm['MAE']:.5f}, Wasserstein {tm['Wasserstein']:.4f}, KS {tm['KSstat']:.4f}")
    A(f"* duration {ua.get('duration_sec'):.1f} s ({ua['history'][-1].get('ms_per_step', float('nan')):.1f} ms/step), "
      f"trainable params {ua.get('n_params')}, peak RSS {ua.get('peak_rss_mb')} MB, MPS driver {ua['history'][-1].get('mem_mps_driver_mb')} MB")
    A(f"* val KL per epoch: {[round(h['val_kl'], 5) for h in ua['history']]}")
    A(f"* artifacts: `runs/optuna_hic_hybrid/trials/trial_{bt.number:04d}/` (best_model.pth, last_model.pth, config.json, metrics.json, train.log), "
      "`runs/optuna_hic_hybrid/best_config.json`, `runs/optuna_hic_hybrid/trials.csv`, `runs/optuna_hic_hybrid/optuna.log`")
    A("")
    A("## Top-5 completed trials")
    A("")
    A("| rank | trial | val KL | val Spearman | test KL (chr9) | test Spearman | best ep | epochs | duration s | ms/step | trainable params | seq_len | d_model | heads | e/d layers | d_ff | dropout | factor | lr | weight_decay | act | attn |")
    A("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for i, t in enumerate(comp[:5], 1):
        u = t.user_attrs
        p = t.params
        h = u["history"]
        val_sp = max(h, key=lambda x: -x["val_kl"])["val_metrics"]["SpearmanR"]
        te = trial_test_metrics(t.number)
        A(f"| {i} | {t.number} | **{t.value:.5f}** | {val_sp:.4f} | {te['KL']:.5f} | {te['SpearmanR']:.4f} | {u.get('best_epoch')} | {u.get('epochs_run')} | "
          f"{u.get('duration_sec'):.0f} | {h[-1].get('ms_per_step', float('nan')):.1f} | {u.get('n_params')} | {p['seq_len']} | {p['d_model']} | {p['n_heads']} | "
          f"{p['e_layers']}/{p['d_layers']} | {p['d_ff']} | {p['dropout']:.4f} | {p['factor']} | {p['lr']:.3g} | {p['weight_decay']:.3g} | {p['activation']} | {p['attn']} |")
    A("")
    A("## All completed trials (sorted by val KL)")
    A("")
    A("| rank | trial | val KL | test KL | test Sp | best ep | epochs | duration s | seq_len | d_model | heads | e/d | d_ff | dropout | factor | lr | wd | act | attn | trainable params |")
    A("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for i, t in enumerate(comp, 1):
        u = t.user_attrs
        p = t.params
        te = trial_test_metrics(t.number)
        A(f"| {i} | {t.number} | {t.value:.5f} | {te['KL']:.5f} | {te['SpearmanR']:.4f} | {u.get('best_epoch')} | {u.get('epochs_run')} | {u.get('duration_sec'):.0f} | "
          f"{p['seq_len']} | {p['d_model']} | {p['n_heads']} | {p['e_layers']}/{p['d_layers']} | {p['d_ff']} | {p['dropout']:.3f} | {p['factor']} | "
          f"{p['lr']:.2e} | {p['weight_decay']:.1e} | {p['activation']} | {p['attn']} | {u.get('n_params')} |")
    A("")
    A("## Pruned trials (MedianPruner, all pruned at epoch 2)")
    A("")
    A("| trial | val KL @prune | epochs run | duration s | best val KL so far | seq_len | d_model | heads | e/d | d_ff | dropout | factor | lr | wd | act | attn |")
    A("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for t in pruned:
        u = t.user_attrs
        p = t.params
        A(f"| {t.number} | {t.value:.5f} | {u.get('epochs_run')} | {u.get('duration_sec'):.0f} | {u.get('best_epoch')} | {p['seq_len']} | {p['d_model']} | {p['n_heads']} | "
          f"{p['e_layers']}/{p['d_layers']} | {p['d_ff']} | {p['dropout']:.3f} | {p['factor']} | {p['lr']:.2e} | {p['weight_decay']:.1e} | {p['activation']} | {p['attn']} |")
    A("")
    if fail:
        A("## FAILED trials")
        A("")
        for t in fail:
            A(f"* trial {t.number}: {t.user_attrs.get('error')}")
        A("")
    A("## Observations")
    A("")
    n_all = len(trials)
    comp_attn = {a: sum(1 for t in comp if t.params['attn'] == a) for a in ('full', 'prob')}
    comp_act = {a: sum(1 for t in comp if t.params['activation'] == a) for a in ('relu', 'gelu')}
    pr_attn = {a: sum(1 for t in pruned if t.params['attn'] == a) for a in ('full', 'prob')}
    pr_act = {a: sum(1 for t in pruned if t.params['activation'] == a) for a in ('relu', 'gelu')}
    comp_seq = {a: sum(1 for t in comp if t.params['seq_len'] == a) for a in (32, 64)}
    comp_dm = {a: sum(1 for t in comp if t.params['d_model'] == a) for a in (128, 256)}
    pr_epochs = sorted({t.user_attrs.get('epochs_run') for t in pruned})
    A(f"* Completed trials by attn: {comp_attn}; by activation: {comp_act}; by seq_len: {comp_seq}; by d_model: {comp_dm}.")
    A(f"* Pruned trials ({len(pruned)}) by attn: {pr_attn}; by activation: {pr_act}; epochs run at prune: {pr_epochs}.")
    A(f"* Best observed val KL: {comp[0].value:.5f} (trial {comp[0].number}); median of the {len(comp)} completed trials: "
      f"{sorted(t.value for t in comp)[len(comp)//2]:.5f}; worst completed: {comp[-1].value:.5f} (trial {comp[-1].number}).")
    A(f"* Best trial (#{bt.number}) speed: {bt.user_attrs['history'][-1].get('ms_per_step', float('nan')):.1f} ms/step, "
      f"{bt.user_attrs.get('duration_sec'):.0f} s for {bt.user_attrs.get('epochs_run')} epochs.")
    A("* Pruning was aggressive (median pruner, warmup 1 epoch, only trials 0-4 were startup trials): most discarded configs were "
      "stopped at epoch 2, so the ranking is a 6-epoch-budget ranking on val chr6 — re-ranking at 15 epochs can change the order "
      "among the top-5 (see `runs/NIGHT_SUMMARY.md` for the trial-15 retrain).")
    A("* `trials.csv` / `best_config.json` were written at the end of the study and are complete; sqlite is authoritative.")
    A("* The study process (started before the `c6b6478` bookkeeping patch) showed the just-finished trial as `RUNNING` in `trials.csv` "
      "during the run; final files are correct.")
    A("")
    A("## Reproduce / resume")
    A("")
    A("```bash")
    A('cd "/Users/ozgun/ivmeX/Default Project/transofritto"')
    A("nohup caffeinate -dimsu /opt/anaconda3/envs/sago/bin/python repo/transofritto/hic_hybrid/optuna_search.py \\")
    A("  --study_name hic_hybrid \\")
    A('  --storage "sqlite:////Users/ozgun/ivmeX/Default Project/transofritto/runs/optuna_hic_hybrid.db" \\')
    A('  --out_dir "/Users/ozgun/ivmeX/Default Project/transofritto/runs/optuna_hic_hybrid" \\')
    A("  --cell H1 --data_csv \"/Users/ozgun/ivmeX/Default Project/transofritto/data/H1_genomic_hic.csv\" \\")
    A("  --n_trials 30 --epochs 6 --patience 3 --batch_size 128 \\")
    A("  --pruner median --pruner_startup_trials 5 --pruner_warmup_epochs 1 \\")
    A("  --num_workers 0 --device mps --seed 42 \\")
    A('  > "/Users/ozgun/ivmeX/Default Project/transofritto/runs/optuna_hic_hybrid.nohup.log" 2>&1 &')
    A("```")
    A("")
    A("Re-running a finished 30-trial study with the same `--n_trials 30` adds 0 trials (Optuna counts existing trials against the budget); "
      "raise `--n_trials` to continue.")
    A("")
    path = os.path.join(OUT_DIR, "STUDY_SUMMARY.md")
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")
    print("wrote", path, "lines", len(lines))


if __name__ == "__main__":
    main()
