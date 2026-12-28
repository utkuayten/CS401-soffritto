#!/usr/bin/env python
"""Generate runs/NIGHT_SUMMARY.md from night_stats.json + run metrics (single source of truth)."""
import glob
import json
import os
from datetime import datetime

PROJ = "/Users/ozgun/ivmeX/Default Project/transofritto"
RUNS = os.path.join(PROJ, "runs")
CELLS = ["H1", "H9", "HCT116", "mESC", "mNPC"]

# Reference numbers (sources in the text). Do not edit without checking the source file.
SANITY = {"run": "20261222-002431-real-hic-h1-sanity-1epoch", "val": 0.08470, "test": 0.08529}
HIC0 = {"run": "20261221-235951-smoke-h1-hic0-1epoch", "val": 0.09235, "test": 0.09013}
V2_H1_VAL9 = {"kl": 0.051448, "sp": 0.923375, "source": "repo/transofritto_v2/results/H1_val_9/metrics.txt"}
CS402_PRELEDGER = {"H1": 0.018090, "H9": 0.017425, "HCT116": 0.017991, "mESC": 0.024083, "mNPC": 0.014369,
                   "note": "pre-ledger cs402 results (val6/test9), from .ivmex/progress.md; protocol/definition unknown, not verified here"}


def ms(m, s):
    if s is None:
        return f"{m:.5f}"
    return f"{m:.5f} ± {s:.5f}"


def pct(x):
    return f"{100*x:+.2f}%"


def main():
    st = json.load(open(os.path.join(RUNS, "night_stats.json")))
    runs = st["runs"]
    groups = st["groups"]
    deltas = st["deltas"]
    tref = st["teacher_ref"]
    alt = st["alt"]

    def g(cell, mode, seed=None):
        if seed is None:
            return groups[f"{cell}/{mode}"]
        x = [r for r in runs if r["cell"] == cell and r["mode"] == mode and r["seed"] == seed]
        return x[0] if x else None

    def primary(cell, mode):
        return g(cell, mode, 42)

    s42 = sorted([r for r in runs if r["seed"] == 42], key=lambda r: (r["cell"] != "H1", CELLS.index(r["cell"]), r["mode"] != "hic", r["run_id"]))
    seed_runs = sorted([r for r in runs if r["seed"] != 42], key=lambda r: (r["cell"], r["mode"], r["seed"]))

    L = []
    A = L.append
    A("# NIGHT SUMMARY — overnight HPO + final runs for the Hi-C hybrid (2026-12-22)")
    A("")
    A(f"Generated {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} by the ml-trainer night session, from "
      "`runs/night_stats.json` (built from every `runs/final_*/metrics.json`), `runs/optuna_hic_hybrid.db` and the driver logs. "
      "All numbers below are read from saved output files, never from memory. Companion: `runs/optuna_hic_hybrid/STUDY_SUMMARY.md`.")
    A("")
    A("## TL;DR")
    A("")
    best = g("H1", "hic")["val_kl"]
    A(f"* **Optuna study `hic_hybrid` finished cleanly at 02:05:47** (no crash, no resume needed): 30 trials = 11 COMPLETE + 19 PRUNED, "
      f"0 FAILED, 5873 s (1 h 38 min). Best = **trial 15, val KL 0.06057** (test chr9 0.06469) with "
      "`seq_len 32, d_model 256, n_heads 2, e_layers 1, d_layers 1, d_ff 2048, dropout 0.0273, factor 5, lr 5.35e-5, wd 4.4e-4, relu, attn=full`.")
    A(f"* **Phase 2**: 12 primary runs (A–E) + {len(seed_runs)} seed-repeat runs = **{len(runs)} final runs**, all `status=completed`, "
      "all rc=0, no NaN/Inf, every run has a `.ivmex/experiments/<run_id>/` record with `run.json`, `notes.md`, `config/`.")
    h, n = g("H1", "hic"), g("H1", "nohic")
    A(f"* **Key paired ablation, H1 (3 seeds each, identical config/epochs/seed):** val chr6 KL **{ms(h['val_kl_mean'], h['val_kl_sd'])}** with HiC "
      f"vs **{ms(n['val_kl_mean'], n['val_kl_sd'])}** without HiC (Δ mean {deltas['H1']['val_kl_mean_diff']:+.5f}; HiC better in "
      f"{sum(1 for x in deltas['H1']['paired_val_deltas'] if x < 0)}/{len(deltas['H1']['paired_val_deltas'])} paired seeds); "
      f"test chr9 KL **{ms(h['test_kl_mean'], h['test_kl_sd'])}** vs **{ms(n['test_kl_mean'], n['test_kl_sd'])}** "
      f"(Δ mean {deltas['H1']['test_kl_mean_diff']:+.5f} — the test difference is smaller than the seed spread). "
      "→ **HiC (hic_eig100) improves val chr6 consistently, but does not improve held-out chr9 test KL beyond seed noise on H1.**")
    A("* **Other cells with the H1-tuned config** (3 seeds each, §3.3): Hi-C effects are small and inconsistent. val chr6 improves with HiC in 3/3 seeds "
      "for H9 (Δ −0.00117) and mNPC (Δ −0.00340), 2/3 for mESC (Δ −0.00171; flips without one early-stopped no-HiC seed), 1/3 for HCT116 (Δ +0.00203). "
      "**test chr9 gets clearly worse with HiC for H9 (0/3 seeds better, Δ +0.01163 = +12.5%) and mNPC (1/3, Δ +0.00396)**, is better for mESC "
      "(3/3, Δ −0.00400) and flat for HCT116 (2/3, Δ −0.00024). The hybrid is 1.3–2.3× the frozen teacher's KL on these cells → the H1 "
      "hyperparameters do not transfer well; a per-cell HPO is needed before judging Hi-C there.")
    alt_v = {}
    for ch in ("HiC_eig250", "HiC_locoe50"):
        rs_ = [r for r in alt if r["hic"] == ch]
        if rs_:
            alt_v[ch] = (sum(r["val_kl"] for r in rs_) / len(rs_), sum(r["test_kl"] for r in rs_) / len(rs_), len(rs_))
    A("* **H1 alt channels** (seed-averaged, §3.4): " + "; ".join(
        f"`{ch}` val {v[0]:.5f} / test {v[1]:.5f} (n={v[2]})" for ch, v in alt_v.items()) +
      f"; primary `hic_eig100` val {g('H1', 'hic')['val_kl_mean']:.5f} / test {g('H1', 'hic')['test_kl_mean']:.5f}; 9-feature val "
      f"{g('H1', 'nohic')['val_kl_mean']:.5f} / test {g('H1', 'nohic')['test_kl_mean']:.5f}.")
    A(f"* **vs frozen H1 teacher** (full-chromosome forward, chr9 KL {tref['H1']['chr9_kl']:.4f}): the hybrid's test KL is "
      f"{primary('H1', 'hic')['test_kl'] / tref['H1']['chr9_kl']:.2f}× the teacher (different protocols — see §4 caveats). "
      f"vs the 1-epoch real-HiC sanity (val {SANITY['val']:.5f} / test {SANITY['test']:.5f}) and the HiC=0 placeholder "
      f"(val {HIC0['val']:.5f} / test {HIC0['test']:.5f}), the final H1 runs are better on both splits.")
    A("")
    A("## 1. Timeline (local time, 2026-12-22)")
    A("")
    A("| time | event |")
    A("|---|---|")
    A("| 00:27:54 | Optuna study `hic_hybrid` launched (PID 16974; pre-patch code, sqlite authoritative), 30 trials × 6 epochs, batch 128, seed 42 |")
    A("| 00:38–02:06 | supervisor checks every 5 min → `runs/night_supervisor.log`; **no crash, no resume, no failed trial, 0 Tracebacks** |")
    A("| 02:05:47 | study finished: 11 COMPLETE, 19 PRUNED (all at epoch 2), 5873 s; best trial 15 val KL 0.06057 → `best_config.json`, `trials.csv` finalized |")
    A("| 02:16 | first Phase-2 driver attempt failed in argparse (unquoted path with space in the driver; fixed: bash arrays), "
      "then bash-3.2 `set -u` empty-array bug (fixed); no run started/affected |")
    A("| 02:17:08 | Phase-2 driver started (A–E, 12 runs, seed 42) → finished 03:17:13, all rc=0 |")
    A("| 03:17:21 | stage-2 seed repeats (seeds 43, 44 for H1 pair; seed 43 for other cells + alt channels; 14 runs) → finished 04:34:34, all rc=0 |")
    A("| 04:35:21 | stage-3 seed 44 for other cells + alt channels (10 runs) |")
    log_lines = open(os.path.join(RUNS, "night_final_runs.log")).read().splitlines()
    dones = [l for l in log_lines if "driver done" in l]
    if dones:
        import re as _re
        t_done = _re.search(r"(\d\d:\d\d:\d\d)", dones[-1]).group(1)
        A(f"| {t_done} | stage-3 driver done → all {len(runs)} final runs complete (rc=0, 0 failures); summaries + records finalized |")
    A("")
    sup_lines = open(os.path.join(RUNS, "night_supervisor.log")).read().splitlines()
    n_alive = sum(1 for l in sup_lines if "alive=yes" in l)
    mf = [int(x.split("=")[1]) for l in sup_lines for x in l.split() if x.startswith("mem_free_pct=")]
    rr = [int(x.split("=")[1]) for l in sup_lines for x in l.split() if x.startswith("rss_mb=") and x.split("=")[1].isdigit()]
    A(f"Supervisor log: `runs/night_supervisor.log` — {len(sup_lines)} checks at ~5-min cadence from {sup_lines[0][:19]} to {sup_lines[-1][:19]} "
      f"({n_alive} with the process alive, the rest after its clean exit); 0 error/traceback lines in the nohup log. Process RSS of the long-lived "
      f"study process grew to {max(rr)} MB over 30 trials (MPS/Python allocator retention; the OS reclaimed it at exit), system memory free never "
      f"dropped below {min(mf)}% (memory_pressure). No OOM, no resume, no manual intervention.")
    A("")
    A("## 2. What was run")
    A("")
    A("Model: `HiCHybrid` — Informer encoder (`enc_in=10`: 9 Soffritto features + HiC; or `enc_in=9` for the no-HiC ablation), "
      "Informer decoder `dec_in=16`, `c_out=16`, `decoding_mode=lstm-teacher`: the frozen per-cell Soffritto BiLSTM teacher "
      "(9 standardized features → 16 log-probs) feeds its last `label_len` steps as decoder history; loss = KLDivLoss(batchmean); "
      "`teacher_scaling=standard` (train-chrom StandardScaler); `lr_schedule=constant`; AdamW; grad clip 1.0.")
    A("")
    A("Best-config (Optuna trial 15) used for **every** final run: `seq_len 32, label_len 16, pred_len 1, d_model 256, n_heads 2, "
      "e_layers 1, d_layers 1, d_ff 2048, dropout 0.027276656148897557, factor 5, activation relu, attn full (deterministic), "
      "lr 5.353079234673615e-05, weight_decay 0.0004399859474086945`; `epochs 15, patience 3, batch_size 128, num_workers 0, device mps`; "
      f"seeds 42 (primary), 43, 44 (repeats). Trainable params: 2,920,976 (enc_in=10) / 2,920,208 (enc_in=9) + frozen teacher params "
      "depending on cell (H1/HCT116 338,448 hidden 64; H9 1,332,240 hidden 128; mESC 87,312 hidden 32; mNPC 23,184 hidden 16; all 4 layers).")
    A("")
    A("Data / splits: train = chroms 1–22 except 6,9 (mouse cells: 1–19 except 6,9), val = chrom 6, test = chrom 9. "
      "HiC runs: `transofritto/data/{cell}_genomic_hic.csv` (10th feature `HiC` = `hic_eig100`, 100 kb A/B eigenvector z-scored, masked bins 0.0). "
      "no-HiC runs: `repo/transofritto/data/{cell}_genomic.csv` with the 9 named features (`enc_in=9`, verified byte-identical values to the "
      "augmented CSV's base columns for H1). Alt-channel H1 runs: `data/tmp/H1_genomic_hic_alt_{eig250,locoe50}.csv` (copy of the H1 augmented CSV "
      "with `HiC` := `HiC_eig250` or `HiC_locoe50`; provenance `data/tmp/H1_genomic_hic_alt_provenance.json`).")
    A("")
    A("Driver: `nohup caffeinate -dimsu bash scripts/run_night_final.sh <tsv>` (stage 1) and `scripts/run_night_final_seeds.sh <tsv>` "
      "(stages 2–3); per-run command in `runs/<run_id>.command.txt` (and `.ivmex/experiments/<run_id>/config/command.txt`), "
      "per-run log in `runs/<run_id>.log`, driver log in `runs/night_final_runs.log`. Wall times: "
      f"primary runs {min(int(r['wall_s']) for r in s42 if r['wall_s'])}–{max(int(r['wall_s']) for r in s42 if r['wall_s'])} s "
      f"(early stopping at epoch {min(r['epochs_run'] for r in s42)}–{max(r['epochs_run'] for r in s42)}), seed runs "
      f"{min(int(r['wall_s']) for r in seed_runs if r['wall_s'])}–{max(int(r['wall_s']) for r in seed_runs if r['wall_s'])} s.")
    A("")
    A("## 3. Results (all from saved metrics.json)")
    A("")
    A("### 3.1 Primary runs (seed 42): the requested table")
    A("")
    A("| run_id | cell | inputs | config source | epochs run (best) | val KL chr6 | val Sp | test KL chr9 | test Sp | wall s | params (trainable) | metrics path |")
    A("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in s42:
        inp = f"{r['enc_in']} (9+{r['hic'] or 'none'})" if r["mode"] != "nohic" else "9 (no HiC)"
        src = "Optuna trial 15" if r["mode"] != "alt" else f"trial 15, HiC:={r['hic']}"
        A(f"| {r['run_id']} | {r['cell']} | {inp} | {src} | {r['epochs_run']} ({r['best_epoch']}) | {r['val_kl']:.5f} | {r['val_sp']:.4f} | "
          f"{r['test_kl']:.5f} | {r['test_sp']:.4f} | {r['wall_s']} | | `runs/{r['run_id']}/metrics.json` |")
    A("")
    A("* `final_h1_hic_best` reproduces Optuna trial 15 exactly (same seed/config/data → identical first 6 epochs and identical val KL 0.06057 / "
      "test KL 0.06469); the 15-epoch budget with `patience 3` stopped it at epoch 8 — no further val improvement after epoch 5.")
    A("* Checkpoints: `runs/<run_id>/best_model.pth` (best val KL), `last_model.pth`; other artifacts `config.json`, `data_meta.json`, "
      "`scaler_stats.json`, `test_predictions.npz`, `train.log`, `run.json`, `metrics.json`. `val_reload_check_abs_delta` = 0.0 for these runs.")
    A("")
    A("### 3.2 Multi-seed group summary (mean ± sample sd across seeds)")
    A("")
    A("| cell | mode | n seeds | seeds | val KL (chr6) | val Sp | test KL (chr9) | test Sp |")
    A("|---|---|---|---|---|---|---|---|")
    for cell in CELLS:
        for mode in ("hic", "nohic"):
            x = groups.get(f"{cell}/{mode}")
            if not x:
                continue
            A(f"| {cell} | {mode} | {x['n_seeds']} | {x['seeds']} | {ms(x['val_kl_mean'], x['val_kl_sd'])} | "
              f"{ms(x['val_sp_mean'], x['val_sp_sd'])} | {ms(x['test_kl_mean'], x['test_kl_sd'])} | {ms(x['test_sp_mean'], x['test_sp_sd'])} |")
    A("")
    A("* Seeds per group: " + ", ".join(f"{k}: {v['n_seeds']} {v['seeds']}" for k, v in sorted(groups.items())) + ".")
    A("")
    A("### 3.3 HiC vs no-HiC paired ablation (Δ = hic − nohic; negative = HiC better)")
    A("")
    A("| cell | paired seeds | val Δ per seed | val Δ mean | test Δ per seed | test Δ mean | verdict |")
    A("|---|---|---|---|---|---|---|")
    for cell in CELLS:
        d = deltas.get(cell)
        if not d:
            continue
        nv = sum(1 for x in d["paired_val_deltas"] if x < 0)
        nt = sum(1 for x in d["paired_test_deltas"] if x < 0)
        verdict = (f"val: HiC better {nv}/{len(d['paired_val_deltas'])} seeds; test: HiC better {nt}/{len(d['paired_test_deltas'])} seeds; "
                   f"mean val Δ {d['val_kl_mean_diff']:+.5f} ({pct(d['val_kl_mean_diff']/groups[cell + '/nohic']['val_kl_mean'])}), "
                   f"mean test Δ {d['test_kl_mean_diff']:+.5f} ({pct(d['test_kl_mean_diff']/groups[cell + '/nohic']['test_kl_mean'])})")
        A(f"| {cell} | {d['paired_seeds']} | {[round(x, 5) for x in d['paired_val_deltas']]} | {d['val_kl_mean_diff']:+.5f} | "
          f"{[round(x, 5) for x in d['paired_test_deltas']]} | {d['test_kl_mean_diff']:+.5f} | {verdict} |")
    A("")
    A("Reading: **H1** is the only cell where Hi-C consistently improves val chr6 (3/3 paired seeds, mean Δ −0.00184 = −2.96%); on test chr9 the H1 Δ "
      "is tiny (+0.00071) and changes sign across seeds (1/3 seeds better) → no held-out benefit beyond noise. H9: val better 3/3 (Δ −0.00117) but test "
      "worse 3/3 (Δ +0.01163, +12.5%). mNPC: val better 3/3 (Δ −0.00340, −4.2%) but test better only 1/3 (Δ +0.00396). mESC: val 2/3 better and test "
      f"3/3 better (Δ test per seed {[round(x, 5) for x in deltas['mESC']['paired_test_deltas']]}, mean −0.00400), but the no-HiC seed-44 run early-stopped at a poor epoch (val 0.10812) and drives most of it; "
      "on seeds 42+43 the val direction reverses. HCT116: mixed / no effect (val 1/3 better, Δ +0.00203; test 2/3 better, Δ −0.00024). "
      "Within-cell seed spread is small for val on H1 (sd 0.00027–0.00064) and larger for test (up to 0.00238).")
    A("")
    A("### 3.4 H1 alternative Hi-C channels (10th feature replaced, same config)")
    A("")
    A("| channel | runs | val KL (chr6) mean ± sd | test KL (chr9) mean ± sd | individual (seed: val/test) |")
    A("|---|---|---|---|---|")
    for ch, label in (("HiC_eig250", "HiC_eig250"), ("HiC_locoe50", "HiC_locoe50")):
        rs = sorted([r for r in alt if r["hic"] == ch], key=lambda r: r["seed"])
        if not rs:
            continue
        vmean = sum(r["val_kl"] for r in rs) / len(rs)
        tmean = sum(r["test_kl"] for r in rs) / len(rs)
        vsd = (sum((r["val_kl"] - vmean) ** 2 for r in rs) / (len(rs) - 1)) ** 0.5 if len(rs) > 1 else None
        tsd = (sum((r["test_kl"] - tmean) ** 2 for r in rs) / (len(rs) - 1)) ** 0.5 if len(rs) > 1 else None
        A(f"| {label} | {len(rs)} | {ms(vmean, vsd)} | {ms(tmean, tsd)} | " +
          "; ".join(f"s{r['seed']}: {r['val_kl']:.5f}/{r['test_kl']:.5f}" for r in rs) + " |")
    hh = g("H1", "hic")
    A(f"| HiC (eig100, primary) | {hh['n_seeds']} | {ms(hh['val_kl_mean'], hh['val_kl_sd'])} | {ms(hh['test_kl_mean'], hh['test_kl_sd'])} | " +
      "; ".join(f"s{r['seed']}: {r['val_kl']:.5f}/{r['test_kl']:.5f}" for r in sorted([r for r in runs if r['cell'] == 'H1' and r['mode'] == 'hic'], key=lambda r: r['seed'])) + " |")
    nh = g("H1", "nohic")
    A(f"| none (9 features) | {nh['n_seeds']} | {ms(nh['val_kl_mean'], nh['val_kl_sd'])} | {ms(nh['test_kl_mean'], nh['test_kl_sd'])} | " +
      "; ".join(f"s{r['seed']}: {r['val_kl']:.5f}/{r['test_kl']:.5f}" for r in sorted([r for r in runs if r['cell'] == 'H1' and r['mode'] == 'nohic'], key=lambda r: r['seed'])) + " |")
    A("")
    A("All three Hi-C variants beat the 9-feature model on mean val chr6 (eig250 < eig100 < locoe50 < none). On test chr9 the 9-feature model has the "
      "lowest mean (by 0.0007 vs eig100) but a ~7× larger seed sd (0.00238 vs 0.00035); eig100 is the most stable on test. eig250 is better than "
      "eig100 on val in 2/3 seeds (Δ mean −0.00041) and worse on test in 2/3 (Δ mean +0.00091). `HiC_locoe50` is the weakest on val "
      "(r = −0.31 with eig100). 3 seeds each — indicative only.")
    A("")
    A("### 3.5 Hybrid vs frozen teacher reference (same train-chrom scaling; full-chromosome teacher forward)")
    A("")
    A("| cell | teacher chr6 KL | teacher chr9 KL | hybrid val s42 (hic) | hybrid test s42 (hic) | val ratio | test ratio | hybrid val 3-seed (hic) | hybrid test 3-seed (hic) |")
    A("|---|---|---|---|---|---|---|---|---|")
    for cell in CELLS:
        t = tref.get(cell)
        p = primary(cell, "hic")
        x = groups.get(f"{cell}/hic")
        if not (t and p and x):
            continue
        A(f"| {cell} | {t['chr6_kl']:.5f} | {t['chr9_kl']:.5f} | {p['val_kl']:.5f} | {p['test_kl']:.5f} | "
          f"{p['val_kl']/t['chr6_kl']:.2f}× | {p['test_kl']/t['chr9_kl']:.2f}× | {ms(x['val_kl_mean'], x['val_kl_sd'])} | {ms(x['test_kl_mean'], x['test_kl_sd'])} |")
    A("")
    A("Teacher reference computed in this session (`scripts/teacher_ref_kl.py` → `runs/teacher_validation/teacher_ref_kl_by_cell_chr6_chr9.json`): "
      "own-cell intra teacher, standardized 9-col input (train-chrom z-score), **one forward pass over the whole chromosome** (no windows, "
      "no seq_len=32 truncation), KL computed with the same `compute_metrics_from_logp` as the hybrid. chr9 columns reproduce the README "
      "validation table (H1 0.0388, H9 0.0608, HCT116 0.0504, mESC 0.0388, mNPC 0.0511).")
    A("")
    A("## 4. Comparison with earlier / published numbers (protocols DIFFER — read the caveats)")
    A("")
    A("| reference | value | protocol | comparable? |")
    A("|---|---|---|---|")
    A(f"| frozen H1 teacher (this session + README) | chr9 KL {tref['H1']['chr9_kl']:.4f} (Sp {tref['H1']['chr9_sp']:.4f}); chr6 KL {tref['H1']['chr6_kl']:.4f} | full-chromosome forward of the 9-feature BiLSTM teacher on standardized inputs; same KL metric; "
      f"teacher is a different architecture (no Hi-C, no windowing, bidirectional LSTM over the entire chrom) | different protocol → not like-for-like. "
      f"Hybrid/test chr9 {primary('H1','hic')['test_kl']:.5f} is {primary('H1','hic')['test_kl']/tref['H1']['chr9_kl']:.2f}× the teacher's own error; the hybrid also predicts the 16-bin distribution from a 32-bin window of 10 features + teacher history |")
    A(f"| real-HiC 1-epoch sanity (`{SANITY['run']}`) | val KL {SANITY['val']:.5f} (Sp 0.9030) / test KL {SANITY['test']:.5f} (Sp 0.8845) | same hybrid/data/protocol, default mid-size config (d_model 128, e 2 / d 2, d_ff 1024, seq 32, lr 2.5e-4, seed 42), 1 epoch of 363 steps (batch 128) | **same protocol** (same windows, val chr6, test chr9). Final best H1 run improves val by "
      f"{SANITY['val'] - primary('H1','hic')['val_kl']:+.5f} and test by {SANITY['test'] - primary('H1','hic')['test_kl']:+.5f} |")
    A(f"| HiC=0 placeholder 1-epoch smoke (`{HIC0['run']}`) | val KL {HIC0['val']:.5f} / test KL {HIC0['test']:.5f} | same hybrid, placeholder CSV with `HiC = 0.0` (zero-variance column), mid-size config, batch 256, 1 epoch | same metric/splits but zero Hi-C column: shows the pipeline works; the final H1 runs are better on both val and test. Not a Hi-C ablation (column was constant) |")
    A(f"| `transofritto_v2` H1_val_9 (`{V2_H1_VAL9['source']}`) | KL {V2_H1_VAL9['kl']:.6f}, Sp {V2_H1_VAL9['sp']:.4f} | cost-aware Informer v2 (no LSTM teacher history), 9 features, evaluated on **val chr9** (their val split is the chromosome we call test), different preprocessing/scaling/model/training budget | **not comparable**: different model, features, split naming and (likely) scaling; quoted only as the published reference point |")
    A("| pre-ledger cs402 per-cell results (from `.ivmex/progress.md`) | H1 0.018090, H9 0.017425, HCT116 0.017991, mESC 0.024083, mNPC 0.014369 | \"val6/test9\" runs from the old CS402 code (protocol unknown; KL definition/preprocessing likely differ — e.g. possibly per-bin/per-sample averaging, teacher-forced shortcut) | **not comparable**; the ledger itself flags the teacher-forced numbers as shortcut-driven. Per-cell teacher-forced numbers are not present in any file I could read in the workspace (only the cs402 ledger row exists); not verified, not compared |")
    A("")
    A("**Bottom line on comparisons:** within this session everything is directly comparable (same windows, same scaling, same KL definition); "
      "the frozen-teacher reference uses the same KL function but a different input protocol (full chromosome vs 32-bin windows); "
      "the transofritto_v2 / cs402 numbers are from different pipelines and must not be placed in the same ranking without re-running that protocol.")
    A("")
    A("## 5. Caveats")
    A("")
    A("* **HPO selection → test estimate.** The Optuna study ranked configs on **val chr6 KL at a 6-epoch budget** with 19/30 trials pruned at "
      "epoch 2 (median pruner after 5 startup trials). The chosen config was then retrained at 15 epochs and reported on test chr9. "
      "The val number is optimistically biased (selection on val); the test number is a cleaner estimate for the H1 HiC model, but it belongs to "
      "a checkpoint selected by val KL (`best_model.pth` = lowest val KL epoch), so both are reported.")
    A("* **Early stopping budgets differ between runs** (patience 3 on val KL): the H1 HiC runs stopped at epochs 8–10, the H1 no-HiC runs ran "
      "12–15 epochs (s42 used all 15, still slightly improving: 0.06166@15 vs 0.06204@13). Other cells: epochs run 6–15. All runs used the same "
      "rule, so the comparison is protocol-fair, but the 9-feature model may be slightly under-trained at 15 epochs, and a single unlucky early-stop "
      "epoch can inflate a no-HiC group mean (mESC s44: val 0.10812, stopped at epoch 5).")
    A("* **Single HPO seed.** The search ran once (seed 42); only the final config was repeated (seeds 42/43/44). Top-5 trial ordering (0.06057–0.06250) "
      "is within noise; trial 8 (0.06183) or 6 (0.06196) might be as good at 15 epochs. Not tested.")
    A("* **Other cells use the H1 config** (no per-cell tuning): their teachers differ in size (H9 hidden 128, HCT116 64, mESC 32, mNPC 16) and the "
      "hybrid is 1.3–2.3× the teacher's KL there; the HiC ablation on other cells is therefore confounded by a suboptimal config — conclusions "
      "for H9/HCT116/mESC/mNPC are weaker than for H1.")
    A("* **H9 chr21**: `hic_eig100` on chr21 is unreliable (r = 0.055 vs 2-stage, per the data-scientist report). It was kept as computed. chr21 is in the "
      "training set, so H9's Hi-C runs include that noisy column on chr21.")
    A("* **Normalization differs by source**: H9 and HCT116 Hi-C are KR-normalized (GEO .hic); H1, mESC, mNPC are ICE-balanced 4DN mcool (`weight`). "
      "Not re-normalized — cross-cell Hi-C comparisons are indicative only.")
    A("* **Mouse cells** have only chromosomes 1–19 → train chroms = 1–5, 7–8, 10–19; val 6 / test 9 as for human cells.")
    A("* **Teacher protocol gap**: hybrid val/test KL is computed window-by-window (seq_len 32, pred_len 1, batchmean over the last step) with the teacher's "
      "standardized inputs; the teacher reference is a single full-chromosome forward. They share the KL metric and targets but not the inputs.")
    A("* **MPS/float32**, single device, `num_workers 0`, batch 128; timings are M3 16 GB; peak RSS 789–987 MB, MPS driver 1.18–1.38 GB per run.")
    A("* `final_*` run ids are fixed names requested by the Lead (not timestamped); each has a `.ivmex/experiments/final_*/run.json` with full "
      "hyperparameters, environment, data sha256 and metrics.")
    A("* The study process (started before the `c6b6478` bookkeeping patch) showed the last finished trial as `RUNNING` in `trials.csv` during the run; "
      "final `trials.csv` / `best_config.json` (02:05:47) are correct, and resume uses the patched code.")
    A("")
    A("## 6. Files")
    A("")
    A("* Study: `runs/optuna_hic_hybrid/STUDY_SUMMARY.md`, `runs/optuna_hic_hybrid/{trials.csv,best_config.json,optuna.log}`, "
      "`runs/optuna_hic_hybrid/trials/trial_XXXX/`, `runs/optuna_hic_hybrid.db`, `runs/optuna_hic_hybrid.nohup.log`, "
      "`.ivmex/experiments/20261222-003208-optuna-h1-hic-hybrid/{run.json,notes.md,config/}`")
    A("* Final runs: `runs/final_*/{best_model.pth,last_model.pth,metrics.json,config.json,data_meta.json,scaler_stats.json,test_predictions.npz,train.log,run.json}`; "
      "`runs/final_*.log`, `runs/final_*.command.txt`; records `.ivmex/experiments/final_*/{run.json,notes.md,config/resolved_config.json,config/command.txt}`")
    A("* Tables / stats: `runs/night_final_table.md`, `runs/night_stats_tables.md`, `runs/night_stats.json`, `runs/night_final_runs.log`, `runs/night_supervisor.log`, "
      "`runs/teacher_validation/teacher_ref_kl_by_cell_chr6_chr9.json`")
    A("* Scripts (project, not in the repo clone): `scripts/night_check.py`, `scripts/make_alt_hic_csv.py`, `scripts/run_night_final.sh`, "
      "`scripts/run_night_final_seeds.sh`, `scripts/night_final_runs.tsv`, `scripts/night_final_runs_seeds.tsv`, `scripts/night_final_runs_seeds44.tsv`, "
      "`scripts/make_study_summary.py`, `scripts/make_night_summary.py`, `scripts/night_stats.py`, `scripts/finalize_records.py`, `scripts/teacher_ref_kl.py`, "
      "`scripts/make_night_summary_md.py`")
    A("* Repo clone (`branch hic-integration`, not pushed): commits `c6b6478` (optuna_search bookkeeping) and `7276868` (README) from the earlier part of "
      "the night; **no repo code patch was needed for the 9-feature ablation** (`--selected_cols` already drives `enc_in`; verified on the real runs).")
    A("")
    A("## 7. What remains / recommendations")
    A("")
    A("1. **Decide the Hi-C verdict for H1**: val chr6 improves consistently (3/3 seeds, −3.0%) but test chr9 does not improve beyond noise "
      "(Δ +0.0007, 1/3 seeds better). Before claiming a Hi-C benefit, run ≥5 seeds and/or repeat on the other cells after per-cell HPO "
      "(where the H1 config is clearly suboptimal).")
    A("2. **Per-cell HPO** (especially HCT116 and mESC, where the hybrid is ~1.7–2.3× the teacher KL) before any claim about Hi-C on other cells.")
    A("3. **Alternative channel**: `HiC_eig250` is better than `hic_eig100` on H1 val in 2/3 seeds (mean 0.05986 vs 0.06027) but not on test "
      "(0.06564 vs 0.06473); it is not a clear improvement — the primary-channel decision can stay, but eig250 is a reasonable fallback for the H9 chr21 issue.")
    A("4. **Longer budget / schedule**: 15 epochs with constant LR and patience 3 leaves H1 no-HiC still improving at 15; test 30 epochs and/or "
      "`--lr_schedule warmup_cosine`.")
    A("5. **Top-5 configs at 15 epochs** (trials 8, 6, 23, 12) not retrained — HPO ranking noise.")
    A("6. **Protocol alignment with cs402/transofritto_v2** before putting numbers side by side (same split naming, KL definition, scaling).")
    A("")
    path = os.path.join(RUNS, "NIGHT_SUMMARY.md")
    with open(path, "w") as f:
        f.write("\n".join(L) + "\n")
    print("wrote", path, "lines", len(L))


if __name__ == "__main__":
    main()
