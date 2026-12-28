#!/usr/bin/env python
"""Finalize .ivmex experiment records of all final_* runs after the night runs.

* copies runs/<run_id>.command.txt -> .ivmex/experiments/<run_id>/config/command.txt
* appends a 'Night summary context' section to notes.md (comparison numbers from night_stats.json)
* updates run.json conclusion (keeps status=completed as written by exp.py)
Idempotent: rewrites the appended section if it already exists (marker-based).
"""
import json
import os
import re
import shutil

PROJ = "/Users/ozgun/ivmeX/Default Project/transofritto"
RUNS = os.path.join(PROJ, "runs")
EXP = "/Users/ozgun/ivmeX/Default Project/.ivmex/experiments"
MARK_BEGIN = "<!-- NIGHT_CONTEXT_BEGIN -->"
MARK_END = "<!-- NIGHT_CONTEXT_END -->"


def main():
    stats = json.load(open(os.path.join(RUNS, "night_stats.json")))
    groups = stats["groups"]
    deltas = stats["deltas"]
    tref = stats["teacher_ref"]
    runs = {r["run_id"]: r for r in stats["runs"]}
    n = 0
    for rid, r in sorted(runs.items()):
        edir = os.path.join(EXP, rid)
        if not os.path.isdir(edir):
            print("missing exp dir", rid)
            continue
        cmd_src = os.path.join(RUNS, f"{rid}.command.txt")
        if os.path.isfile(cmd_src):
            shutil.copy(cmd_src, os.path.join(edir, "config", "command.txt"))
        cell, mode = r["cell"], r["mode"]
        g = groups.get(f"{cell}/{mode}")
        d = deltas.get(cell)
        t = tref.get(cell)
        lines = [MARK_BEGIN, "", "## Night summary context (added by ml-trainer after the night runs)", ""]
        lines.append(f"* result: best val KL **{r['val_kl']:.5f}** (Sp {r['val_sp']:.4f}, MAE {r['val_mae']:.5f}) at epoch "
                     f"{r['best_epoch']} of {r['epochs_run']} run; test KL **{r['test_kl']:.5f}** (Sp {r['test_sp']:.4f}, "
                     f"MAE {r['test_mae']:.5f}, Wasserstein {r['test_wass']:.4f}, KS {r['test_ks']:.4f}); seed {r['seed']}; "
                     f"input dim {r['enc_in']} ({mode}).")
        if g and g["n_seeds"] > 1:
            lines.append(f"* group {cell}/{mode} over seeds {g['seeds']}: val KL {g['val_kl_mean']:.5f} ± {g['val_kl_sd']:.5f}, "
                         f"test KL {g['test_kl_mean']:.5f} ± {g['test_kl_sd']:.5f} (mean ± sample sd).")
        if d:
            lines.append(f"* paired HiC vs no-HiC ablation ({cell}, seeds {d['paired_seeds']}): val Δ(hic−nohic) per seed "
                         f"{[round(x, 5) for x in d['paired_val_deltas']]} (mean {d['val_kl_mean_diff']:+.5f}); test Δ per seed "
                         f"{[round(x, 5) for x in d['paired_test_deltas']]} (mean {d['test_kl_mean_diff']:+.5f}). Negative = HiC better.")
        if t:
            lines.append(f"* frozen Soffritto teacher reference (full-chromosome forward, standardized 9-col input): chr6 KL "
                         f"{t['chr6_kl']:.5f}, chr9 KL {t['chr9_kl']:.5f}. NOT a like-for-like protocol "
                         f"(teacher sees the whole chromosome as one sequence; the hybrid sees seq_len=32 windows) — "
                         f"ratio hybrid/teacher: val {r['val_kl']/t['chr6_kl']:.2f}x, test {r['test_kl']/t['chr9_kl']:.2f}x.")
        lines += ["* caveats: single seed per config unless stated; hyperparameters were HPO-selected on H1 val chr6 "
                  "(Optuna trial 15, 6-epoch budget) and then applied unchanged to every cell/mode; test chr9 was not used "
                  "for selection but is reported for the best-val checkpoint, so it is an optimistic-but-unbiased-on-selection proxy "
                  "only for H1; other cells use the H1 config (not tuned for them). H9 chr21 HiC eig100 is unreliable (kept as-is). "
                  "H9/HCT116 Hi-C is KR-normalized, H1/mESC/mNPC are ICE-balanced — not re-normalized.",
                  "* details and cross-run tables: `runs/NIGHT_SUMMARY.md`, `runs/night_final_table.md`, `runs/night_stats.json`, "
                  "`runs/optuna_hic_hybrid/STUDY_SUMMARY.md`.", "", MARK_END]
        block = "\n".join(lines)
        npath = os.path.join(edir, "notes.md")
        txt = open(npath).read() if os.path.isfile(npath) else f"# Run {rid}\n"
        if MARK_BEGIN in txt:
            txt = re.sub(re.escape(MARK_BEGIN) + r".*?" + re.escape(MARK_END), block, txt, flags=re.S)
        else:
            txt = txt.rstrip() + "\n\n" + block + "\n"
        with open(npath, "w") as f:
            f.write(txt)
        rpath = os.path.join(edir, "run.json")
        if os.path.isfile(rpath):
            rj = json.load(open(rpath))
            concl = (f"Best val KL {r['val_kl']:.5f} at epoch {r['best_epoch']} ({r['epochs_run']} epochs run); "
                     f"test KL {r['test_kl']:.5f} (Sp {r['test_sp']:.4f}). Cell {cell}, mode {mode}, seed {r['seed']}, "
                     f"input dim {r['enc_in']}.")
            if g and g["n_seeds"] > 1:
                concl += (f" Group {cell}/{mode} ({g['n_seeds']} seeds): val KL {g['val_kl_mean']:.5f} ± {g['val_kl_sd']:.5f}, "
                          f"test KL {g['test_kl_mean']:.5f} ± {g['test_kl_sd']:.5f}.")
            if d:
                concl += (f" Paired HiC−noHiC: val mean Δ {d['val_kl_mean_diff']:+.5f}, test mean Δ {d['test_kl_mean_diff']:+.5f}.")
            rj["conclusion"] = concl
            rj.setdefault("related_runs", [])
            for rel in ("20261222-003208-optuna-h1-hic-hybrid",):
                if rel not in rj["related_runs"]:
                    rj["related_runs"].append(rel)
            rj.setdefault("cost_note", "sequential night run; see runs/night_final_runs.log for wall time")
            with open(rpath, "w") as f:
                json.dump(rj, f, indent=2)
        n += 1
    print("finalized", n, "records")


if __name__ == "__main__":
    main()
