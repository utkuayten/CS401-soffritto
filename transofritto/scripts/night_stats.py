#!/usr/bin/env python
"""Aggregate all final_* runs: per (cell, mode) seed list, mean/sd across seeds, paired
hic-vs-nohic deltas, and ratios to the frozen-teacher reference KL. Writes
runs/night_stats.json and prints markdown tables."""
import glob
import json
import os
import statistics as st

PROJ = "/Users/ozgun/ivmeX/Default Project/transofritto"
RUNS = os.path.join(PROJ, "runs")
TEACHER_REF = os.path.join(RUNS, "teacher_validation", "teacher_ref_kl_by_cell_chr6_chr9.json")


def wall_map():
    w = {}
    log = os.path.join(RUNS, "night_final_runs.log")
    if os.path.isfile(log):
        for line in open(log):
            if " END " in line and " wall=" in line:
                parts = line.split()
                rid = parts[parts.index("END") + 1]
                for tok in parts:
                    if tok.startswith("wall="):
                        w[rid] = tok[5:].rstrip("s")
    return w


def load_runs():
    out = []
    walls = wall_map()
    for d in sorted(glob.glob(os.path.join(RUNS, "final_*"))):
        rid = os.path.basename(d)
        mp = os.path.join(d, "metrics.json")
        if not (os.path.isdir(d) and os.path.isfile(mp)):
            continue
        m = json.load(open(mp))
        cfg = json.load(open(os.path.join(d, "config.json")))
        f = m["final"]
        cols = cfg["selected_cols"]
        if "HiC" in cols:
            mode = "hic"
            hic = cols[-1]
        else:
            mode = "nohic"
            hic = ""
        # alt channel detection
        if "alt_" in os.path.basename(cfg["data_csv"]):
            mode = "alt"
            hic = "HiC_eig250" if "eig250" in cfg["data_csv"] else ("HiC_locoe50" if "locoe50" in cfg["data_csv"] else hic)
        out.append({"run_id": rid, "cell": cfg["cell"], "mode": mode, "hic": hic, "seed": cfg["seed"],
                    "enc_in": cfg["enc_in"], "epochs_run": f["epochs_run"], "best_epoch": f["best_epoch"],
                    "val_kl": f["val"]["KL"], "val_sp": f["val"]["SpearmanR"], "val_mae": f["val"]["MAE"],
                    "test_kl": f["test"]["KL"], "test_sp": f["test"]["SpearmanR"], "test_mae": f["test"]["MAE"],
                    "test_wass": f["test"]["Wasserstein"], "test_ks": f["test"]["KSstat"],
                    "data_csv": cfg["data_csv"], "wall_s": walls.get(rid, "")})
    return out


def mean_sd(xs):
    if len(xs) == 1:
        return xs[0], None
    return st.mean(xs), st.stdev(xs)  # sample sd (n-1)


def fmt_ms(m, s):
    return f"{m:.5f}" + (f" ± {s:.5f}" if s is not None else "")


def main():
    runs = load_runs()
    ref = json.load(open(TEACHER_REF))
    cells = ["H1", "H9", "HCT116", "mESC", "mNPC"]
    out = {"runs": runs, "groups": {}, "deltas": {}, "teacher_ref": {}}
    # groups
    for cell in cells:
        for mode in ("hic", "nohic"):
            g = sorted([r for r in runs if r["cell"] == cell and r["mode"] == mode], key=lambda r: r["seed"])
            if not g:
                continue
            v_m, v_s = mean_sd([r["val_kl"] for r in g])
            t_m, t_s = mean_sd([r["test_kl"] for r in g])
            vs_m, vs_s = mean_sd([r["val_sp"] for r in g])
            ts_m, ts_s = mean_sd([r["test_sp"] for r in g])
            out["groups"][f"{cell}/{mode}"] = {
                "n_seeds": len(g), "seeds": [r["seed"] for r in g],
                "val_kl_mean": v_m, "val_kl_sd": v_s, "test_kl_mean": t_m, "test_kl_sd": t_s,
                "val_sp_mean": vs_m, "val_sp_sd": vs_s, "test_sp_mean": ts_m, "test_sp_sd": ts_s,
                "val_kl": [r["val_kl"] for r in g], "test_kl": [r["test_kl"] for r in g]}
    # deltas hic - nohic per cell
    for cell in cells:
        h = out["groups"].get(f"{cell}/hic")
        n = out["groups"].get(f"{cell}/nohic")
        if not (h and n):
            continue
        d = {"val_kl_s42": None, "test_kl_s42": None}
        h42 = [r for r in runs if r["cell"] == cell and r["mode"] == "hic" and r["seed"] == 42]
        n42 = [r for r in runs if r["cell"] == cell and r["mode"] == "nohic" and r["seed"] == 42]
        if h42 and n42:
            d["val_kl_s42"] = h42[0]["val_kl"] - n42[0]["val_kl"]
            d["test_kl_s42"] = h42[0]["test_kl"] - n42[0]["test_kl"]
        d["val_kl_mean_diff"] = h["val_kl_mean"] - n["val_kl_mean"]
        d["test_kl_mean_diff"] = h["test_kl_mean"] - n["test_kl_mean"]
        # paired per-seed deltas (same seeds only)
        common = sorted(set(h["seeds"]) & set(n["seeds"]))
        dv, dt = [], []
        for s in common:
            rh = [r for r in runs if r["cell"] == cell and r["mode"] == "hic" and r["seed"] == s][0]
            rn = [r for r in runs if r["cell"] == cell and r["mode"] == "nohic" and r["seed"] == s][0]
            dv.append(rh["val_kl"] - rn["val_kl"])
            dt.append(rh["test_kl"] - rn["test_kl"])
        d["paired_seeds"] = common
        d["paired_val_deltas"] = dv
        d["paired_test_deltas"] = dt
        out["deltas"][cell] = d
    # alt channels
    out["alt"] = [r for r in runs if r["mode"] == "alt"]
    # teacher refs
    for cell in cells:
        c = ref["cells"].get(cell)
        if c:
            out["teacher_ref"][cell] = {"chr6_kl": c["chroms"]["6"]["KL"], "chr9_kl": c["chroms"]["9"]["KL"],
                                        "chr6_sp": c["chroms"]["6"]["SpearmanR"], "chr9_sp": c["chroms"]["9"]["SpearmanR"]}
    with open(os.path.join(RUNS, "night_stats.json"), "w") as f:
        json.dump(out, f, indent=2)

    # ---------------- markdown ----------------
    L = []
    A = L.append
    A("### Group summary (mean ± sample sd across seeds)")
    A("")
    A("| cell | mode | n seeds | seeds | val KL (chr6) | val Sp | test KL (chr9) | test Sp |")
    A("|---|---|---|---|---|---|---|---|")
    for cell in cells:
        for mode in ("hic", "nohic"):
            g = out["groups"].get(f"{cell}/{mode}")
            if not g:
                continue
            A(f"| {cell} | {mode} | {g['n_seeds']} | {g['seeds']} | {fmt_ms(g['val_kl_mean'], g['val_kl_sd'])} | "
              f"{fmt_ms(g['val_sp_mean'], g['val_sp_sd'])} | {fmt_ms(g['test_kl_mean'], g['test_kl_sd'])} | {fmt_ms(g['test_sp_mean'], g['test_sp_sd'])} |")
    A("")
    A("### HiC vs no-HiC (delta = hic − nohic; negative = HiC better)")
    A("")
    A("| cell | paired seeds | val Δ per seed | val Δ mean | test Δ per seed | test Δ mean |")
    A("|---|---|---|---|---|---|")
    for cell in cells:
        d = out["deltas"].get(cell)
        if not d:
            continue
        A(f"| {cell} | {d['paired_seeds']} | {[round(x, 5) for x in d['paired_val_deltas']]} | {d['val_kl_mean_diff']:+.5f} | "
          f"{[round(x, 5) for x in d['paired_test_deltas']]} | {d['test_kl_mean_diff']:+.5f} |")
    A("")
    A("### Ratio vs frozen teacher (full-chromosome reference KL; lower ratio = closer to teacher)")
    A("")
    A("| cell | teacher chr6 KL | hybrid val KL (s42, hic) | ratio | teacher chr9 KL | hybrid test KL (s42, hic) | ratio |")
    A("|---|---|---|---|---|---|---|")
    for cell in cells:
        t = out["teacher_ref"].get(cell)
        h42 = [r for r in runs if r["cell"] == cell and r["mode"] == "hic" and r["seed"] == 42]
        n42 = [r for r in runs if r["cell"] == cell and r["mode"] == "nohic" and r["seed"] == 42]
        if not (t and h42):
            continue
        h = h42[0]
        A(f"| {cell} | {t['chr6_kl']:.5f} | {h['val_kl']:.5f} | {h['val_kl']/t['chr6_kl']:.2f}x | {t['chr9_kl']:.5f} | {h['test_kl']:.5f} | {h['test_kl']/t['chr9_kl']:.2f}x |")
    A("")
    with open(os.path.join(RUNS, "night_stats_tables.md"), "w") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
