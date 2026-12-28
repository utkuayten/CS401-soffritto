#!/usr/bin/env python
"""Option 9 — build the finals job list from the val-only confirm results.

For each feature set (9f / 10f) the confirm run with the lowest val chr6 KL is chosen (test chr9
was never loaded in HPO or confirm); its config is then run on seeds 42/43/44 at the long budget
with the honest protocol (test chr9 evaluated once per run, .ivmex record written).

Usage:
  python make_opt9_finals_jobs.py --confirm runs/gat_hic/_opt9_confirm/trials.json \
      --out runs/gat_hic/_opt9_hpo/finals_jobs.json --epochs 340 --patience 45
"""
from __future__ import annotations

import argparse
import json
import os


def tag_of(c: dict) -> str:
    ed = str(c.get("edge_mode", "none")).replace(".", "")
    return (f"gh{c['gat_hidden']}h{c['gat_heads']}L{c['gat_layers']}_hop{str(c['hop_set']).replace('-', '')}"
            f"_lh{c['lstm_hidden']}ll{c['lstm_layers']}_dr{c['dropout']:.3g}_e{ed}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--confirm", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    ap.add_argument("--epochs", type=int, default=340)
    ap.add_argument("--patience", type=int, default=45)
    a = ap.parse_args()
    trials = json.load(open(a.confirm))["trials"]
    ok = [t for t in trials if t.get("status") == "completed" and t.get("best_val_kl") is not None]
    chosen = {}
    for nf in (9, 10):
        cand = sorted([t for t in ok if int(t["n_features"]) == nf], key=lambda t: t["best_val_kl"])
        if not cand:
            continue
        chosen[nf] = cand[0]
        print(f"[opt9 finals] {nf}f chosen: {cand[0]['run_id']} val {cand[0]['best_val_kl']:.5f} "
              f"(runner-up: {cand[1]['run_id'] + ' ' + format(cand[1]['best_val_kl'], '.5f') if len(cand) > 1 else 'none'})")
    jobs = []
    for nf, t in chosen.items():
        c = t["config"]
        for s in a.seeds:
            rid = f"gat_hic_h1_{nf}f_opt9_{tag_of(c)}_e{a.epochs}_s{s}"
            jobs.append({"run_id": rid, "n_features": nf, "seed": int(s), "val_only": False, "config": c,
                         "tags": ["opt9"],
                         "objective": (f"Option 9 honest final: GATxSoffritto {nf}f, HPO+confirm chosen config "
                                       f"({t['run_id']}), budget {a.epochs} epochs / patience {a.patience}, seed {s}")})
        print(f"  {nf}f config: {json.dumps(c, sort_keys=True)}")
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(jobs, open(a.out, "w"), indent=1)
    print(f"wrote {a.out}: {len(jobs)} jobs, epochs {a.epochs}, patience {a.patience}")


if __name__ == "__main__":
    main()
