#!/usr/bin/env python
"""QC figure: genome-wide r with 2-stage per candidate column, and per-chromosome
r(HiC, 2-stage) for H9, HCT116, mESC, mNPC. Saved to features/qc_round2_agent2_eig100.png"""
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = "/Users/ozgun/ivmeX/Default Project/transofritto"
FEAT = f"{ROOT}/data/hic/features"
CELLS = ["H9", "HCT116", "mESC", "mNPC"]

fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
ax = axes[0]
cands = ["HiC", "HiC_locoe50", "HiC_eig250", "HiC_eig250m", "HiC_insul50"]
w = 0.16
for i, c in enumerate(CELLS):
    ver = json.load(open(f"{FEAT}/{c}_verify.json"))
    xs, ys = [], []
    for j, k in enumerate(cands):
        if k in ver["r_with_2stage"]:
            xs.append(j + (i - 1.5) * w)
            ys.append(ver["r_with_2stage"][k])
    ax.bar(xs, ys, width=w, label=c)
ax.set_xticks(range(len(cands)))
ax.set_xticklabels(cands, rotation=15)
ax.axhline(0, color="k", lw=0.8)
ax.set_ylabel("Pearson r with repo `2-stage` (valid rows)")
ax.set_title("Round-2 Hi-C candidates vs 2-stage (genome-wide, valid rows)")
ax.legend(fontsize=8)
ax.grid(axis="y", alpha=0.3)

ax = axes[1]
for i, c in enumerate(CELLS):
    ver = json.load(open(f"{FEAT}/{c}_verify.json"))
    per = ver["per_chrom_r_2stage"]
    chroms = sorted(per, key=lambda x: int(x))
    ax.plot(range(1, len(chroms) + 1), [per[k]["HiC"] for k in chroms], marker="o", ms=3, label=c)
ax.set_xticks(range(1, 23))
ax.set_xlabel("chromosome")
ax.set_ylabel("Pearson r (HiC = hic_eig100, 2-stage)")
ax.set_title("Per-chromosome orientation check of HiC (eig100, 100 kb)")
ax.axhline(0, color="k", lw=0.8)
ax.grid(alpha=0.3)
ax.legend(fontsize=8)
fig.tight_layout()
out = f"{FEAT}/qc_round2_agent2_eig100.png"
fig.savefig(out, dpi=140)
print("wrote", out)
