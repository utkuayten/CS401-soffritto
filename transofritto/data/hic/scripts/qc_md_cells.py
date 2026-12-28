#!/usr/bin/env python
"""Render QC.md sections for H9 / HCT116 / mESC / mNPC from the per-cell records.

- appends a section (delimited by markers) to features/QC.md once (idempotent)
- writes per-cell features/{cell}_QC.md copies
"""
import json, os
ROOT = "/Users/ozgun/ivmeX/Default Project/transofritto"
FEAT = f"{ROOT}/data/hic/features"
CELLS = ["H9", "HCT116", "mESC", "mNPC"]
MARK_START = "<!-- AGENT2-HIC-QC-START (H9, HCT116, mESC, mNPC) -->"
MARK_END = "<!-- AGENT2-HIC-QC-END -->"
ORDER = ["HiC", "HiC_locoe50", "HiC_eig250", "HiC_eig250m", "HiC_insul50"]


def fmt(x, nd=3):
    if x is None:
        return "–"
    if isinstance(x, float):
        return f"{x:.{nd}f}"
    return str(x)


def section(cell):
    r = json.load(open(f"{FEAT}/{cell}_QC.json"))
    inp = r["inputs"]
    ver = r["verification"]
    L = []
    L.append(f"## {cell} — {r['inputs']['accession']} ({r['inputs']['format']}, {'hg38' if cell in ('H9','HCT116') else 'mm10'})")
    L.append("")
    L.append("### Provenance")
    L.append("")
    L.append("| Item | Value |")
    L.append("|---|---|")
    L.append(f"| Dataset | {inp['dataset']} |")
    L.append(f"| Accession | `{inp['accession']}` |")
    L.append(f"| File | `{inp['file']}` |")
    L.append(f"| Size | {inp['size_bytes']:,} bytes |")
    L.append(f"| md5 | `{inp['md5']}` — {inp['md5_note']} |")
    L.append(f"| URL | {inp['url']} |")
    L.append(f"| Local raw path | `{inp['raw_path']}` (kept) |")
    L.append(f"| Normalization used | `{r['normalization']['used']}` (available: {', '.join(r['normalization']['available'])}) |")
    L.append(f"| Resolutions used | {r['resolutions_bp_used']} bp (available: {', '.join(str(x) for x in r['resolutions_bp_available'])}) |")
    L.append(f"| Why this dataset | {r['why_this_dataset']} |")
    L.append(f"| 250 kb feature source | {r['eig250_source']} |")
    if inp.get("aux_bigwigs"):
        L.append("")
        L.append("Auxiliary 4DN bigWigs (same experiment set, md5 verified):")
        L.append("")
        L.append("| File | Accession | Size | md5 |")
        L.append("|---|---|---|---|")
        for k, v in inp["aux_bigwigs"].items():
            L.append(f"| {k} | `{v['accession']}` | {v['size_bytes']:,} B | `{v['md5']}` {'✔' if v['md5_match'] else '✘'} |")
    L.append("")
    L.append("### Download & runtime")
    L.append("")
    L.append(f"- Download: **{r['runtime_sec']['download']} s** at **{r['download_rate_MBps']} MB/s** (6 parallel HTTP Range connections, `hic_download.py`); md5 verified after download.")
    L.append(f"- Feature extraction: **{r['runtime_sec']['feature_extraction']} s** wall (hictkpy reads, `hic_features.py` [+ `bw_features.py` for the bigWig columns]).")
    L.append("- Algorithm: exactly the round-1 DISCOVERY.md §4 recipe — balanced cis matrix per chromosome; E(d)=nanmean of diagonal d; O/E = M/E(|i-j|); mask |i-j|<=2; coverage filter >= 10 % finite off-band partners; NaN->0; centre columns; C=corrcoef(rows); eigenvector of C with largest |eigenvalue|; z-score over kept 100 kb bins of that chromosome; sign flip per chromosome so that corr(eig, `2-stage` 100 kb mean) > 0; value(date)=eig[(date//100000)*100000]; invalid bins -> 0.0 with `hic_eig100_valid=0`.")
    L.append("")
    L.append("### Per-chromosome `hic_eig100` (and 250 kb) QC")
    L.append("")
    L.append("| chrom | CSV rows | eig100 kept/100kb bins | r(eig100, 2-stage) | r(eig100, gene_density) | flipped | eig250(matrix) r(2-stage) | locoe50 valid bins | locoe50 r(2-stage) |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    for c in sorted(r["per_chrom"], key=lambda x: int(x.replace("chr", ""))):
        p = r["per_chrom"][c]
        e = p["eig100"]; e2 = p["eig250"]; lo = p["locoe50"]
        L.append(f"| {c} | {p['n_csv_rows']:,} | {e['n_keep']}/{e['n_bins']} | {fmt(e['r_2stage'])} | {fmt(e['r_gene_density'])} | "
                 f"{'yes' if e['flipped'] else 'no'} | {fmt(e2['r_2stage'])} | {lo['n_eval']} | {fmt(lo.get('r_2stage_rows'))} |")
    L.append("")
    L.append("### Genome-wide correlations (over rows where the feature is valid)")
    L.append("")
    L.append("| column | valid rows | mean ± sd | r(2-stage) | r(gene_density) |")
    L.append("|---|---|---|---|---|")
    for label, col, key in [("HiC (=hic_eig100)", "HiC", "hic_eig100"), ("HiC_locoe50", "HiC_locoe50", "hic_locoe50"),
                            ("HiC_eig250", "HiC_eig250", "hic_eig250"), ("HiC_eig250m", "HiC_eig250m", "hic_eig250m"),
                            ("HiC_insul50", "HiC_insul50", "hic_insul50")]:
        if col in ver["extra_columns"]:
            st = ver["extra_stats"][col]
            L.append(f"| {label} | {ver['validity_flags'].get(key + '_valid', '–')} | {st['mean']:.3f} ± {st['sd']:.3f} | {ver['r_with_2stage'][col]:.3f} | {ver['r_with_gene_density'][col]:.3f} |")
    L.append("")
    L.append("### Verification (row alignment, `finalize_cell.py`)")
    L.append("")
    L.append(f"- rows repo CSV = aug CSV = **{ver['n_rows_repo']:,}** (expected {ver['n_rows_repo']:,}) → match: **{ver['row_count_matches_expected']}**")
    L.append(f"- `chrom`,`date` identical row-by-row: **{ver['chrom_date_identical']}**")
    L.append(f"- original 27 columns byte-identical to the repo CSV on every line (text prefix check): **{ver['orig_columns_identical_text']}**; numeric equality: **{ver['orig_columns_identical_numeric']}**")
    L.append(f"- appended columns {ver['extra_columns']}: NaN/Inf counts {ver['extra_nan_or_inf']}")
    L.append(f"- validity flag rows: {ver['validity_flags']}")
    L.append(f"- chr1 sanity: HiC r(2-stage)={ver['chr1_check']['HiC']['r_2stage']:.3f}, r(gene_density)={ver['chr1_check']['HiC']['r_gene_density']:.3f}, mean={ver['chr1_check']['HiC']['mean']:.4f}, sd={ver['chr1_check']['HiC']['sd']:.4f}")
    L.append("")
    L.append("### Caveats")
    L.append("")
    for cv in r["caveats"]:
        L.append(f"- {cv}")
    L.append("")
    L.append(f"Files: `{FEAT}/{cell}_hic50kb.csv`, `{ROOT}/data/{cell}_genomic_hic.csv`, `{FEAT}/{cell}_QC.json`, `{FEAT}/{cell}_qc.eig.json`, `{FEAT}/{cell}_verify.json`.")
    L.append("")
    return "\n".join(L)


def main():
    qc_md = f"{FEAT}/QC.md"
    txt = open(qc_md).read()
    sec = "\n".join(section(c) for c in CELLS)
    for c in CELLS:
        with open(f"{FEAT}/{c}_QC.md", "w") as fh:
            fh.write(f"# {c} — round-2 Hi-C feature QC\n\n" + section(c))
    if MARK_START in txt:
        print("QC.md already contains the agent-2 section; leaving it (per-cell QC.md copies rewritten)")
        return
    add = ("\n\n---\n\n" + MARK_START + "\n\n# Round 2 — H9, HCT116, mESC, mNPC Hi-C channels (agent 2)\n\n"
           "All four cell lines: same 50 kb contract as H1. Augmented CSVs `transofritto/data/{cell}_genomic_hic.csv` = repo CSV\n"
           "(first 27 columns byte-identical) + `HiC` (= `hic_eig100`, zero-filled where invalid) + `HiC_locoe50` + `HiC_eig250`\n"
           "[+ `HiC_eig250m`, `HiC_insul50` where available]. Feature CSVs `data/hic/features/{cell}_hic50kb.csv` also carry the\n"
           "`*_valid` flags and `*_raw` columns (NaN where invalid, same values as the zero-filled column where valid).\n"
           "Raw `.hic`/`.mcool` files are kept in `data/hic/raw/{cell}/` (≈ 40 GB in total; they can be deleted to reclaim disk).\n"
           "Run logs: `data/hic/features/logs_agent2/` (copies of the `/private/tmp/ivmex/*.log` files referenced in `QC.json`). QC figure: `data/hic/features/qc_round2_agent2_eig100.png`.\n\n"
           "| cell | primary dataset | normalize | res used | rows | HiC valid rows | r(HiC, 2-stage) | r(HiC, gene_density) | r(HiC_eig250, 2-stage) | r(HiC_locoe50, 2-stage) |\n"
           "|---|---|---|---|---|---|---|---|---|---|\n")
    for c in CELLS:
        r = json.load(open(f"{FEAT}/{c}_QC.json"))
        ver = r["verification"]
        s = r["summary"]
        e25 = ver["r_with_2stage"]["HiC_eig250"]
        ins = s["hic_insul50"]["r_2stage"] if "hic_insul50" in s else None
        add += (f"| {c} | {r['inputs']['accession']} ({r['inputs']['format']}) | {r['normalization']['used']} | "
                f"{(100000, 250000, 50000)} bp | {ver['n_rows_repo']:,} | {s['hic_eig100']['n_valid_rows']:,} | "
                f"{s['hic_eig100']['r_2stage']:.3f} | {s['hic_eig100']['r_gene_density']:.3f} | {e25:.3f} | {s['hic_locoe50']['r_2stage']:.3f} |\n")
    add += "\n" + sec + "\n" + MARK_END + "\n"
    with open(qc_md, "a") as fh:
        fh.write(add)
    print("appended agent-2 section to", qc_md, f"({len(add)} chars)")


if __name__ == "__main__":
    main()
