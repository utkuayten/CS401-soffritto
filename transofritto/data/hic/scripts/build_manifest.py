#!/usr/bin/env python
"""Build transofritto/data/hic/DATASETS.json (round 1 discovery manifest).

4DN file metadata (size, md5, assembly, open-data URL) are fetched from the public
4DN API and cached in file_metadata_cache.json next to this script's output dir.
GEO entries are hard-coded from the FTP listings / GEO records checked on 2026-12-21/22.
"""
import json, os, time
import requests

ROOT = "/Users/ozgun/ivmeX/Default Project/transofritto"
OUTDIR = f"{ROOT}/data/hic"
CACHE = f"{OUTDIR}/file_metadata_cache.json"
OUT = f"{OUTDIR}/DATASETS.json"
API = "https://data.4dnucleome.org"
S = requests.Session(); S.headers.update({"Accept": "application/json"})

GEO_BASE = "https://ftp.ncbi.nlm.nih.gov/geo/series"


def geo_url(gse, fname):
    import re
    pre = re.sub(r"\d{3}$", "nnn", gse)
    return f"{GEO_BASE}/{pre}/{gse}/suppl/{fname}"


def load_cache():
    if os.path.exists(CACHE):
        return json.load(open(CACHE))
    return {}


def file_meta(acc, cache):
    if acc in cache:
        return cache[acc]
    r = S.get(f"{API}/files-processed/{acc}/?format=json", timeout=60)
    r.raise_for_status()
    j = r.json()
    m = {
        "accession": acc,
        "display_title": j.get("display_title"),
        "file_type": j.get("file_type"),
        "file_format": (j.get("file_format") or {}).get("display_title") if isinstance(j.get("file_format"), dict) else j.get("file_format"),
        "file_size_bytes": j.get("file_size"),
        "genome_assembly": j.get("genome_assembly"),
        "md5sum": j.get("md5sum"),
        "open_data_url": j.get("open_data_url"),
        "portal_url": f"https://data.4dnucleome.org/files-processed/{acc}/",
    }
    cache[acc] = m
    time.sleep(0.1)
    return m


def main():
    cache = load_cache()
    probe = json.load(open(f"{OUTDIR}/primary_probe.json"))
    binver = json.load(open(f"{OUTDIR}/bin_verification.json"))

    # ------------------ per cell line spec ------------------
    SPEC = {
        "H1": {
            "species": "human", "assembly": "hg38 / GRCh38",
            "primary": {
                "source": "4DN Data Portal (4DN-DCIC Hi-C processing pipeline)",
                "biosource": "H1-hESC (Tier 1) - 4DNSRV3SKQ8M (Homo sapiens male H1 embryonic stem cell, WA01)",
                "experiment_set": "4DNESX75DD7R",
                "experiments": ["4DNEXUBKKN5P", "4DNEXNQBY5YS"],
                "protocol": "in situ Hi-C, DpnII, 1% formaldehyde + 3 mM DSG dual crosslinking, Dekker lab (UMMS); 2 biological replicates",
                "mapping": "GRCh38",
                "publications": ["Cohesin-mediated loop anchors confine the locations of human replication origins.",
                                 "Systematic evaluation of chromosome conformation capture assays."],
                "steady_state_caveat": "Crosslinked with FA+DSG (dual crosslink) rather than FA only; wild-type H1-hESC, no treatment, no genetic modification.",
                "files": {"mcool": "4DNFI82R42AD", "hic": "4DNFIIMZB6Y9", "pairs_gz": "4DNFIHHVSC26",
                          "boundaries_bed_gz": "4DNFIEKE967M", "insulation_bw": "4DNFIUK3UVZX", "compartments_bw": "4DNFI4C2O47L"},
            },
            "alternates": [
                {"label": "A1 - deep H1-hESC (Micro-C-grade depth), same lab/source",
                 "source": "4DN", "experiment_set": "4DNES2M5JIGV", "experiments": ["4DNEXZJZ5EBZ", "4DNEXENKINA2"],
                 "biosource": "H1-hESC (Tier 1)", "protocol": "in situ Hi-C, DpnII, Dekker lab; 2 replicates",
                 "publications": ["Ultrastructural Details of Mammalian Chromosome Architecture.", "Systematic evaluation of chromosome conformation capture assays."],
                 "files": {"mcool": "4DNFI6HDY7WZ", "hic": "4DNFIQYQWPF5", "compartments_bw": "4DNFI4RWBB4U",
                           "insulation_bw": "4DNFI4P777MF", "boundaries_bed_gz": "4DNFI5INXRCH"}},
                {"label": "A2 - H1-hESC Arima library, untreated control, Sheng Zhong lab",
                 "source": "4DN", "experiment_set": "4DNESFSCP5L8", "experiments": ["4DNEXA1ATIBI", "4DNEX2T7JZ1O"],
                 "biosource": "H1-hESC (Tier 1)", "protocol": "in situ Hi-C, Arima kit; 2 replicates; control (no drug)",
                 "publications": ["Genome-wide analysis of the interplay between chromatin-associated RNA and 3D genome organization."],
                 "files": {"mcool": "4DNFICRGVN5L", "hic": "4DNFID162B9J", "compartments_bw": "4DNFIK34GR2J",
                           "insulation_bw": "4DNFIV3QB83Q", "boundaries_bed_gz": "4DNFICEHILOK"},
                 "note": "Related set 4DNES4AABNEZ is RNase A treated - NOT suitable; only this control set is listed."},
            ],
            "not_used": ["4DNESYTUBW2E (H1-hESC HindIII, 180M contacts, lower depth)",
                         "4DNESRJ8KV4Q (H1-hESC DpnII, 415M contacts)",
                         "4DNES4AABNEZ / 4DNES65I3RQG / 4DNES2253IBO (H1-hESC, but drug/RNase treated: RNase A, flavopiridol, ammonium acetate)",
                         "ENCODE: no wild-type H1-hESC Hi-C experiment with processed matrices (ENCODE assay_title=Hi-C returns 6 experiments, none H1-hESC)"],
        },
        "H9": {
            "species": "human", "assembly": "hg38 / GRCh38",
            "primary": {
                "source": "4DN Data Portal (4DN-DCIC Hi-C processing pipeline)",
                "biosource": "H9 with targeted integration of GFP-tagged MYL2 - 4DNSRIIEMLZR (H9 hESC with MYL2-H2B-GFP knock-in)",
                "experiment_set": "4DNES1INHSG7",
                "experiments": ["4DNEXY6Y2VBZ", "4DNEXT3JPH6B"],
                "protocol": "in situ Hi-C, MboI, Bing Ren lab (UCSD); day-0 undifferentiated H9 hESC; 2 biological replicates; GRCh38",
                "mapping": "GRCh38",
                "publications": ["Transcriptionally active HERV-H retrotransposons demarcate topologically associating domains in human pluripotent stem cells."],
                "steady_state_caveat": "No wild-type H9 hESC in situ Hi-C exists on 4DN (all other 4DN H9 Hi-C experiments are differentiated cardiac derivatives). This is an isogenic H9 (WA09) line carrying a MYL2-H2B-GFP knock-in, profiled in the undifferentiated state. See alternates for WT H9 GEO maps (hg38).",
                "files": {"mcool": "4DNFIT5YVTLO", "hic": "4DNFII6AN691", "pairs_gz": "4DNFIF8815WO",
                          "boundaries_bed_gz": "4DNFI35CENN1", "insulation_bw": "4DNFINWCVR6P", "compartments_bw": "4DNFI514SFWI"},
            },
            "alternates": [
                {"label": "A1 - WT undifferentiated H9 hESC in situ Hi-C (DpnII), hg38, HiC-Pro + Juicebox .hic",
                 "source": "GEO", "series": "GSE210524", "samples": ["GSM6431769 (hESCs_HiC_Rep1)", "GSM6431770 (hESCs_HiC_Rep2)"],
                 "gene": "H9 hESCs", "characteristics": "WT, undifferentiated hESCs",
                 "protocol": "in situ Hi-C, 1% FA, DpnII; HiC-Pro 2.10.0; hg38; .hic (2 replicates merged into one file: 'H9.rep2rep3')",
                 "publications": ["Regulation of cohesin loop extrusion underlies changes in enhancer-promoter interactions during pancreatic cell differentiation (GEO series title)"],
                 "files": [{"name": "GSE210524_H9.rep2rep3_allValidPairs.shuf522269193.hic",
                            "url": geo_url("GSE210524", "GSE210524_H9.rep2rep3_allValidPairs.shuf522269193.hic"),
                            "size": "2.0G (FTP listing); HTTP Content-Length 2,131,408,440 B (HEAD 2026-12-22)",
                            "format": "hic", "assembly": "hg38 (per GSM6431770 'Assembly: hg38')"}],
                 "read_path": "download full .hic (2.13 GB) then hictkpy.File(local_path, 50000) - remote .hic reads not supported by hictkpy"},
                {"label": "A2 - WT H9 hESC Hi-C (HindIII), hg38, intra-chromosomal .hic, 1 kb base resolution",
                 "source": "GEO", "series": "GSE105028", "samples": ["GSM2816607 (HiC_Rep1)", "GSM2816608 (HiC_Rep2)"],
                 "gene": "H9 hESCs", "protocol": "Hi-C, 1% FA, HindIII; Juicer; hg38; intra-only .hic (1 kb base resolution)",
                 "publications": ["Architectural proteins and pluripotency factors cooperate to orchestrate the transcriptional response of hESCs (GEO series title)"],
                 "files": [{"name": "GSE105028_H9_Hi-C.1kb.intra.hic", "url": geo_url("GSE105028", "GSE105028_H9_Hi-C.1kb.intra.hic"),
                            "size": "1.7G (FTP listing)", "format": "hic (intra only)", "assembly": "hg38 (per GSM2816607 'Genome_build: hg38')"}],
                 "read_path": "download full .hic (1.7 GB) then hictkpy.File(local_path, 50000)"},
            ],
            "substitute": "If the MYL2-H2B-GFP knock-in H9 line is not acceptable and the GEO .hic files are unusable: substitute the H1-hESC primary (4DNESX75DD7R) - same species, same hESC state, hg38, same 4DN pipeline (stated explicitly, not silently).",
            "not_used": ["4DN H9 cardiac/mesoderm differentiation series (4DNES1INHSG7 siblings 4DNES8IIWFGK etc.) - differentiated, not hESC state",
                         "4DN has no WT undifferentiated H9 hESC Hi-C experiment (searched all 1988 ExperimentHiC)",
                         "GSE130541 (H9 ESC Hi-C) - only a derived A/B compartment table, no contact matrix"],
        },
        "HCT116": {
            "species": "human", "assembly": "hg38 / GRCh38",
            "primary": {
                "source": "4DN Data Portal (4DN-DCIC Hi-C processing pipeline)",
                "biosource": "HCT116 (Tier 2) - 4DNSRMYUIVGD (HCT116 human colon carcinoma cell line)",
                "experiment_set": "4DNESOE1RAS4",
                "experiments": ["4DNEXVEE1XG3"],
                "protocol": "in situ Hi-C, AluI, Yijun Ruan lab (JAX); untreated ('auxin-inducible degron system-0h'); 1 biological replicate; GRCh38",
                "mapping": "GRCh38",
                "publications": ["Multifaceted roles of cohesin in regulating transcriptional loops."],
                "steady_state_caveat": "Biosource record lists no modification, but the experiment description references an auxin-inducible degron system at 0 h (untreated). Depth is modest (138,999,478 cis contacts, 13.3M nnz at 50 kb) - shallow relative to the other primaries. Only 1 replicate.",
                "files": {"mcool": "4DNFIP8RKGDG", "hic": "4DNFIXB4O92R", "pairs_gz": "4DNFILR2R52A",
                          "compartments_bw": "4DNFIUDME6HK", "author_supplied_hic": "4DNFIZOFV7Y1"},
            },
            "alternates": [
                {"label": "A1 - HCT116 same lab/protocol, 6 h IAA (auxin) treated",
                 "source": "4DN", "experiment_set": "4DNESNYUNZVF", "experiments": ["4DNEXCOOFV14"],
                 "biosource": "HCT116 (Tier 2)", "protocol": "in situ Hi-C, AluI, Ruan lab; IAA treatment 500 uM, 6 h (RAD21 degron) - treatment condition",
                 "publications": ["Multifaceted roles of cohesin in regulating transcriptional loops."],
                 "files": {"mcool": "4DNFIQF4HNZ2", "hic": "4DNFI35AE3O3", "compartments_bw": "4DNFI8BTHP7Z", "author_supplied_hic": "4DNFIIOA11WE"}},
                {"label": "A2 - WT HCT116, untreated control, in situ Hi-C (hg38) - independent lab, deep",
                 "source": "GEO", "series": "GSE310051", "samples": ["GSM9287304-GSM9287307 (HCT116 control replicate 1-4 Hi-C)"],
                 "gene": "HCT116", "characteristics": "wild type, untreated control",
                 "protocol": "in situ Hi-C; hi-res .hic (megaMap merged replicates plus per-replicate files); hg38 (GRCh38)",
                 "publications": ["Hyperosmotic stress induces a large-scale rewiring of 3D chromatin interactions (GEO series title)"],
                 "files": [{"name": "GSE310051_STRS_HCT116_WT_control_0h_megaMap_inter_30.hic",
                            "url": geo_url("GSE310051", "GSE310051_STRS_HCT116_WT_control_0h_megaMap_inter_30.hic"),
                            "size": "5.6G (FTP listing)", "format": "hic", "assembly": "hg38 (per GSM9287304 'Assembly: hg38 (GRCh38) human reference genome')"}],
                 "read_path": "download full .hic (5.6 GB) then hictkpy.File(local_path, 50000)"},
            ],
            "not_used": ["ENCODE Hi-C HCT116 (ENCSR469BXR, ENCSR723JEX, ENCSR447BVZ, ENCSR173DMV) - HCT116-cmv-OsTIR1-RAD21-mAC (RAD21-mAC + auxin time course), fastq only, no processed matrices",
                         "ENCODE 'intact Hi-C from HCT116' series (e.g. GSE238028/ENCSR533VUS, GRCh38 .hic 21-45 GB per replicate) - WT but far too large for this round (viable deep alternate)",
                         "GSE158007 HCT116_Hi-C_allValidPairs.hic (2.6 GB) - hg19, build mismatch -> excluded",
                         "GSE312288 / GSE133023 / GSE160563 HCT116 Hi-C - mAID2/RAD21-AID/RIF1-AID engineered lines",
                         "GSE273257 HCT116 mcool (29 MB, engineered loop-extrusion mutants, very low depth)"],
        },
        "mESC": {
            "species": "mouse", "assembly": "mm10 / GRCm38",
            "primary": {
                "source": "4DN Data Portal (4DN-DCIC Hi-C processing pipeline)",
                "biosource": "mESC line with Oct4-GFP - 4DNSR4DTYA4I (Oct4GiP, 129Ola, Oct4-GFPiresPac transgene)",
                "experiment_set": "4DNESDXUWBD9",
                "experiments": ["4DNEXNL1VDH7", "4DNEX31J4Q7Y", "4DNEXQDT453K", "4DNEXRQ75YRG"],
                "protocol": "in situ Hi-C, DpnII, Giacomo Cavalli lab (Montpellier); mESC GFP+ and G0G1 FACS-sorted pools; 4 experiments; GRCm38",
                "mapping": "GRCm38 (mm10)",
                "publications": ["Multiscale 3D Genome Rewiring during Mouse Neural Development."],
                "steady_state_caveat": "Same lab/protocol/publication as the mNPC primary (Bonev et al. 2017); pools FACS-sorted GFP+ (cycling) and G0/G1 mESC. Set contains a second copy of the processed files under group 'HiC Processing Pipeline - v0.3.0' (mcool 4DNFIZ8PXVYE, 11.34 GB) - either is usable; processed_files copies are listed as primary files.",
                "files": {"mcool": "4DNFIC21MG3U", "hic": "4DNFI4OUMWZ8", "pairs_gz": "4DNFI9MU6OR9",
                          "boundaries_bed_gz": "4DNFI1S7FI1U", "insulation_bw": "4DNFIMVJ2YV3", "compartments_bw": "4DNFI92FVZRB"},
            },
            "alternates": [
                {"label": "A1 - mESC (Oct4-GFP) unsorted, single experiment - closest to an unperturbed bulk mESC population",
                 "source": "4DN", "experiment_set": "4DNESUCLJAZ8", "experiments": ["4DNEXBBP5WX1"],
                 "biosource": "mESC line with Oct4-GFP", "protocol": "in situ Hi-C, DpnII, Cavalli lab (unsorted mESC)",
                 "publications": ["Multiscale 3D Genome Rewiring during Mouse Neural Development."],
                 "files": {"mcool": "4DNFIDA2WGV8", "hic": "4DNFIU8AF5ZY", "boundaries_bed_gz": "4DNFIAHQV11G",
                           "insulation_bw": "4DNFIVV22ROZ", "compartments_bw": "4DNFITLDQ4SV"}},
                {"label": "A2 - R1 mESC, Wei Xie lab (independent source), MboI",
                 "source": "4DN", "experiment_set": "4DNESMXBLGKA", "experiments": ["4DNEX82F5GJ7", "4DNEXK35JIU6"],
                 "biosource": "R1 mESC line", "protocol": "in situ Hi-C, MboI, Wei Xie lab (Tsinghua); 2 experiments",
                 "publications": ["Allelic reprogramming of 3D chromatin architecture during early mammalian development."],
                 "files": {"mcool": "4DNFITHTURR9", "hic": "4DNFI5IAH9H1", "boundaries_bed_gz": "4DNFIHF7EGN9",
                           "insulation_bw": "4DNFI6UMBLD8", "compartments_bw": "4DNFI9685Y2G"}},
            ],
            "not_used": ["4DNESU4Y9CBF (mESC Oct4-GFP G0G1 FACS sorted only; mcool 4DNFI74YHN5W 562 MB, 55M contacts)",
                         "4DNESXI5NKKT (mESC Oct4-GFP GFP+ only; mcool 4DNFITHK5DJL 625 MB, 64M contacts)",
                         "4DN mESC sets ES-E14TG2a / ES-E14 (16 experiments) - not screened in detail; ES-E14 lines are mESC and could be added later"],
        },
        "mNPC": {
            "species": "mouse", "assembly": "mm10 / GRCm38",
            "primary": {
                "source": "4DN Data Portal (4DN-DCIC Hi-C processing pipeline)",
                "biosource": "46C with Sox1-GFP - 4DNSRNTW8KVA (46C mESC with Sox1-GFP-ires-Pac knock-in; in-vitro differentiated neural progenitor cells, biosample_type 'in vitro differentiated cells')",
                "experiment_set": "4DNESJ9SIAV5",
                "experiments": ["4DNEXOPQXJ3G", "4DNEXNPE4ZEU", "4DNEXVBF7QRA", "4DNEXYY2LOHJ"],
                "protocol": "in situ Hi-C, DpnII, Cavalli lab; in-vitro differentiated mouse neural progenitors, GFP+ and G0G1 FACS sorted; 4 experiments; GRCm38",
                "mapping": "GRCm38 (mm10)",
                "publications": ["Multiscale 3D Genome Rewiring during Mouse Neural Development."],
                "steady_state_caveat": "Very deep (5.37B contacts; mcool 21.1 GB; pairs 104.5 GB). Same publication/protocol as the mESC primary and the same publication as the mNPC histone ChIP-seq source used by Soffritto (GSE96107). The primary difference from a 'pure' mNPC map is the GFP+/G0G1 FACS gating.",
                "files": {"mcool": "4DNFIKK3QG34", "hic": "4DNFIHW8NTQX", "pairs_gz": "4DNFINF11PQS",
                          "boundaries_bed_gz": "4DNFIMMHY96D", "insulation_bw": "4DNFIH9WBT2J", "compartments_bw": "4DNFIRPD9QXK"},
            },
            "alternates": [
                {"label": "A1 - mouse NPC control Hi-C (E14 mESC-derived NPCs, ADNP-degron line, untreated control), Arima Hi-C+, mm10",
                 "source": "GEO", "series": "GSE303981", "samples": ["GSM9140141 (NPC_Control_HiC_Rep1)", "GSM9140142 (NPC_Control_HiC_Rep2)"],
                 "protocol": "Arima Genomics Hi-C+ for High Coverage kit; Juicer .hic; mm10",
                 "publications": ["ADNP regulates chromatin architecture and lineage fidelity during neural differentiation (GEO series title)"],
                 "files": [{"name": "GSE303981_NPC_Control_HiC.hic", "url": geo_url("GSE303981", "GSE303981_NPC_Control_HiC.hic"),
                            "size": "1.5G (FTP listing)", "format": "hic", "assembly": "mm10 (per GSM9140142 'Assembly: mm10')"}],
                 "read_path": "download full .hic (1.5 GB) then hictkpy.File(local_path, 50000)"},
                {"label": "A2 - GSE96107 (Bonev et al. 2017) raw: same study as the 4DN mESC/mNPC maps; GEO has only raw reads + ChIP bigWigs, no processed Hi-C matrices",
                 "source": "GEO", "series": "GSE96107", "samples": ["GSM2533845/GSM2533846 (NPC_rep1/rep2, RNA-seq txt)", "GSM2533822-GSM2533825 (gc_npc1-4 tar.gz - Hi-C raw)"],
                 "files": [{"name": "GSE96107_RAW.tar", "url": geo_url("GSE96107", "GSE96107_RAW.tar"), "size": "398G", "format": "tar of raw per-sample archives"}],
                 "note": "NOT directly usable as a matrix. If re-balancing from pairs is ever needed, the 4DN pairs file (4DNFINF11PQS, 104.5 GB) is the same data in a usable format."},
            ],
            "not_used": ["4DN has no other mouse NPC Hi-C experiment (searched all 1988 ExperimentHiC for 'progenitor', 'NPC', 'neural')",
                         "GSE233377 NPC_data.tar.gz (9.4 GB) - mouse NPC single-cell/micro-C-like data from the 'Twins' paper; not validated for bulk cis matrices",
                         "GSE114619 - mouse Capture Hi-C (targeted)"],
        },
    }

    # expand 4DN file accessions into metadata
    def expand(files):
        out = {}
        for k, v in files.items():
            if isinstance(v, str) and v.startswith("4DNF"):
                out[k] = file_meta(v, cache)
            else:
                out[k] = v
        return out

    manifest = {
        "round": 1,
        "generated": "2026-12-22",
        "scope": "Dataset discovery + feasibility for adding Hi-C-derived 1D features to the Transofritto 50 kb bin feature matrices (H1, H9, HCT116, mESC, mNPC). No full downloads performed in this round.",
        "artifacts": {
            "manifest_json": f"{OUTDIR}/DATASETS.json",
            "discovery_md": f"{OUTDIR}/DISCOVERY.md",
            "bin_verification": f"{OUTDIR}/bin_verification.json",
            "primary_probe": f"{OUTDIR}/primary_probe.json",
            "file_metadata_cache": f"{OUTDIR}/file_metadata_cache.json",
            "scripts": [f"{OUTDIR}/scripts/verify_bins.py", f"{OUTDIR}/scripts/verify_mcool_bins.py", f"{OUTDIR}/scripts/build_manifest.py"],
        },
        "sources_queried": {
            "4DN_search_api": "https://data.4dnucleome.org/search/?type=ExperimentHiC&format=json&limit=all (1988 ExperimentHiC records; fields biosample.biosource_summary, experiment_type.display_title, lab.display_title, experiment_sets.accession); experiment sets fetched at /experiment-set-replicates/<acc>/?format=json; files at /files-processed/<acc>/?format=json (open_data_url, md5sum, file_size, genome_assembly)",
            "ENCODE_api": "https://www.encodeproject.org/search/?type=Experiment&assay_title=Hi-C&format=json (only 6 Hi-C experiments: 4 HCT116 RAD21-mAC/auxin (fastq only), 1 GM12878 intact Hi-C, 1 mouse adrenal gland)",
            "GEO": "NCBI eutils esearch/esummary on db=gds + FTP HTTPS directory listings of <GSE>/suppl/ + GSM records (acc.cgi?...&form=text&view=brief)",
            "paper": "/Users/ozgun/Downloads/2025.01.23.634644.full.pdf (Soffritto, text extracted with pypdf: 'hg38 for human and mm10 for mouse'; 2-fraction RT from 4DN; histone ChIP from ENCODE (H1,H9,HCT116,mESC) and GSE96107 (mNPC); 16-fraction RT from GSE137764)",
        },
        "genome_build": {
            "human": "hg38 / GRCh38",
            "mouse": "mm10 / GRCm38",
            "evidence": [
                "Soffritto paper (2025.01.23.634644) Methods: GENCODE gene annotation 'hg38 for human and mm10 for mouse'; GC content computed 'using the hg38 or mm10 reference genome'.",
                "BED bin coordinates fit hg38: human chr1 last bin end 248,900,000 <= hg38 chr1 248,956,422 (hg19 would be 249,250,621 -> bins would extend to ~249.2 Mb); chr22 last bin end 50,750,000 <= hg38 chr22 50,818,468 (hg19 chr22 51,304,566).",
                "BED bin coordinates fit mm10: mouse chr1 last bin end 195,200,000 <= mm10 chr1 195,471,971; chr19 61,150,000 <= 61,431,566.",
                "All 4DN primary mcool files declare GRCh38 / GRCm38 and their 50 kb bin table contains every Soffritto bin (see bin_verification.json, primary_probe.json)."
            ],
        },
        "bin_convention": {
            "n_bins": {k: v["n_csv_rows"] for k, v in binver.items()},
            "bins_are_50kb_non_overlapping": True,
            "csv_date_column": "0-based bin START identical to the BED 'start' column (e.g. H1 chr1 first row date=800000 <-> BED chr1 800000-850000); verified for every chromosome of every cell line (csv_date_equals_bed_start_all_chroms = true).",
            "chromosomes": {"human": "1-22 (no X/Y/MT in CSV)", "mouse": "1-19 (no X/Y/MT in CSV)"},
            "bins_are_a_subset_of_the_full_50kb_tiling": "yes - bins with Repli-seq data only; e.g. H1 chr1 has 4509 bins vs 4980 bins in the 50 kb cooler (all 4509 are present in the cooler)",
            "bin_verification_file": f"{OUTDIR}/bin_verification.json",
        },
        "cell_lines": {},
        "recommended_channel": {},
        "tooling": {},
        "bandwidth": {},
        "risks": [],
    }

    # per-cell assembly of primary + alternates with file metadata
    for cell, spec in SPEC.items():
        p = spec["primary"].copy()
        p["files"] = expand(p["files"])
        pr = probe[cell]
        p["resolutions_in_mcool_bp"] = pr["resolutions_bp"]
        p["mcool_50kb_nnz"] = None
        p["mcool_50kb_contacts_sum"] = None
        alts = []
        for a in spec["alternates"]:
            a2 = dict(a)
            if "files" in a2 and isinstance(a2["files"], dict):
                a2["files"] = expand(a2["files"])
            alts.append(a2)
        manifest["cell_lines"][cell] = {
            "species": spec["species"], "assembly": spec["assembly"],
            "primary": p, "alternates": alts,
            "substitute": spec.get("substitute"),
            "not_used": spec.get("not_used", []),
        }

    # enrich primary stats from the probe
    stats = {  # 50 kb nnz / sum from remote mcool metadata (candidate_mcool_probe.json)
        "H1": {"nnz_50kb": 550217598, "sum_contacts": 3317614789, "nnz_100kb": 300303926, "nnz_25kb": 743355144},
        "H9": {"nnz_50kb": 421296755, "sum_contacts": 2250761655, "nnz_100kb": 249075723, "nnz_25kb": 568817571},
        "HCT116": {"nnz_50kb": 13287656, "sum_contacts": 138999478, "nnz_100kb": 10489696, "nnz_25kb": 16553860},
        "mESC": {"nnz_50kb": 485788110, "sum_contacts": 4255891410, "nnz_100kb": 243697306, "nnz_25kb": 753546403},
        "mNPC": {"nnz_50kb": 825715372, "sum_contacts": 5370123882, "nnz_100kb": 303780345, "nnz_25kb": 1433897377},
    }
    alt_stats = {
        "4DNES2M5JIGV": {"nnz_50kb": 893352404, "sum_contacts": 2525323776},
        "4DNESFSCP5L8": {"nnz_50kb": 113366901, "sum_contacts": 421074702},
        "4DNESNYUNZVF": {"nnz_50kb": 21070816, "sum_contacts": 146584394},
        "4DNESUCLJAZ8": {"nnz_50kb": 34007132, "sum_contacts": 124102212},
        "4DNESMXBLGKA": {"nnz_50kb": 41783450, "sum_contacts": 145220467},
    }
    for cell in manifest["cell_lines"]:
        pc = manifest["cell_lines"][cell]["primary"]
        pc["stats_50kb"] = stats[cell]
        pc["bins_check_50kb"] = probe[cell]["bin_checks_50kb"]
        pc["bins_50kb_columns"] = probe[cell]["bins50_columns"]
        for a in manifest["cell_lines"][cell]["alternates"]:
            es = a.get("experiment_set")
            if es in alt_stats:
                a["stats_50kb"] = alt_stats[es]

    manifest["recommended_channel"] = {
        "primary": {
            "name": "compartment_eigenvector_100kb_v1",
            "family": "A/B compartment eigenvector (PC1 of the cis O/E correlation matrix)",
            "resolution": "100 kb computed, mapped onto the 50 kb bin rows by repeating each 100 kb value onto the two 50 kb bins whose start falls in that 100 kb bin: value(start) = eig[(start // 100000) * 100000].",
            "formula": [
                "1. Per chromosome and cell line: load balanced cis matrix M at 100 kb from the primary mcool (cooler 4DN 'weight' column, cooler.matrix(balance=True).fetch(chrom)); bins with NaN weight (unmappable/masked) are excluded.",
                "2. Expected E(d) = nanmean of balanced counts along each diagonal offset d (d=0..n-1) of that chromosome; O/E_ij = M_ij / E(|i-j|).",
                "3. Mask O/E entries with |i-j| <= 2 (ignore_diags=2, same as cooltools eigs_cis).",
                "4. Keep bins with enough coverage (>=10% finite O/E entries in their row); set remaining NaN to 0, center columns, compute the Pearson correlation matrix C over rows of O/E.",
                "5. Eigen-decompose C (np.linalg.eigh); take the eigenvector with the largest |eigenvalue| (sign is arbitrary); z-score it within the cell line.",
                "6. Orient sign once per chromosome: flip so that corr(eig, gene_density_100kb) > 0, where gene_density_100kb = mean of the existing 50 kb gene_density feature over the two 50 kb bins in the 100 kb bin. (No target_1..16 information is used. QC check: the oriented eigenvector should then have corr > +0.5 with the 2-stage RT feature; observed +0.85 on HCT116 chr1, 100 kb; +0.72 on H9 chr1, 250 kb.)",
                "7. NaN policy: 50 kb bins whose 100 kb parent bin has no eigenvector (masked/centromeric/gap bins) get NaN; also write an integer QC column eig_valid (1/0) = 0. Downstream: fill with per-chromosome median or keep NaN + mask."
            ],
            "why": "Strongest single Hi-C 1D correlate of replication timing (observed r = +0.85 with the 2-stage RT feature on HCT116 chr1 at 100 kb; +0.88 at 250 kb; +0.72 for the 4DN precomputed 250 kb eigenvector on H9 chr1). Feature is computed per chromosome, uses only Hi-C + the existing gene_density feature (no target leakage).",
            "observed_qc": {
                "HCT116_chr1_100kb": {"r_eig_vs_2stage": 0.852, "r_eig_vs_gene_density": 0.461, "valid_bins": 2181, "n_bins_100kb": 2490, "top_abs_eig_frac": 0.010},
                "HCT116_chr1_250kb": {"r_eig_vs_2stage": 0.877, "r_eig_vs_gene_density": 0.547},
                "HCT116_chr1_500kb": {"r_eig_vs_2stage": 0.885, "r_eig_vs_gene_density": 0.603},
                "HCT116_chr1_1Mb": {"r_eig_vs_2stage": 0.882, "r_eig_vs_gene_density": 0.603},
                "H9_chr1_250kb_precomputed_4DN_compartments_bw": {"r_eig_vs_2stage": 0.722, "r_eig_vs_gene_density": 0.575},
                "note": "QC computed on chr1 only, balanced matrices from the primary mcool, sign-oriented by gene density; absolute correlations reported.",
            },
            "resolution_needed": "100 kb balanced cis matrix (available in all 5 primary mcools); 50 kb also available (deep maps: H1/H9/mESC/mNPC) for a 50 kb variant if desired.",
            "sparsity_robustness": "Moderate-high: at 100 kb the correlation matrix aggregates over all cis pixels; even the shallowest primary (HCT116, 139M contacts, 10.5M nnz at 100 kb) yields r=0.85 on chr1. Deeper maps (H1, H9, mESC, mNPC) are far above this. Still noisy near centromeric/masked bins - excluded by the weight-NaN mask.",
            "expected_correlation_with_RT": "+0.5 to +0.85 (Pearson r with 2-stage RT / early-late score); positive = early/active after sign orientation.",
            "edge_cases": "centromeres/gaps -> NaN weight -> excluded -> NaN eigenvector for the affected 100 kb bins (and the 2 50 kb bins inside); chromosome ends -> last partial 100 kb bin fine; mouse chr1 first CSV bin 2,950,000 maps to 100 kb bin starting 2,900,000 (valid); human CSV bins start at multiples of 50 kb (e.g. H1 chr1 800,000 -> 100 kb bin 800,000-900,000, exact); CSV excludes chrX/Y so no X-inactivation compartment issues.",
        },
        "backups": [
            {
                "name": "local_oe_50kb_1Mb_v1",
                "family": "local observed/expected contact score (b)",
                "resolution": "50 kb (exact match to CSV bins)",
                "formula": "per chromosome, balanced 50 kb matrix M; E(d)=nanmean along each diagonal; local_oe(i) = mean over d=1..20 of (M[i,i+d]/E(d)) (i.e. offsets 50 kb..1 Mb, excluding the diagonal); feature = log2(max(local_oe, 1e-3)); sign convention: report as is (expected NEGATIVE correlation with early RT), optionally negate to make 'early-positive'.",
                "why_or_why_not": "Backup: weaker but exactly at 50 kb resolution and extremely robust to sparsity (averages 20 diagonals). Observed on HCT116 chr1: r(local O/E, 2-stage) = -0.155 (n=4329 bins). Useful as a second Hi-C channel if the model can use 2 channels.",
                "sparsity_robustness": "High.",
                "edge_cases": "bins at chromosome ends have fewer offsets (window truncated); NaN rows if bin masked; bins with zero expected -> NaN -> set to per-chromosome median or NaN+mask.",
            },
            {
                "name": "insulation_score_50kb_mean_v1",
                "family": "insulation score / boundary strength (c)",
                "resolution": "5 kb 4DN precomputed insulation score-diamond bigWig -> mean over the 10 5-kb records inside each 50 kb bin",
                "formula": "download the 4DN set-level insulation bigWig (5 kb, 4DNFIUK3UVZX / 4DNFINWCVR6P / 4DNFIMVJ2YV3 / 4DNFIH9WBT2J; HCT116 has no 4DN insulation bw - neither the primary nor the 6 h set, only a compartments bw - so compute insulation from the mcool e.g. cooltools.insulation for HCT116 or drop channel (c) for that cell), value(i) = nanmean of records with bin_start <= pos < bin_start+50000; boundary strength = -insulation (or 1/insulation); optional binary boundary call from the 4DN 'boundaries' bed.gz.",
                "why_or_why_not": "Weakest of the three: observed r(insulation 50kb mean, 2-stage RT) = +0.118 and r(insulation, gene_density)=0.041 on H9 chr1. Keep as third channel / exploratory feature only.",
                "sparsity_robustness": "Very high (precomputed 5 kb tracks are small files, 7.6-8.5 MB).",
                "edge_cases": "uncovered bigWig values -> NaN; mean over a bin can average a TAD boundary with interior -> blurred signal; recommend also keeping a 50 kb min (deepest point) variant if boundary strength is used.",
            },
            {
                "name": "compartment_eigenvector_250kb_precomputed_v1",
                "family": "A/B compartment eigenvector, coarse, zero-compute fallback",
                "resolution": "250 kb 4DN precomputed 'compartments' bigWig (0.2 MB per cell line) -> repeat onto 5 consecutive 50 kb bins",
                "files": {"H1": "4DNFI4C2O47L", "H9": "4DNFI514SFWI", "HCT116": "4DNFIUDME6HK", "mESC": "4DNFI92FVZRB", "mNPC": "4DNFIRPD9QXK"},
                "why_or_why_not": "Cheap sanity check of the computed 100 kb eigenvector and usable as a fallback if mcool download fails. Observed r(250 kb precomputed eigenvector, 2-stage RT) = +0.72 on H9 chr1; coarser than 100 kb and 1 bin -> 5 fields of 50 kb bins.",
                "sparsity_robustness": "n/a (precomputed).",
                "edge_cases": "sign convention of the 4DN eigenvector was positive=active on H9 chr1; verify per cell line by correlating with gene_density before use; NaN at unmapped bins.",
            },
        ],
        "leakage_note": "No channel uses target_1..target_16. Sign orientation uses gene_density (an existing input feature); the 2-stage RT feature is only used as a QC diagnostic (and optionally as an alternative sign orientation - it is also an input feature, not a label). Per-chromosome computation, no genome-wide statistics learned from labels.",
        "naming": "recommend columns: hic_eig100 (primary), hic_eig100_valid (0/1), hic_locoe50, hic_insul50, hic_eig250. Store per-cell-table CSVs in this directory: data/hic/features/{cell}_hic50kb.csv keyed by (chrom, start) = (chrom, date) of the existing CSVs.",
    }

    manifest["tooling"] = {
        "env": "/opt/anaconda3/envs/sago (Python 3.11.12, arm64 macOS)",
        "preinstalled": {"numpy": "1.26.4", "pandas": "2.2.3", "scipy": "1.13.1", "scikit-learn": "1.6.1", "h5py": "3.14.0", "torch": "2.6.0", "requests": "2.32.3"},
        "installed_verified_this_round": {"cooler": "0.12.1", "bioframe": "0.8.0", "hictkpy": "1.4.0", "pybigtools": "0.3.0", "fsspec": "2025.3.2", "aiohttp": "3.14.5", "cooltools": "0.7.1", "pypdf": "installed (for PDF text extraction)"},
        "failed": {
            "hicstraw": "pip install fails on macOS arm64 / CPython 3.11: 'Could not find a version that satisfies the requirement hicstraw (from versions: none)' (no wheel; needs Straw C++ build). NOT used.",
            "pyBigWig": "pip install succeeds but import fails: dlopen libcurl.4.dylib missing in the sago env (Library not loaded: @rpath/libcurl.4.dylib). Replaced by pybigtools 0.3.0 (reads bigWig, verified on the 4DN compartments and insulation bigWigs).",
        },
        "verified_capabilities": {
            "remote_mcool_via_fsspec_h5py": "WORKS: f = fsspec.open(url,'rb',block_size=2**20).open(); h = h5py.File(f,'r'); cooler.Cooler(h['resolutions/50000']) -> chromsizes, bins, matrix(balance=True).fetch('chr1:800000-850000'). Metadata read 3-11 s; a 50 kb chr1 bins fetch ~1.4 s; 100 kb chr1 matrix fetch 2.5 s.",
            "cooler_Cooler_with_httpfile": "cooler.Cooler(HTTPFile) fails (HTTPFile has no .file) -> must wrap with h5py.File and pass the h5py group.",
            "4DN_portal_download_url": "https://data.4dnucleome.org/files-processed/<acc>/@@download/<name> returns HTTP 403 (web app). Use the open_data_url (S3, fourfront-webprod bucket) from the 4DN API file metadata: HTTP 200, Accept-Ranges: bytes.",
            "hictkpy_remote": "hictkpy.File(url, res) does NOT open remote .hic (it appends '::/resolutions/<res>' and validates as a Cooler -> RuntimeError). Use hictkpy on a LOCAL .hic/.mcool after download (assumed to work - to confirm on first GEO .hic download).",
            "geo_ftp_https": "https://ftp.ncbi.nlm.nih.gov/geo/series/... supports HEAD and Range (206), verified on GSE210524 H9 .hic.",
            "pybigtools": "reads 4DN bigWigs; 4DN 'compartments' bigWig is 250 kb resolution; 4DN 'insulation score-diamond' bigWig is 5 kb resolution (verified for H1, H9, HCT116, mESC, mNPC set files).",
            "cooltools": "0.7.1 installed (optional cross-check of our eigs_cis-style implementation).",
        },
    }

    prim_bytes = sum(probe[c]["primary_mcool"]["file_size"] for c in probe)
    manifest["bandwidth"] = {
        "measured_2026_12_21_22": {
            "s3_single_range_2MB": "2,097,152 B in 1.42 s = 1.48 MB/s (includes TLS setup)",
            "s3_single_range_16MB": "16,777,216 B in 2.24 s = 7.49 MB/s",
            "s3_four_parallel_ranges_8MB": "each 8,000,000 B in 1.8-2.1 s = 3.9-4.3 MB/s per connection, aggregate ~17 MB/s",
            "geo_ftp_https_range_2MB": "2,097,152 B in 1.13 s = 1.86 MB/s (small range; TLS dominated)",
        },
        "primary_mcool_bytes_total": int(prim_bytes),
        "primary_mcool_GB_total": round(prim_bytes / 1e9, 2),
        "estimated_download_time": {
            "single_stream_7.5MBps_hours": round(prim_bytes / 7.5e6 / 3600, 2),
            "four_parallel_17MBps_hours": round(prim_bytes / 17e6 / 3600, 2),
            "per_cell_single_stream_min": {c: round(probe[c]["primary_mcool"]["file_size"] / 7.5e6 / 60, 1) for c in probe},
            "per_cell_four_parallel_min": {c: round(probe[c]["primary_mcool"]["file_size"] / 17e6 / 60, 1) for c in probe},
        },
        "disk_free_GiB_at_start": 96,
        "auxiliary_files_note": "4DN boundaries/insulation/compartments bw+bed files are 0.2-8.5 MB each; total < 35 MB for all 5 cell lines.",
        "not_required": ".hic files (4-29 GB) and .pairs.gz files (2-105 GB) are NOT needed if the mcool path is used; keep as alternates/integrity backups only.",
    }

    manifest["risks"] = [
        "H9: no wild-type undifferentiated H9 hESC Hi-C exists on 4DN; primary is an isogenic H9 line with a MYL2-H2B-GFP knock-in (4DNES1INHSG7). WT H9 hESC maps exist on GEO (GSE210524, GSE105028) but as .hic without mcool/pipeline metadata.",
        "HCT116: the 4DN primary is shallow (139M contacts, 13.3M nnz at 50 kb, 1 replicate) and the 4DN biosource/experiment description references an auxin-inducible degron at 0 h; deeper WT alternatives are GEO GSE310051 (5.6 GB .hic) or ENCODE intact Hi-C (21-45 GB .hic).",
        "mNPC primary is 21.1 GB (mcool) and mESC primary is 12.6 GB; together with H1 (10.9 GB) and H9 (8.8 GB) the total is ~53.8 GB. Disk free is 96 GiB - fits but should be checked before starting and files can be deleted after feature CSV generation (features are ~50k rows x 5 columns per cell).",
        "4DN processed files come in two pipeline versions for the mouse sets (default processed_files and 'HiC Processing Pipeline - v0.3.0' duplicates, slightly smaller). Use processed_files copies consistently; do not mix.",
        "mcool HDF5 groups are not byte-contiguous -> no partial download of just the 50/100 kb group; either full mcool download or remote streaming (verified working but slower).",
        "hictkpy cannot open remote .hic; GEO .hic alternates must be downloaded fully before reading.",
        "Sign of eigenvector/eigenvalue is arbitrary (largest |eigenvalue| can be negative) -> always orient per chromosome via gene_density (and QC against 2-stage RT).",
        "Soffritto bin list is a filtered subset of the 50 kb tiling (Repli-seq availability); the eigenvector/O-E features exist for all of them because the underlying coolers contain the full 50 kb tiling (spot-checked all bed bins of chr1+chr22/chr19 for all 5 primaries: 100% present).",
    ]

    with open(CACHE, "w") as fh:
        json.dump(cache, fh, indent=1)
    with open(OUT, "w") as fh:
        json.dump(manifest, fh, indent=1)
    print("wrote", OUT, os.path.getsize(OUT), "bytes;", len(cache), "4DN files in cache")


if __name__ == "__main__":
    main()
