# Round 3 commands (OPENBLAS_NUM_THREADS=1)
python data/hic/scripts/hic_features_eig50.py --cell H1 --kind mcool --path data/hic/raw/H1/4DNFI82R42AD.mcool --norm weight --species human
python data/hic/scripts/hic_features_eig50.py --cell H9 --kind hic --path data/hic/raw/H9/GSE210524_H9.rep2rep3_allValidPairs.shuf522269193.hic --norm KR --species human
python data/hic/scripts/hic_features_eig50.py --cell HCT116 --kind hic --path data/hic/raw/HCT116/GSE310051_STRS_HCT116_WT_control_0h_megaMap_inter_30.hic --norm KR --species human
python data/hic/scripts/hic_features_eig50.py --cell mESC --kind mcool --path data/hic/raw/mESC/4DNFIC21MG3U.mcool --norm weight --species mouse
python data/hic/scripts/hic_features_eig50.py --cell mNPC --kind mcool --path data/hic/raw/mNPC/4DNFIKK3QG34.mcool --norm weight --species mouse
python data/hic/scripts/assemble_eig50.py
