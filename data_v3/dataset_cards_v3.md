# Phase 6 Held-Out Dataset Cards (`data_v3/dataset_cards_v3.md`)

Total brand-new held-out datasets acquired strictly under `reports_v3/prereg.md`: **19** (`15` real biomedical/molecular + `4` synthetic).

| Dataset | Kind | Source & ID | License | `n` | `p` | `K` | Imbalance | Domain & Preprocessing |
| :--- | :---: | :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| `lymphoma9` | real | OpenML (did=45095) / Alizadeh et al. | Public | 96 | 4026 | 9 | 23.00 | Lymphoma 9-subtype gene expression (median_imputed; std_scaled_at_load) |
| `mice_protein` | real | OpenML (did=40966) / Higuera et al. (2015) | Public | 1080 | 83 | 8 | 1.43 | Mouse cortex protein expression (8-class) (dropped_id_cols=1; one_hot_cats=3; median_imputed; std_scaled_at_load) |
| `chemo_taxane` | real | OpenML (did=1085) | Public | 159 | 61359 | 2 | 1.48 | Anthracycline/Taxane breast cancer microarray (std_scaled_at_load) |
| `ap_colon_lung` | real | OpenML (did=1126) / GEMLeR | Public | 412 | 10935 | 2 | 2.27 | Colon vs Lung transcriptomics (dropped_id_cols=1; std_scaled_at_load) |
| `ap_ovary_lung` | real | OpenML (did=1140) / GEMLeR | Public | 324 | 10935 | 2 | 1.57 | Ovary vs Lung transcriptomics (dropped_id_cols=1; std_scaled_at_load) |
| `ap_ovary_kidney` | real | OpenML (did=1149) / GEMLeR | Public | 458 | 10935 | 2 | 1.31 | Ovary vs Kidney transcriptomics (dropped_id_cols=1; std_scaled_at_load) |
| `ap_prostate_ovary` | real | OpenML (did=1152) / GEMLeR | Public | 267 | 10935 | 2 | 2.87 | Prostate vs Ovary transcriptomics (dropped_id_cols=1; std_scaled_at_load) |
| `ap_prostate_lung` | real | OpenML (did=1155) / GEMLeR | Public | 195 | 10935 | 2 | 1.83 | Prostate vs Lung transcriptomics (dropped_id_cols=1; std_scaled_at_load) |
| `ap_lung_kidney` | real | OpenML (did=1163) / GEMLeR | Public | 386 | 10935 | 2 | 2.06 | Lung vs Kidney transcriptomics (dropped_id_cols=1; std_scaled_at_load) |
| `ap_breast_prostate` | real | OpenML (did=1122) / GEMLeR | Public | 413 | 10935 | 2 | 4.99 | Breast vs Prostate transcriptomics (dropped_id_cols=1; std_scaled_at_load) |
| `ap_breast_kidney` | real | OpenML (did=1158) / GEMLeR | Public | 604 | 10935 | 2 | 1.32 | Breast vs Kidney transcriptomics (dropped_id_cols=1; std_scaled_at_load) |
| `lung_gse31210` | real | OpenML (did=1412) / Okayama et al. | Public | 226 | 23 | 2 | 5.46 | Lung adenocarcinoma GSE31210 biomarkers (one_hot_cats=2; std_scaled_at_load) |
| `ecoli` | real | OpenML (did=39) / UCI E. coli | Public | 336 | 7 | 8 | 71.50 | Protein localization sequences (std_scaled_at_load) |
| `qsar_biodeg` | real | OpenML (did=1494) / Mansouri et al. | Public | 1055 | 41 | 2 | 1.96 | Molecular QSAR biodegradability descriptors (std_scaled_at_load) |
| `mol_promoters` | real | OpenML (did=164) / UCI Promoter DNA | Public | 106 | 228 | 2 | 1.00 | Bacterial DNA promoter nucleotide positions (dropped_id_cols=1; one_hot_cats=57; std_scaled_at_load) |
| `synth_v3_sparse` | synthetic | data_v3/synthetic_v3.py | Generated (MIT/Repo) | 220 | 1200 | 4 | 1.75 | synth_v3_sparse (synthetic_raw; std_scaled_at_load) |
| `synth_v3_heavytail` | synthetic | data_v3/synthetic_v3.py | Generated (MIT/Repo) | 210 | 700 | 3 | 1.00 | synth_v3_heavytail (synthetic_raw; std_scaled_at_load) |
| `synth_v3_imbalanced` | synthetic | data_v3/synthetic_v3.py | Generated (MIT/Repo) | 240 | 500 | 5 | 6.00 | synth_v3_imbalanced (synthetic_raw; std_scaled_at_load) |
| `synth_v3_nonlinear` | synthetic | data_v3/synthetic_v3.py | Generated (MIT/Repo) | 200 | 120 | 3 | 1.08 | synth_v3_nonlinear (synthetic_raw; std_scaled_at_load) |
