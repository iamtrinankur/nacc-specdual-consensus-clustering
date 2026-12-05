# Held-Out & External Batch Dataset Cards (`data_v2/`)

All held-out datasets were selected via preregistered metadata rules (`reports_v2/prereg.md`) prior to any clustering evaluation and preprocessed identically to `data/download_and_prepare.py` (median imputation, zero-variance column removal, `StandardScaler` at load time).

## 1. Held-Out Part A/B/C Datasets (`n_held = 15`)

| Name | Source | License | $n$ | $p$ | $K$ | $p/n$ | Missing Imputed | Domain / Notes |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `breast_vantveer` | OpenML (did=45085) / van 't Veer et al. (2002) | Public | 97 | 24188 | 2 | 249.361 | 0 | Breast cancer microarray (24,481 genes) |
| `cns` | OpenML (did=45086) / Pomeroy et al. (2002) | Public | 60 | 7129 | 2 | 118.817 | 0 | CNS embryonal tumor microarray |
| `dlbcl` | OpenML (did=45088) / Shipp et al. (2002) | Public | 77 | 5469 | 2 | 71.026 | 0 | Diffuse large B-cell lymphoma microarray |
| `gli` | OpenML (did=45089) / Nutt et al. (2003) | Public | 85 | 22283 | 2 | 262.153 | 0 | Glioma gene expression microarray |
| `lymphoma3` | OpenML (did=45094) / Alizadeh et al. (2000) | Public | 66 | 4026 | 3 | 61.0 | 12269 | Lymphoma 3-subtype gene expression |
| `mll` | OpenML (did=45097) / Armstrong et al. (2002) | Public | 72 | 12582 | 3 | 174.75 | 0 | Mixed-lineage leukemia 3-class microarray |
| `ovarian` | OpenML (did=45098) / Petricoin et al. (2002) | Public | 253 | 15154 | 2 | 59.897 | 0 | Ovarian SELDI-TOF proteomic spectra |
| `prostate` | OpenML (did=45099) / Singh et al. (2002) | Public | 102 | 12600 | 2 | 123.529 | 0 | Prostate cancer gene expression microarray |
| `smk` | OpenML (did=45100) / Spira et al. (2007) | Public | 187 | 19993 | 2 | 106.914 | 0 | Smoker bronchial airway gene expression |
| `arcene` | OpenML (did=1458) / Guyon et al. NIPS 2003 | Public | 200 | 9961 | 2 | 49.805 | 0 | Cancer mass-spectrometry proteomics (with distractor probes) |
| `dermatology` | OpenML (did=35) / UCI Dermatology (Guvenir et al. 1998) | Public | 366 | 34 | 6 | 0.093 | 8 | Clinical dermatology 6-class diagnosis |
| `parkinsons` | OpenML (did=1488) / UCI Parkinsons (Little et al. 2007) | Public | 195 | 22 | 2 | 0.113 | 0 | Biomedical voice dysphonia measurements |
| `synth_highdim_tnoise` | Generated via data_v2/synthetic_v2.py (synth_highdim_tnoise) | MIT (Project-generated) | 200 | 600 | 4 | 3.0 | 0 | Controlled synthetic held-out (synth_highdim_tnoise) |
| `synth_imbalanced_omics` | Generated via data_v2/synthetic_v2.py (synth_imbalanced_omics) | MIT (Project-generated) | 205 | 400 | 4 | 1.951 | 0 | Controlled synthetic held-out (synth_imbalanced_omics) |
| `synth_nonlinear_manifold` | Generated via data_v2/synthetic_v2.py (synth_nonlinear_manifold) | MIT (Project-generated) | 210 | 250 | 3 | 1.19 | 0 | Controlled synthetic held-out (synth_nonlinear_manifold) |

## 2. External Real Multi-Batch Dataset (Reserved for Part B3 & Part C1)

- **`bladderbatch`:** Leek et al. (2010) Bioconductor bladderbatch via brentp/combat.py mirror (Artistic-2.0 / Bioconductor public benchmark); $n=57$, $p=22283$, $K=3$ cancer classes (`Normal`, `Cancer`, `Biopsy`), $5$ technical batches (`batch` 1–5). Preprocessing: Affymetrix expression matrix aligned to sample metadata, zero-variance check (0 removed), `StandardScaler` at load time.
