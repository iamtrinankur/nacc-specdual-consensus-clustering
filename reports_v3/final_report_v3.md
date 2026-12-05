# Final Report (Master Prompt 3): Diagnosis, SpecDual-EC Design & Prospective Held-Out Evaluation (`reports_v3/final_report_v3.md`)

**Date:** 2026-12-05  
**Scope:** Autonomous execution of Master Prompt 3 (Phases 1–8) — Root-cause diagnosis of old NACC non-generalization, design & SHA-256 code freeze of **`SpecDual-EC`**, and prospective evaluation against 9 established & modern baselines (`sc3_bulk`, `safe_hc`, `spectral`, `agglomerative`, `gmm`, `monti_cc`, `kmeans`, `cohirf`, `hdbscan`) plus 3 matched ablations across **19 brand-new held-out cohorts** under both **Oracle `K`** and **Estimated `K`**.

---

## 1. Executive Summary

Master Prompt 2 established that the earlier `NACC_V6_hybrid` pipeline did not generalize from 8 development datasets (`0.395` ARI) to 15 held-out datasets (`0.201` ARI, Friedman `p = 0.2350`), with only the `V6`-vs-`V4` weighted-consensus step surviving multiple-testing correction (`p_Holm27 = 0.0080`). In Master Prompt 3:
1. **Causal Diagnosis (`n = 23` Development Cohorts, `reports_v3/phase2_diagnosis.md`):** Wrapper GA/PSO optimization of `F(W)` (`V2 -> V3`) actively **anti-correlated with true ARI on losing omics** (`mean Spearman = -0.113`, `dlbcl = -0.399`, `gli = -0.280`). Meanwhile, a faithful bulk adaptation of `sc3_bulk` ranked **#1 under Oracle `K` (`0.3054` dev ARI)** by isolating sparse/heavy-tail spectral modes via Pearson/Spearman Graph Laplacians (`synth_sparse_highdim = 0.9332`, `synth_highdim_tnoise = 0.8397`), yet collapsed under **Estimated `K` (`0.1938` ARI, `|k_found - K| = 6.783`)** and lost heavily on feature-diluted arrays (`lung = 0.1978` vs `NACC_V6_filter = 0.5808`; `srbct = 0.0341` vs `0.4172`) and scale-skewed `wdbc` (`0.2433` vs `spectral = 0.7608`).
2. **Designed & Frozen Solution (`SpecDual-EC`, SHA-256 Frozen Prior to Held-Out Access):** Replaced GA/PSO `F(W)` with **analytical MAD/dispersion feature screening + winsorization**, introduced a **dual-scale spectral portfolio** (global RBF Laplacians across `[d_mid, d_hi]` + self-tuning mutual-kNN Laplacians on Euclidean/Cosine at `[k, k+2]` + screened PCA-Ward), added floored intrinsic-space `w_m + D_H` consensus weighting (`0.70*softmax + 0.30/M`), and implemented cached **PAC + fixed-geometry Silhouette `K` selection**. After a single authorized Phase 4 redesign resolved a `d=k` spectral blind spot on sparse/heavy-tail modes, `SpecDual-EC` (`C4`, selected strictly by unlabeled stability) led all 12 comparators on the `23` development datasets (`0.3617` Oracle ARI, `0.3600` Est-`K` ARI) and was cryptographically frozen in `reports_v3/prereg.md` before acquiring any held-out dataset.
3. **Prospective Held-Out Validation (`n = 19` Brand-New Cohorts, `4,940` Primary Runs, `reports_v3/phase6_heldout.md`):**
   - **Under Oracle `K`:** `specdual_ec` achieved **`0.5634` mean ARI (`#1` mean Friedman rank `5.58`)** across all 19 held-out datasets (`Friedman chi2 = 45.5122, p = 8.42e-06`), outperforming **all 9 baselines** (`safe_hc = 0.5549`, `sc3_bulk = 0.5183`, `agglomerative = 0.4794`, `kmeans = 0.4706`, `monti_cc = 0.4558`, `gmm = 0.4499`, `spectral = 0.3391`, `hdbscan = 0.1286`, `cohirf = 0.0857`), with `p_holm_9 < 0.01` over `hdbscan` (`0.0025`), `cohirf` (`0.0063`), and `spectral` (`0.0068`).
   - **Under Estimated `K` (`n_clusters=None`):** `specdual_ec` held **`0.5695` mean ARI (`0.5893` NMI, `|k_found - K| = 1.379`)** (`Friedman p = 8.96e-11`), decisively **`better`** (`p_holm_9 < 0.01`) than `sc3_bulk` (`0.2340, p_holm9 = 0.0071`), `gmm` (`0.2224, p_holm9 = 0.0085`), `cohirf` (`0.0706, p_holm9 = 0.0011`), and `hdbscan` (`0.1286, p_holm9 = 0.0016`), and **`~2.9x` faster than `safe_hc` (`7.41s` vs `21.62s`)**. Across the combined `n = 42` cohort, `specdual_ec` is statistically **`better`** than **`8` of `9` baselines** under Estimated `K`.
   - **Downstream & Robustness Validation:** `specdual_ec` achieved the **highest 5-fold CV cluster-learnability macro F1 (`0.9197`)** across `KNN-5`/`RF-50`/`LinearSVC` (`0.5095` OOF true-label ARI), and ranked **#1 on `4 / 6` held-out perturbation types** (`outliers = 0.5417`, `norm_scale = 0.4779`, `t_noise = 0.4747`, `batch_shift = 0.2217`) while trailing `safe_hc` on `gaussian` (`0.4211` vs `0.4502`) and heavy `dropout` (`0.3236` vs `0.4690`).
   - **Honest Negative/Null Ablation Result:** Matched held-out ablations confirmed that **non-Euclidean spectral views** (`+0.0921` Oracle, `+0.0600` Est-`K`, `p_holm12 = 0.0335` Est-`K`, `p_holm12 = 0.0049` Combined Oracle) and **analytical MAD/dispersion screening** (`+0.0423` Oracle, `+0.0462` Est-`K`) drive generalization, **whereas the extra `w_m + D_H` partition weighting step was practically equivalent/null against uniform averaging (`specdual_uniform`: `0.5676` Oracle / `0.5812` Est-`K`, `p_raw = 0.523 / 0.275`)**. We recommend `specdual_uniform` alongside `specdual_ec` as an even simpler parity baseline.

---

## 2. Phase-by-Phase Synthesis

- **Phase 1 (`reports_v3/phase1_baselines.md`):** Verified canonical literature (`SC3`, `SAFE`, `Monti CC`, `CoHiRF arXiv:2502.00380`, `HDBSCAN`) and implemented all 9 comparators under `src/newalgo/baselines_v3.py` supporting both Oracle `K` and Estimated `K`.
- **Phase 2 (`reports_v3/phase2_diagnosis.md`):** Evaluated all 9 baselines on the `23` development datasets (`3,105` runs) and tested `D1–D5`. Proved `F(W)` inverse correlation on losing omics (`-0.113` Spearman) and `sc3_bulk`'s complementary strength (`0.3054` Oracle) vs MP `estK` collapse (`|err| = 6.783`) and dilution losses.
- **Phase 3 (`reports_v3/phase3_design.md`, `gaps_v3/verification_log.md`):** Audited 2023–2026 literature (`PySimi`, `Zhang et al. 2026`, `CEDR`, `DIVI`, `CoHiRF`, `RAP`), scored 4 candidates under `gaps/ranking.md` rubric (`0.35*N + 0.25*F + 0.15*T + 0.25*C`), and selected `SpecDual-EC` (`8.43`) + 3 targeted ablations.
- **Phase 4 (`reports_v3/phase4_development.md`):** Implemented `SpecDualEC` (`src/newalgo/specdual_ec.py`), executed the single permitted stop-rule redesign (`v1 0.2308 -> v2 0.3617`), selected config `C4` (`screen_gamma=0.8, alpha_dissim=0.30, beta_weight=1.5, average linkage`) strictly via unlabeled consensus score (`0.6881`), and ranked #1 across all 23 dev datasets and all 6 dev perturbation curves.
- **Phase 5 (`reports_v3/prereg.md`, `tests/test_prereg_v3_hashes.py`):** Locked dataset inclusion criteria (`15` OpenML biomedical/molecular + `4` synthetic), statistical protocol, and SHA-256 digests prior to held-out data download.
- **Phase 6 (`reports_v3/phase6_heldout.md`):** Executed all 19 held-out datasets × 13 methods × 10 seeds under Oracle `K` and Estimated `K` (`4,940` runs), `741` downstream CV models, `2,160` perturbation runs, Friedman/Nemenyi/Holm tests, blocked bootstraps, and power curves.
- **Phase 7 (`reports_v3/phase7_analysis.md`):** Delivered 11 subgroup breakdowns, formal preregistered verdicts per comparator, failure diagnostics, and fresh 2025–2026 OpenAlex novelty verification (`V6–V7`).

---

## 3. Practical Guidance & When Not to Use `SpecDual-EC`

- **Use `SpecDual-EC` (or simpler `SpecDual-Uniform`)** on high-dimensional gene/protein expression arrays (`p = 500..60,000`), multi-class molecular cohorts (`K >= 3`), heavy-tailed measurements (`kurtosis_q95 >= 10`), unknown `K` discovery (`n_clusters=None`), or settings with multiplicative sample-scaling / extreme outliers.
- **Prefer faster/simpler baselines or specialized methods** when:
  - Dataset is very large (`n > 3,000`) and quadratic `O(n^2)`/`O(n^3)` matrix operations are too slow (use anchor-bipartite `NACC_Scalable` or `KMeans` / `CoHiRF`).
  - Features are dense low-dimensional binary/ordinal tabular descriptors (`qsar_biodeg`, `mol_promoters`), where `agglomerative`/`kmeans` can outperform correlation-based spectral transformations.
  - Heavy random feature dropout (`>= 30%–45%`) occurs simultaneously with low signal, where SNN-based `safe_hc` retained higher held-out ARI (`0.469` vs `0.324`).
  - Technical batches are strongly confounded with subtype axes without explicit batch adjustment (`batch_shift` degrades all un-adjusted methods to `~0.14–0.22` ARI).

---

## 4. Reproducibility & File Index (`v3`)

- **Frozen Code & Algorithm Card:** `src/newalgo/specdual_ec.py`, `src/newalgo/baselines_v3.py`, `docs_v3/algorithm_card.md`, `docs_v3/baseline_cards.md`.
- **Held-Out Data:** `data_v3/download_and_prepare_v3.py`, `data_v3/loader_v3.py`, `data_v3/dataset_cards_v3.md`, `data_v3/datasets_v3.csv`.
- **Experiments & Integrity:** `experiments_v3/run_phase2_diagnosis.py`, `run_phase4_dev.py`, `run_phase6_heldout.py`, `run_all.py`, `verify_results_integrity_v3.py`, `export_v3_pdfs.py`.
- **Results & Figures:** `results_v3/raw/*.csv`, `results_v3/aggregated/*.csv`, `results_v3/aggregated/*.json`, `results_v3/figures/fig1..fig5.png`.
- **Reports (Markdown + PDF):** `reports_v3/phase1_baselines.md`..`phase7_analysis.md`, `prereg.md`, `paper_outline.md`, `final_report_v3.md`, `PROGRESS.md`, `deviations.md`.
