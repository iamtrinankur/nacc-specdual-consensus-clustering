# Manuscript Outline: Dual-Scale Feature-Screened Multi-Metric Spectral Consensus (`reports_v3/paper_outline.md`)

**Working Title:** *Why Perturbation-Wrapper Feature Optimization Fails on Low-Signal Omics—and How Dual-Scale Screened Spectral Consensus Recovers Generalization Across Unseen Biomedical Cohorts*

---

## 1. Abstract (~220 words, Strictly Verified Evidence)
- **Context:** Ensemble clustering for high-dimensional biomedical expression data (`p >> n`) frequently relies on perturbation stability wrappers or single-bandwidth spectral transformations that either overfit noisy Euclidean centroids (`NACC`) or suffer catastrophic cluster-count (`K`) over-estimation (`SC3`, Marchenko-Pastur `|k_err| = 6.78`).
- **Methods:** From causal failure diagnostics across 23 development datasets, we replace `F(W)` metaheuristic search with analytical MAD/dispersion feature screening and introduce **SpecDual-EC**, pairing global RBF Laplacians across extended eigenvector bands (`d_mid..d_hi`) with self-tuning mutual-kNN Laplacians (`d_k..d_k+2`) across Euclidean, Pearson/Cosine, and Spearman views, plus single-pass cached PAC + fixed-geometry Silhouette `K` selection. All code and hyperparameters were frozen with SHA-256 hashes prior to acquiring **19 brand-new held-out cohorts** (15 real OpenML biomedical/molecular datasets up to `p = 61,359`, plus 4 controlled synthetic suites; `4,940` primary runs + `741` CV evaluations + `2,160` perturbation runs).
- **Results:** On the `19` held-out datasets, `SpecDual-EC` leads all 9 baselines under both **Oracle `K` (`0.5634` ARI vs `safe_hc 0.5549`, `sc3_bulk 0.5183`, `spectral 0.3391`, Friedman `p = 8.42e-06`)** and **Estimated `K` (`0.5695` ARI vs `safe_hc 0.5335`, `sc3_bulk 0.2340 p_holm9 = 0.0071`, `gmm 0.2224 p_holm9 = 0.0085`, Friedman `p = 8.96e-11`)**, while ranking #1 on 4/6 held-out stress perturbations and achieving `0.9197` 5-fold CV macro F1. Crucially, held-out ablations validate non-Euclidean spectral diversity (`+0.0921` Oracle / `+0.0600` Est-`K`) and analytical screening (`+0.0423` / `+0.0462`), while exposing a null difference between error-weighted `w_m + D_H` consensus and simpler uniform averaging (`SpecDual-Uniform`: `0.5676` / `0.5812` ARI).

---

## 2. Paper Structure & Key Figures/Tables
1. **Introduction & Motivation:** Gap between optimistic small-cohort development gains (`n = 8`) and prospective held-out non-generalization (`n = 15`, `p = 0.2350`), framing the need for diagnostic-led redesign + cryptographic preregistration.
2. **Causal Diagnosis (`n = 23` Development Benchmark):**
   - Table 1 (`reports_v3/phase2_diagnosis.md`): Inverse Spearman correlation (`-0.113`) between `KMeans` wrapper fitness `F(W)` and ground-truth ARI on `dlbcl`/`gli`/`ovarian`.
   - Complementary failure diagnosis of `sc3_bulk`: `d_mid..d_hi` signal isolation (`1.000` ARI) vs `d=k` failure (`0.000`), unweighted dilution (`lung, srbct`), and MP `est-K` over-splitting (`k_found = 9.65`).
3. **Methodology (`SpecDual-EC` & Matched Ablations):**
   - Formal equations for MAD/dispersion screening, dual-scale global+local Laplacians, floored consensus weighting, and single-pass PAC+geometry `est-K` (`docs_v3/algorithm_card.md`).
4. **Experimental Design & Preregistration (`reports_v3/prereg.md`):**
   - SHA-256 frozen artifacts (`tests/test_prereg_v3_hashes.py`), 19 brand-new cohorts (`data_v3/dataset_cards_v3.md`), 9 diverse baselines including `SC3`, `SAFE`, `CoHiRF` (2025), `Monti CC`, and `HDBSCAN`.
5. **Results & Discussion (`reports_v3/phase6_heldout.md` & `phase7_analysis.md`):**
   - *Figure 1 & 2:* Held-Out Oracle vs Est-`K` bar chart (`fig1`) and Nemenyi CD rank diagram (`fig2`).
   - *Table 2 & Figure 3:* Paired Wilcoxon + Holm-Bonferroni (`m=9`, `m=12`, `m=24`), dataset/blocked bootstrap CIs (`fig3`), combined `n = 42` power analysis (`8/9` significant Est-`K` wins).
   - *Figure 4 & 5:* Held-out perturbation curves (`fig4`) and 10-regime subgroup heatmap (`fig5`).
   - *Honest Negative & Failure Section:* Reporting `SpecDual-Uniform` equivalence, outcome-label mismatch (`chemo_taxane`), dense tabular limitations (`qsar_biodeg`), and heavy random dropout trade-off (`safe_hc`).
6. **Conclusion & Open Problems:** Multi-factor real-world batch removal (`bladderbatch`) and sub-quadratic `O(n)` anchor scaling of dual-scale spectral operators remain open future directions.
