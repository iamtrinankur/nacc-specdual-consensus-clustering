# Research Gap Scoring & Prioritization Rubric (`G1`–`G9`)

Every candidate gap from [candidates.md](file:///c:/Users/trina/Downloads/FINAL%20YEAR%20PROJECT/gaps/candidates.md) is scored on a `[1, 10]` scale after independent search verification ([verification_log.md](file:///c:/Users/trina/Downloads/FINAL%20YEAR%20PROJECT/gaps/verification_log.md)) and Phase 5–6 empirical diagnostics ([comparative_analysis.md](file:///c:/Users/trina/Downloads/FINAL%20YEAR%20PROJECT/reports/comparative_analysis.md)).

## Rubric Weights
- **Novelty (`0.35`):** Extent to which the gap remains open/unsolved in 2025–2026 literature (`Already Addressed` gaps capped at $\le 2$).
- **Feasibility (`0.25`):** Implementability cleanly within `src/improvements/` without external GPUs, heavy deep-learning frameworks, or supervised labels.
- **Complexity / Tractability (`0.15`):** Clean algorithmic modularity and deterministic runtime compatibility with 5+ dataset validation.
- **Expected Empirical Contribution (`0.25`):** Direct leverage over quantified Phase 5–6 NACC failures (`synth_sparse_highdim`, `synth_batch_shift`, `outliers` collapse, fixed Core/Halo calibration, fingerprint uncertainty).

$$\text{Weighted Score} = 0.35 \cdot \text{Novelty} + 0.25 \cdot \text{Feasibility} + 0.15 \cdot \text{Tractability} + 0.25 \cdot \text{Contribution}$$

---

## Scored Comparison Table

| Rank | Gap | Status | Novelty (0.35) | Feasibility (0.25) | Tractability (0.15) | Contribution (0.25) | Weighted Score | Shortlisted? |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **1** | **G6** — Multimodal BC/Otsu Priors & Pareto Multi-Objective GA/PSO Feature Opt | Partially Addressed | 8.5 | 9.5 | 8.5 | 9.5 | **9.00** | **Yes (#1)** |
| **2** | **G5** — Unsupervised Batch-Deconfounded Consensus (No Batch Labels) | Partially Addressed | 9.0 | 8.5 | 8.0 | 9.5 | **8.85** | **Yes (#2)** |
| **3** | **G4** — Perturbation-Calibrated Adaptive Core/Halo & Outlier-Shielded Consensus *(jointly addresses G9)* | Partially Addressed | 8.0 | 9.0 | 8.5 | 9.5 | **8.70** | **Yes (#3)** |
| **4** | **G7** — Bootstrap Confidence-Interval Reliability Fingerprints | **Genuinely Unresolved** | 9.5 | 9.0 | 9.0 | 7.0 | **8.68** | **Yes (#4)** |
| **5** | **G9** — Standalone Outlier-Shielded Consensus *(co-addressed via #3 G4)* | Partially Addressed | 7.5 | 9.0 | 8.5 | 9.0 | **8.40** | Merged into #3 |
| **6** | **G3** — Jointly Learned Partition Reliability $w_m$ & Sample Stability $R_m$ | Partially Addressed | 7.5 | 7.5 | 7.0 | 6.5 | **7.18** | No |
| **7** | **G8** — Core/Halo Weighting in Downstream Classification | Partially Addressed | 6.5 | 9.0 | 8.5 | 4.5 | **6.93** | No |
| **8** | **G2** — Scalable Anchor/Hypergraph Consensus | Already Addressed (`YACHT`, `DREAM`, `FastEnsemble`) | 2.0 | 7.0 | 6.0 | 5.0 | **4.60** | **Excluded** |
| **9** | **G1** — Conformal Prediction Sets for Clustering | Already Addressed (`arXiv:2604.03488`, `2606.00436`) | 2.0 | 6.5 | 6.0 | 5.5 | **4.60** | **Excluded** |

---

## Shortlisted Top 4 Gaps for Phase 8 Implementation & Validation

1. **`G6` (`src/improvements/pareto_feature_opt.py`):** Replace univariate `(q90-q10)/mad` pre-screening + scalarized `F(W)` with complementary multimodal statistical priors (`DIVI` tail contrast, winsorized Bimodality Coefficient, 1D Otsu between-class variance ratio) and NSGA-style Pareto non-dominated multi-objective ranking over `(Stability, Separation, 1 - NoiseSensitivity, Coverage)`.
2. **`G5` (`src/improvements/batch_deconfound.py`):** Detect dense rank-1 global nuisance components unsupervisedly via singular value gap ($v_1/v_2$), loading participation ratio, and residual multimodal separation gain (`Calinski-Harabasz / Silhouette` increase after PC1 projection) without batch labels.
3. **`G4` + `G9` (`src/improvements/adaptive_outlier_consensus.py`):** Combine multivariate $k$-NN median-distance MAD outlier shielding during base/consensus fitting (preventing high-D gross outliers from capturing centroids while reassigning them afterward) with quantile/dispersion-calibrated adaptive Core/Halo thresholds and stability–confounding flagging.
4. **`G7` (`src/improvements/bootstrap_fingerprint.py`):** Augment NACC's 5-axis cluster reliability fingerprints with paired sample-bootstrap 95% confidence intervals per `(cluster, perturbation axis)` and a pairwise statistical heterogeneity test matrix across clusters.
