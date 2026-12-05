# Candidate Research Gaps Around NACC

This document catalogs candidate research gaps identified from:
1. The NACC concise specification (`docs/nacc_spec.md`, Sections 4–14 and Design Decisions `D1`–`D13`).
2. Phase 2 literature synthesis across 54 verified papers (`literature/review.md`).
3. Phase 5–6 empirical diagnostics (`results/aggregated/diagnostics.json` and comparative analyses).

---

## Candidate List

- **G1 — Conformal Prediction Sets for Cluster Labels:** Constructing finite-sample valid confidence sets for unobserved cluster assignments.
- **G2 — Scalable Anchor/Hypergraph Consensus ($\mathcal{O}(n)$ vs $\mathcal{O}(n^2)$):** Replacing quadratic co-association matrices with dynamic anchors/bipartite hypergraphs.
- **G3 — Jointly Learned Partition Reliability Weights $w_m$ & Sample Stability $R_m$:** Replacing heuristic label-space weights with coupled sample-partition reliability optimization.
- **G4 — Perturbation-Calibrated Adaptive Core/Halo/Uncertain Thresholds:** Replacing fixed thresholds (`0.80 / 0.50`) with ensemble-dispersion / quantile-calibrated thresholds coupled with $R_m$ in consensus.
- **G5 — Unsupervised Batch-Deconfounded Consensus Clustering (No Batch Labels):** Detecting and suppressing global rank-1/low-rank batch nuisance factors during consensus feature weighting and base clustering when technical batch labels are unavailable.
- **G6 — Multimodal Statistical Priors + Pareto Multi-Objective GA/PSO Feature Optimization:** Replacing scalarized `F(W)` and `(q90-q10)/mad` initialization with excess-kurtosis/bimodality statistical priors and non-dominated Pareto GA/PSO selection over Stability, Separation, Noise Sensitivity, and Sparsity.
- **G7 — Multi-Perturbation Per-Cluster Reliability Fingerprints with Bootstrap CIs:** Quantifying per-cluster failure modes across 5 perturbation axes with empirical confidence intervals.
- **G8 — Core/Halo/Uncertain Sample Weighting in Downstream Classification:** Propagating sample stability scores into downstream KNN/RF/SVM sample weights or selective abstention.
- **G9 — Multivariate Outlier-Shielded Consensus & Stability–Confounding Calibration:** Preventing high-dimensional gross outliers from capturing consensus centroids (Phase 5 `outliers` AUC collapse to `0.1128`) and flagging false-high sample stability (`0.748 -> 0.878`) under structured confounding (`batch_effect`, `distribution_shift`, `outliers`).

*(See [verification_log.md](file:///c:/Users/trina/Downloads/FINAL%20YEAR%20PROJECT/gaps/verification_log.md) for independent search verification and [ranking.md](file:///c:/Users/trina/Downloads/FINAL%20YEAR%20PROJECT/gaps/ranking.md) for scored prioritization.)*
