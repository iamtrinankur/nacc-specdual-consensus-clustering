# Phase 3 Report: Literature Verification & Candidate Algorithm Design (`reports_v3/phase3_design.md`)

**Date:** 2026-12-05  
**Literature Log:** `gaps_v3/verification_log.md`  
**Phase 2 Diagnosis:** `reports_v3/phase2_diagnosis.md`

---

## 1. Summary of 2023–2026 Literature Search & Novelty Constraints

Before designing any new algorithm, OpenAlex, arXiv, and Crossref were searched across queries `V1–V5` (`gaps_v3/verification_log.md`), covering foundational methods and recent `2023–2026` publications:
- **Multi-metric spectral / similarity evaluation:** `SC3` (Kiselev et al. `2017`, `10.1038/nmeth.4236`), `PySimi` (Shi et al. `2026`, `10.3389/fgene.2026.1913487`), `STAR` (`arXiv:2602.21838`, `2026`), `SPEC` (`10.1080/02664763.2026.2719237`, `2026`).
- **Random-walk / contrastive multi-view omics consensus:** Zhang, Li & Mallory (`2026`, *Sci. Rep.*, `10.1038/s41598-026-77559-6`), `CEDR` (Cao et al. `2026`, *Brief. Bioinf.*, `10.1093/bib/bbag232`), `GMM-3WD-CE` (`10.1038/s41598-026-47453-2`, `2026`), `SDGCA` (`arXiv:2411.00904`, `2024`), `ECM-RCL` (`10.3390/electronics14234764`, `2025`).
- **High-dimensional feature screening & random projection:** `CoHiRF` (Meziani et al., `arXiv:2502.00380`, `2025`), `DIVI` (`arXiv:2604.06864`, `2026`), `i-IF-Learn` (`arXiv:2603.24025`, `2026`), `ICLFS` (`10.1145/3799682.3840011`, `2026`), `RAP` (`arXiv:2611.34298`, `2026`), D'Angelo & Fop (`arXiv:2606.10593`, `2026`).
- **Honest Novelty Boundary:** Error-weighted consensus (`SDGCA`, `ECM-RCL`, `NACC V6`), dual correlation+Euclidean transforms (`SC3`, `PySimi`), robust contrast feature screening (`DIVI`, `i-IF-Learn`), and random-walk graph refinement (`Zhang et al. 2026`) are **already addressed individually**. Therefore, **no individual building block is claimed as new**. Our candidate aims strictly at a **principled, tuning-minimal unified architecture** combining label-free feature relevance screening, robust multi-metric spectral/manifold diversity, error-aware dissimilarity consensus evaluated in intrinsic view space, and consensus-PAC `K` estimation — evaluated prospectively from a SHA-256 frozen preregistration.

---

## 2. Four Candidate Algorithm Designs

Each candidate directly targets Phase 2's empirical findings: (i) GA/PSO `F(W)` overfits losing omics (`mean rho = -0.113`); (ii) `sc3_bulk` leads oracle ARI (`0.3054`) on sparse/t-noise (`0.9332`, `0.8397`) via Pearson/Spearman+Laplacian views, yet fails feature-diluted omics (`lung 0.1978`, `srbct 0.0341`), norm-skewed `wdbc` (`0.2433` vs `spectral 0.7608`), and estimated `K` (`0.1938`, `|k_err| = 6.783`); and (iii) `V6 vs V4` weighted consensus (`w_m + D_H`) was the lone MP2 component surviving Holm correction (`p_Holm27 = 0.00796`).

### Candidate A (`SpecDual-EC`): Feature-Screened Multi-Metric Spectral & Error-Weighted Dissimilarity Consensus
- **Mathematical Pipeline:**
  1. **Winsorization & Dual-Evidence Feature Relevance (`w in [0.10, 1.0]^p`):** Clip extreme per-feature sample spikes (`[q0.5%, q99.5%]` across samples when `n >= 20`) to prevent single-cell/array outliers from dominating covariances. Compute analytical, wrapper-free feature relevance combining MAD/IQR tail-contrast (`c_j = (q90 - q10) / (MAD + eps)`) and excess-dispersion / kurtosis separation (`k_j`), normalized via robust median/std sigmoid scaling. Compute `X_w = X_win * w` plus an auxiliary top-screened feature subspace `X_top` (retaining informative tail-active features bounded cleanly when `p > n`). Zero GA/PSO `KMeans` fitting (`F(W)` removed).
  2. **Four Complementary Sample Dissimilarity Views:** Compute:
     - `D_cos`: Centered Pearson / Cosine correlation distance (`1 - r`) on `X_w` (invariant to sample-norm scaling heterogeneity `sample_norm_cv` on `parkinsons, wdbc, dlbcl`).
     - `D_spear`: Spearman rank correlation distance (`1 - rho_s`) on `X_top` (invariant to heavy Student-t tails on `synth_highdim_tnoise` and monotone batch shifts).
     - `D_rob`: Robust winsorized Euclidean distance on `X_w` (preserves radial/amplitude structure when correlation discards cluster magnitudes).
     - `D_snn`: Self-tuned mutual k-NN Gaussian affinity matrix (`Zelnik-Manor` local sigma = distance to 7th neighbor, capturing nonlinear manifolds like `dermatology`, `lymphoma3`, `wdbc`).
  3. **Spectral & Subspace Base Ensemble (`M = 18` diverse partitions):** For each similarity/distance view (`cos, spear, rob`), extract both doubly-centered PCA distance coordinates and normalized symmetric Graph Laplacian eigenvectors `L_sym = I - D^{-1/2} A D^{-1/2}`, plus normalized Laplacian eigenvectors of `D_snn`, and generate base partitions via KMeans across two spectral dimension widths (`d_1 = max(2, k)`, `d_2 = min(max(k+4, round(0.06*n)), n-1)`) alongside Ward hierarchical partitions on smoothed PCA/cosine coordinates.
  4. **Embedding-Evaluated Error-Weighted Consensus (`w_m + D_H`):** Compute base partition congruence weights `w_m = softmax(-beta * frob_err_m + gamma * sil_embed_m)` where `sil_embed_m` is evaluated inside the *spectral embedding that produced partition `m`* (fixing old NACC's raw-Euclidean silhouette penalty against non-Euclidean partitions), then fuse co-association similarity `H_w` and explicit disagreement `D_H` into `H_net = clip(H_w - alpha * D_H, 0, 1)`. Extract final clusters via **average-linkage** (or Ward when compact) hierarchical cut on `1 - H_net` instead of chaining-prone complete linkage.
  5. **Estimated `K` (`n_clusters=None`):** Compute eigendecompositions of all 4 view operators **once** (`O(n^3)` amortized), sweep `K in 2..k_max` using fast subspace KMeans, and pick `K` minimizing penalized **Proportion of Ambiguous Clustering (`PAC_eps + lambda_k * complexity_penalty`)** balanced with consensus Silhouette.
- **Complexity:** `O(n^2 * p + 4 * n^3 + M * k * d * n)` (~0.5–1.5s for `n <= 1000`).
- **Expected Failure Modes:** If a dataset contains purely axis-aligned isotropic spherical Gaussian clusters in very high `p` where Pearson centering destroys mean-shift norm differences across identical correlation directions, `D_cos`/`D_spear` may score lower than `D_rob`; `w_m` down-weighting mitigates this, though if 3/4 views are correlation/graph-based, mild dilution could remain. Small `n < 25` can make local k-NN `sigma` noisy.

### Candidate B (`CoHiRF-Spec`): Contrast-Screened Spectral CoHiRF Hierarchical Fusion
- **Pipeline:** Pre-screens features with MAD-contrast `w`, projects onto randomized spectral PCA subspaces (`q = max(8, round(2*sqrt(p)))`), forms fuzzy soft consensus micro-clusters via `R=8` KMeans+Cosine runs, contracts to representative medoids/centroids across 4 levels, and cuts the Ward Cluster Fusion Hierarchy.
- **Targeted Weakness:** Fixes `CoHiRF`'s small-`n` fragmentation and scale sensitivity.
- **Closest Prior Work:** `CoHiRF` (`arXiv:2502.00380`, `2025`), `RAP` (`arXiv:2611.34298`, `2026`).
- **Expected Failure Modes:** Centroid contraction in multi-level hierarchy still loses non-convex/manifold separation (`wdbc`, `lymphoma3`) and suffers on imbalanced classes (`lung`).

### Candidate C (`RW-ContrastCon`): Random-Walk Diffused Multi-Metric Affinity Clustering
- **Pipeline:** Constructs cosine, Spearman, and robust-Euclidean k-NN affinity graphs on screened features, runs 3-step random-walk diffusion (`P_fused = mean_v P_v^t`) to smooth cross-view neighborhoods, and applies a single spectral clustering step (selecting `K` via normalized Laplacian eigengap).
- **Targeted Weakness:** Manifold & outlier noise, runtime speed (`O(n^2)`).
- **Closest Prior Work:** Zhang, Li & Mallory (`2026`, `10.1038/s41598-026-77559-6`) directly proposes cross-view random-walk affinity smoothing for multi-omics clustering -> high literature overlap.
- **Expected Failure Modes:** Omits `w_m + D_H` partition error weighting (`V6-V4`); a single corrupted view graph directly pollutes `P_fused`, and single eigengap `estK` under-detects subtle high-`K` splits.

### Candidate D (`OTRIMLE-Gated`): Winsorized Multi-DR + Outlier-Trimmed GMM Ensemble
- **Pipeline:** Combines `DIVI`-weighted PCA, `L_sym`, and `Isomap`/UMAP-like 2D embeddings, fits diagonal/trimmed GMMs across views, and merges via `SAFE`-style CSPA + BIC/ANMI `estK`.
- **Targeted Weakness:** Heavy tails & heterogeneous cluster variances (`synth_hetero_reliability`, `synth_nonlinear_manifold`).
- **Closest Prior Work:** `CEDR` (`Cao et al., 2026`, `10.1093/bib/bbag232`) already integrates Multi-DR + OTRIMLE (`0.93+` novelty overlap); `GMM` averaged only `0.2453` in Phase 2 (`0.0054` on t-noise, `0.0106` on sparse-HD).

---

## 3. Formal Scoring Matrix & Candidate Selection (`gaps/ranking.md` Rubric)

Using the exact project rubric weights: **`0.35 * Novelty + 0.25 * Feasibility + 0.15 * Tractability + 0.25 * Contribution`**:

| Candidate | Novelty (`0.35`) | Feasibility (`0.25`) | Tractability (`0.15`) | Contribution (`0.25`) | Weighted Score | Honest Prior-Work Overlap Check |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **A. `SpecDual-EC`** (Primary Selection) | **7.5** | **9.0** | **9.0** | **8.8** | **8.43** | Components exist (`SC3, PySimi, DIVI, NACC-V6`); specific synergy + intrinsic-space `w_m + D_H` + single-pass PAC `estK` unaddressed together. |
| **B. `CoHiRF-Spec`** | 6.5 | 8.5 | 8.5 | 6.8 | 7.38 | Incremental modification of `CoHiRF` (`arXiv:2502.00380`); weaker on small-`n`/imbalanced cohorts. |
| **C. `RW-ContrastCon`** | 4.5 | 9.0 | 8.5 | 7.2 | 6.90 | Core random-walk cross-view smoothing largely addressed by Zhang et al. (`2026`, `10.1038/s41598-026-77559-6`). |
| **D. `OTRIMLE-Gated`** | 4.0 | 7.5 | 7.0 | 6.5 | 5.95 | Heavily overlaps `CEDR` (`2026`, `10.1093/bib/bbag232`); poor Phase 2 high-D sparse/t-noise baseline (`0.01`). |

---

## 4. Selected Primary Algorithm & Prespecified Ablations

We select **Candidate A (`SpecDual-EC`)** as the **ONE primary new algorithm**, paired with **3 targeted ablation variants** (each removing exactly one core mechanism to attribute performance cleanly):

1. **`specdual_ec` (Primary):** Dual MAD+tail feature screening (`w_j`) + multi-metric transforms (`Cosine, Spearman, Robust-Euclidean, Self-Tuning k-NN`) -> PCA & Normalized Laplacian spectral views + Ward subspace views -> intrinsic-embedding-scored `w_m + D_H` error-weighted consensus -> average-linkage consensus extraction + cached-spectrum PAC `estK`.
2. **`specdual_noscreen` (Ablation 1 — No Feature Screening):** Sets `w_j = 1.0` across all features; tests whether Phase 2's analytical feature screening is necessary to fix `sc3_bulk`'s gene-dilution failures (`lung`, `srbct`).
3. **`specdual_uniform` (Ablation 2 — Uniform Consensus):** Replaces `w_m + D_H` weighting with uniform `1/M` co-association; tests whether the sole surviving MP2 mechanism (`V6 vs V4`) improves multi-metric spectral consensus.
4. **`specdual_euconly` (Ablation 3 — Robust Euclidean Spectral Only):** Drops Pearson correlation, Spearman rank, and local k-NN views, using only winsorized Euclidean PCA + Laplacian views; tests whether non-Euclidean correlation/rank views drive robustness against norm heterogeneity (`parkinsons, wdbc`) and heavy tails (`tnoise`).
