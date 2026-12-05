# Literature Review: Noise-Aware Consensus Clustering and Related Paradigms

**Scope & Verification Protocol:** This review synthesizes **74 verified research papers** (`61 VERIFIED` with full open abstracts/summaries, `13 VERIFIED_METADATA_ONLY`, `0 UNVERIFIED`) across four time buckets—**Archived/Foundational** (29 papers), **Late 2025** (12 papers), **Early 2026** (17 papers), and **Late 2026** (16 papers)—combining the initial 54 Phase 2 entries with 7 Phase 7 audit entries and 13 Master Prompt 2 Part C entries. Every entry in [papers.csv](file:///c:/Users/trina/Downloads/FINAL%20YEAR%20PROJECT/literature/papers.csv) and [bibliography.bib](file:///c:/Users/trina/Downloads/FINAL%20YEAR%20PROJECT/literature/bibliography.bib) was verified via arXiv, OpenAlex, Crossref, Semantic Scholar, and publisher search outputs. Thirteen paywalled journal papers whose abstracts were not returned via open APIs are tagged `VERIFIED_METADATA_ONLY` and excluded from unverified methodological claims.

---

## 1. Corpus Breakdown by Time Bucket

| Time Bucket | Date Range | Total Verified | Full Abstract / Open Summary | Metadata-Only (Paywalled) | Unverified |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Archived / Foundational** | Up to June 2025 | 29 | 26 | 3 (`F10`, `F21`, `F23`) | 0 |
| **Late 2025** | July – December 2025 | 12 | 10 | 2 (`L25_04`, `L25_05`) | 0 |
| **Early 2026** | January – June 2026 | 17 | 15 | 2 (`E26_05`, `E26_06`) | 0 |
| **Late 2026** | July – December 2026 | 16 | 10 | 6 (`L26_05`–`L26_10`) | 0 |
| **Total** | | **74** | **61** | **13** | **0** |

---

## 2. Taxonomy of Methods

### 2.1 Classical Co-Association & Hypergraph Consensus Ensembles
- **Resampling & Evidence Accumulation:** Monti et al. (`F01`, 2003) introduced resampling-based consensus matrices and CDF delta-area diagnostics for microarray class discovery. Fred & Jain (`F02`, 2005) formalized Evidence Accumulation Clustering (EAC), voting base partitions into an $n \times n$ co-association matrix clustered via hierarchical linkage.
- **Hypergraph & Knowledge Reuse:** Strehl & Ghosh (`F15`, 2002) framed cluster ensembles as label-space optimization without raw features, introducing **CSPA**, **HGPA**, and **MCLA**.
- **Random-Projection Ensembles:** Fern & Brodley (`F16`, 2003) showed that single random projections yield unstable high-dimensional partitions, whereas ensembling multiple random projections improves stability and accuracy over PCA. This idea persists in 2026 via random-projection functional ensembles (`E26_09`, Mori & Anderlucci, May 2026).

### 2.2 Weighted, Error-Aware & Dissimilarity-Guided Consensus
Standard EAC treats all base partitions and clusters equally, making consensus vulnerable to low-quality partitions and high-dimensional noise (`F11`, Zhang 2021).
- **Local & Entropy Weighting:** Huang et al. (`F06`, LWEC, 2017/2018) used ensemble-driven cluster entropy to locally weight co-associations. In Late 2026, Qi et al. (`L26_01`, *IEEE TNNLS*) extended reliable co-occurrence extraction to partial/incomplete ensembles via ADMM, and Liu et al. (`L26_04`, SPEC, Aug 2026) weighted bipartite partition graphs by normalized item-level subsampled stability.
- **Explicit Error & Dissimilarity Modeling:**
  - **SDGCA** (`F12`, Zhang et al., Nov 2024) pairs cluster-size-aware normalized ensemble entropy similarity with high-order random-walk **dissimilarity** to prevent persistent separation from being ignored—directly paralleling NACC Section 7's dissimilarity requirement.
  - **ECM-RCL** (`L25_09`, Qu et al., Dec 2025) introduces explicit symmetric **error matrices** in label space to denoise base connectivity matrices alongside multi-order feature graphs and block-diagonal rank constraints.
  - **GPEC** (`F14`, Zhang et al., Jun 2025) proves an $\mathcal{O}(\sqrt{\log n / m} + 1/\sqrt{n})$ generalization error bound for ensemble clustering, showing finite-ensemble performance requires minimizing partition bias while maximizing diversity via min-max weighting.
  - **Adaptive/Feedback & Self-Supervised Consensus:** Mumu et al. (`L25_06`, Dec 2025) combine adaptive weighting, higher-order graph diffusion, and feedback replacement of weak partitions; Zhang et al. (`L25_01`, SCMax, Nov 2025 / AAAI 2026) eliminate manual $K$ selection via self-supervised nearest-neighbor consensus maximization; Ohl & Lindsten (`F13`, UAI 2025) rank heterogeneous clustering models via distance to consensus connectivity.

### 2.3 Clustering Stability, Core/Halo & Three-Way Uncertainty Modeling
- **Stability Theory & Pitfalls:** Ben-Hur et al. (`F09`, 2001/2002) introduced subsample pairwise similarity distributions; von Luxburg (`F03`, 2010) proved that stability can reflect objective symmetries rather than true cluster validity; John et al. (`F08`, M3C, 2020) showed Monti consensus clustering is biased toward larger $K$ and introduced Monte Carlo null references.
- **Core / Boundary / Trivial (Three-Way) Taxonomies:**
  - Rodriguez & Laio (`F04`, DPC, 2014) separated cluster cores from peripheral **halo** points via density peaks.
  - Yu (`F07`, 2017) formalized **three-way clustering** (Core, Boundary, Trivial/Unassigned).
  - **GMM-3WD-CE** (`E26_02`, Ma & Li, Apr 2026, *Scientific Reports*) unifies weighted co-association (weighted by Silhouette, Calinski–Harabasz, Davies–Bouldin), GMM/ICL probabilistic assignment, and Otsu thresholding to partition samples into Core, Boundary, and Trivial regions inside an ensemble.
  - Similarly, `L26_15` (Otoo-Arthur & van Zyl, Oct 2026) explicitly flags sample assignments with consensus support $< 0.50$ as uncertain, and `L26_14` (BACON, Nov 2026) jointly models oracle noise rates with clustering uncertainty.

### 2.4 Feature Selection, Feature Gating & Metaheuristic Search (GA/PSO)
- **Global & Cluster-Specific Evolutionary Search:** Abualigah & Khader (`F10`, 2017) hybridized PSO and GA operators for clustering feature selection. Recent 2025–2026 advances include **ClusterSwarm** (`L25_02`, Aug 2025), which uses Binary PSO for cluster-specific feature subsets; **GAUFS** (`L26_03`, Jul 2026), which couples GA feature subset search with cluster-count estimation using Silhouette; **BRKGA-CE** (`L26_11`, Jul 2026), applying Biased Random-Key GA to consensus medoid selection; and Taha et al. (`L25_10`, Sep 2025), reviewing GA feature selection scalability limits.
- **Differentiable Feature Gating (`DIVI`):** Crucially, Chen (`E26_01`, `arXiv:2604.06864`, Apr 2026) introduced **DIVI** (*Data-Informed Variational Clustering*), combining differentiable global feature gating to attenuate noisy dimensions with split-based adaptive structure growth. This is the exact *"DIVI-style feature gating"* paradigm referenced in Section 4 of the NACC specification.
- **Causal Multi-View UFS:** **CAUSA** (`L25_12`, Sep 2025) introduces causal regularization to suppress spurious feature-cluster correlations caused by confounders.

### 2.5 Deep, Graph & Hypergraph Consensus Clustering
- **Hypergraph & Anchor Methods:** **YACHT** (`L25_03`, IJCAI 2025) and **DREAM** (`L26_02`, *IEEE TKDE*, Jul 2026) use dynamic anchors and hypergraph reconstruction to avoid $\mathcal{O}(n^2)$ pairwise bottlenecks. **FastEnsemble** (`L25_08`, Oct 2025) scales network consensus to $>3\text{M}$ nodes.
- **Deep & GNN Ensembles:** **REC-GCN** (`L25_04`, Nov 2025), weighted graph auto-encoders (`L26_07`, Aug 2026), and tabular deep clustering ensembles for class imbalance (`L26_13`, Das et al., Jul 2026) aggregate neural representations. Liu et al. (`E26_07`, *IEEE TKDE*, Mar 2026) survey deep graph clustering and highlight data quality, stability, and unknown $K$ as primary unresolved challenges.

### 2.6 High-Dimensional Biomedical & Batch-Effect Clustering
- **Single-Cell & Multi-Omics Consensus:** **SC3** (`F05`, 2017) combines multiple similarity metrics and PCA/Laplacian transforms; **ScEnsemble** (`E26_04`, Jun 2026) weights scRNA-seq hypergraphs by internal validity indices (Silhouette, CH, DB, Dunn); **CEDR** (`E26_03`, May 2026) combines linear/nonlinear dimensionality reduction with outlier-tolerant OTRIMLE and mixture consensus for TCGA cancer subtyping; Babichev et al. (`L25_07`, Nov 2025) connect consensus gene-expression clustering to downstream Random Forest diagnosis.
- **Batch-Effect Disentanglement:** **MoDaH** (`L25_11`, Dec 2025) proves minimax-optimal batch correction in anisotropic GMMs, and **scHelix** (`E26_10`, KDD 2026) splits genes into domain-invariant Anchors and batch-sensitive Variants via bounded residual gating. Neither evaluates multi-perturbation cluster reliability fingerprints.

---

## 3. Comparative Feature Matrix (Representative Verified Methods vs. NACC)

| Method (ID, Year) | Bucket | Perturbed / Diverse Views | Feature Search / Gating | Sample Core/Halo/Uncertain | Error / Dissimilarity Consensus | Multi-Axis Reliability Profile |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Monti Consensus** (`F01`, 2003) | Archived | Subsampling | No | No | No (uniform CA) | No (single CDF curve) |
| **EAC** (`F02`, 2005) | Archived | Multi-init / multi-$k$ | No | No | No (uniform CA) | No |
| **LWEC** (`F06`, 2018) | Archived | External ensemble | No | Cluster entropy only | Local cluster weights | No |
| **SC3** (`F05`, 2017) | Archived | Dist + PCA/Laplacian | No | No | No (uniform CA) | No |
| **SDGCA** (`F12`, 2024) | Archived | External ensemble | No | No | **Yes** (entropy + RW dissim.) | No |
| **GPEC** (`F14`, 2025) | Archived | External ensemble | No | No | Min-max partition weights | No |
| **ClusterSwarm** (`L25_02`, 2025) | Late 2025 | Single $k$-means | **Yes** (BPSO per cluster) | No | No | No |
| **ECM-RCL** (`L25_09`, 2025) | Late 2025 | External ensemble | Multi-order feature graph | No | **Yes** (error matrix $E_m$) | No |
| **DIVI** (`E26_01`, 2026) | Early 2026 | Single variational | **Yes** (diff. feature gates) | Posterior only | No (single model) | No |
| **GMM-3WD-CE** (`E26_02`, 2026) | Early 2026 | Multi-algorithm | No | **Yes** (Core/Boundary/Trivial) | Validity-weighted CA | No |
| **ScEnsemble** (`E26_04`, 2026) | Early 2026 | Multi-algorithm | No | No | Internal-index weights | No |
| **CEDR** (`E26_03`, 2026) | Early 2026 | Multi-DR (PCA/ICA/DAE/SAE) | Latent DR only | Outlier-tolerant OTRIMLE | Mixture ensemble | No |
| **GAUFS** (`L26_03`, 2026) | Late 2026 | Single hierarchical | **Yes** (GA wrapper + $K$) | No | No | No |
| **SPEC** (`L26_04`, 2026) | Late 2026 | Subsample + multi-alg | No | Item stability weights | Stability-weighted graph | No |
| **NACC (Target Spec)** | — | **Yes** (RP + gating + pert.) | **Yes** (GA/PSO under pert.) | **Yes** (Core/Halo/Uncertain) | **Yes** ($w_m, R_m \circ A_m, D_H$) | **Yes** (5-axis fingerprint) |

---

## 4. Key Trends & Cross-Cutting Limitations

1. **Shift from Uniform to Reliability-Weighted & Error-Aware Ensembles (2024–2026):** Recent work (`SDGCA`, `GPEC`, `ECM-RCL`, `SPEC`, `ScEnsemble`, `Qi et al. 2026`) confirms that uniform co-association voting degrades under noisy base partitions. Methods increasingly model partition reliability (`GPEC`), explicit error matrices (`ECM-RCL`), or dissimilarity (`SDGCA`), yet almost all evaluate weights **in label space only** without re-optimizing noisy input features under perturbations.
2. **Convergence of Three-Way Decision & Consensus Clustering (2026):** `GMM-3WD-CE` (Apr 2026) and `TWDPC` (Oct 2026) demonstrate growing interest in Core/Boundary/Uncertain sample separation. However, these methods determine three-way thresholds on a **clean single pass** of the ensemble rather than feeding sample stability back into an iterative noise-perturbation robustness loop.
3. **Metaheuristic Feature Selection Lacks Perturbation Robustness (2025–2026):** `ClusterSwarm` (Aug 2025) and `GAUFS` (Jul 2026) show strong gains for GA/PSO unsupervised feature selection, but optimize fitness on a **single unperturbed dataset** (e.g., clean Silhouette), risking overfitting to spurious clean-data correlations—a weakness highlighted by `CAUSA` (Sep 2025) and von Luxburg's stability cautions (`F03`).
4. **Missing Joint Multi-Perturbation Cluster Reliability Fingerprints:** Even advanced biomedical frameworks (`CEDR`, `ScEnsemble`, `SPEC`, `scHelix`, `MoDaH`) report either global stability/accuracy or batch-specific metrics, rather than per-cluster fingerprints across additive noise, feature dropout, sample resampling, distribution shift, and batch-like effects.
5. **Scalability & Parameter Sensitivity:** $\mathcal{O}(n^2)$ co-association matrices remain a bottleneck (`F02`, `F05`, `E26_02`), motivating anchor/hypergraph approximations (`YACHT`, `DREAM`, `FastEnsemble`), while metaheuristic wrappers (`GAUFS`, `ClusterSwarm`) incur heavy evaluation cost when $p \gg n$.
---

## 5. Master Prompt 2 Addendum: Literature Re-Verification on Open Gaps (`C1`–`C4`)

Additional targeted searches across OpenAlex and arXiv (`gaps_v2/verification_log.md` Queries `Q11`–`Q14`) added `13` verified works (`F20`–`F29`, `E26_15`–`E26_17`; total verified corpus = `74` papers):

1. **Multi-Factor & Unsupervised Batch Removal (`C1`, Partially Addressed):** Classical surrogate variable analysis (`Leek & Storey 2007`, `F22`) and modern deep/batch integration (`Shaham et al. 2017`, `F26`; `DESC 2020`, `F28`; `Tran et al. 2020`, `F29`; `MoDaH`, `L25_11`; `scHelix`, `E26_10`; `scMEDAL`, `E26_14`) either rely on explicit batch labels or modeled primary outcome covariates, or specialize in scRNA-seq count representations. Unsupervised multi-factor/block deflation inside label-free tabular consensus clustering remains only partially addressed.
2. **Cluster Count `K` Estimation (`C2`, Already Addressed Generally):** Foundational and consensus `K`-selection methods—the Gap statistic (`Tibshirani et al. 2001`, `F20`), Proportion of Ambiguous Clustering (`Senbabaoglu et al. 2014`, `F24`), consensus random-walk eigengap (`Race et al. 2014`, `F25`), `M3C` (`F08`), statistical cluster significance reviews (`Dai et al. 2026`, `E26_16`), and resampling validation `CARVE` (`Wycik et al. 2026`, `E26_15`)—establish general `K` estimators. Accordingly, `C2` is scoped strictly as NACC integration and empirical `K`-recovery / oracle-vs-estimated evaluation rather than novel `K`-selection theory.
3. **Scalable `O(n)` Consensus Approximations (`C3`, Already Addressed):** Anchor-bipartite ultra-scalable spectral/ensemble clustering (`U-SPEC`/`U-SENC`, `Huang et al. 2020`, `F27`) alongside `YACHT` (`L25_03`), `FastEnsemble` (`L25_08`), and `DREAM` (`L26_02`) already solve quadratic `O(n^2)` co-association bottlenecks. `C3` integrates bipartite anchor + sparse `k`-NN approximation specifically with NACC's `w_m`, `R_m`, and Core/Halo outputs.
4. **Bootstrap Stability & Coverage (`C4`, Partially Addressed as Searched):** `clusterboot` (`Hennig 2007`, `F21`, metadata-verified) provides bootstrap Jaccard stability scores without frequentist coverage audits, `RobustModelMaker` (`Barnard 2026`, `E26_17`) targets supervised leakage-safe selection, and conformal clustering (`Hur et al. 2026`, `E26_12`; `Nath et al. 2026`, `E26_13`) covers cluster membership prediction sets rather than confidence-interval coverage of true population cluster retention. Empirical Monte Carlo calibration of `G7` percentile vs. refit BCa intervals addresses this gap directly.
