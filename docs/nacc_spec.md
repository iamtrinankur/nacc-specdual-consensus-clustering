# NACC Technical Specification & Design Decisions

> **Source Document:** `NACC_Recent_Research_Papers_2025_2026.pdf/` (directory containing 4 rendered page images of *"NOISE-AWARE CONSENSUS CLUSTERING (NACC): Concise Research Problem & Methodology — Reliable Discovery of Stable Structure in High-Dimensional, Noisy Data"*).
> **Note on Source Format:** Although `MASTER_PROMPT.md` refers to a PDF titled `NACC_Concise`, the workspace contains a folder named `NACC_Recent_Research_Papers_2025_2026.pdf` holding four JPEG page images (`WhatsApp Image 2026-12-02 at 1.22.30 AM.jpeg`, `...(1).jpeg`, `...(2).jpeg`, and `1.22.31 AM.jpeg`). Every section (Sections 1–14, *NACC at a Glance*, and *Source basis*) was directly read from these four images.

---

## 1. Extracted Specification from the Source Document

### 1.1 Research Problem (Section 1)
High-dimensional biomedical datasets frequently contain noisy, redundant, or unstable features. Consequently, clustering partitions shift when features are removed, samples are perturbed, or noise is injected. Conventional consensus clustering summarizes ensemble agreement using a single global stability metric, which obscures cluster-level heterogeneity—specifically, that some clusters are genuinely robust while others are fragile. NACC models reliability jointly through **noise robustness**, **feature stability**, and **sample stability** to recover meaningful clusters under controlled perturbations while explicitly flagging uncertain clusters and samples.

### 1.2 Research Objective (Section 2)
Develop the **Noise-Aware Consensus Clustering (NACC)** framework for high-dimensional noisy data by integrating:
1. Noise-aware base clustering
2. GA/PSO-based feature optimization
3. Sample-stability analysis
4. Error-aware consensus
5. Multi-level validation

The output is **both** a cluster assignment and a **per-cluster reliability profile** describing how each cluster responds to distinct perturbation regimes.

### 1.3 Proposed Pipeline (Section 3)
$$\text{Data preprocessing} \rightarrow \text{Noise-aware base clustering} \rightarrow \text{GA/PSO feature optimization} \rightarrow \text{Sample stability analysis} \rightarrow \text{Error-aware consensus} \rightarrow \text{Final clusters} \rightarrow \text{Reliability analysis} \rightarrow \text{Multi-level validation}$$

### 1.4 Noise-Aware Base Clustering (Section 4)
Rather than generating all base partitions from an identical clean feature representation, NACC constructs diverse data views using:
- **Random projections**
- **Feature-gated representations (DIVI-style)** for noise suppression
- **Different initialization seeds**
- **Controlled perturbations**

Goal: verify whether the same underlying cluster structure emerges repeatedly across slightly altered representations and noise conditions.

### 1.5 GA/PSO Feature Optimization (Section 5)
High-dimensional inputs contain uninformative/noisy features. NACC uses Genetic Algorithm (GA) and Particle Swarm Optimization (PSO) to search for feature subsets or weights $W$ optimizing a robustness-oriented objective:
$$F(W) = \lambda_1 \cdot \text{Stability} + \lambda_2 \cdot \text{Separation} - \lambda_3 \cdot \text{Noise Sensitivity} - \lambda_4 \cdot \text{Feature Complexity}$$
Crucially, $F(W)$ is evaluated across **repeated perturbations**, not on a single clean dataset.

### 1.6 Sample Stability and Core/Halo Modeling (Section 6)
Sample assignments are tracked across base partitions to classify each sample $i$ into one of three regimes:
- **Core:** Consistently assigned across partitions and strongly supported.
- **Halo:** Near a cluster boundary or moderately stable.
- **Uncertain:** Frequently changing assignment or weakly supported.

This sample-level stability information is propagated directly into the consensus stage rather than discarded post-hoc.

### 1.7 Error-Aware Consensus (Section 7)
Each base clustering $m \in \{1, \dots, M\}$ produces a connectivity / co-association matrix $A_m \in \mathbb{R}^{n \times n}$. Unlike standard consensus methods that weight partitions uniformly, NACC estimates partition reliability $w_m$ and sample-level reliability $R_m$, down-weighting inconsistent partitions:
$$H = \frac{\sum_{m=1}^{M} w_m (R_m \circ A_m)}{\sum_{m=1}^{M} w_m}$$
*(Note: the source image renders the elementwise Hadamard product symbol $\circ$ as a solid square glyph `■`.)*
Additionally, NACC incorporates **dissimilarity information** so that persistent separation between sample pairs across partitions is preserved rather than ignored.

### 1.8 Reliability Profile / Fingerprint (Section 8)
Instead of a single scalar stability score, NACC records each cluster's behavior under five controlled perturbation axes:
1. **Noise** (additive noise)
2. **Feature dropout**
3. **Sample variation** (resampling / deletion)
4. **Distribution shift**
5. **Batch-like effects**

These measurements form a **reliability fingerprint** per cluster, distinguishing universally stable clusters from clusters stable only under specific regimes.

### 1.9 Validation Strategy (Section 9)
Three-tier evaluation:
- **Internal validation:** Silhouette score, Davies–Bouldin index, Dunn index.
- **External validation:** Adjusted Rand Index (ARI), Normalized Mutual Information (NMI) on datasets with reference labels.
- **Downstream validation:** $k$-Nearest Neighbors (KNN), Random Forest (RF), and Support Vector Machine (SVM) to evaluate whether derived cluster structure supports supervised prediction.
- **Robustness curves:** Repeat clustering across increasing noise/perturbation magnitudes to measure degradation rates of quality and stability.

### 1.10 Baselines and Ablation Study (Section 10)
Six progressive variants to isolate component contributions:
1. Conventional clustering
2. Noise-aware base clustering
3. Noise-aware clustering + GA/PSO
4. + Sample stability
5. + Error-aware consensus
6. Full NACC

### 1.11 Experimental Setup (Section 11)
- **Datasets:** High-dimensional biomedical/microarray datasets + synthetic datasets with controllable noise dimensionality, level, and structure.
- **Perturbations:** Feature dropout, additive noise, sample resampling/deletion, outliers, distribution shifts, batch-like effects.
- **Statistical protocol:** Multiple random seeds for all stochastic methods; report mean and variation (e.g., mean ± std) rather than single-run outcomes.

### 1.12 Research Contribution Claimed by Source (Section 12)
NACC does not claim invention of GA/PSO, consensus clustering, core/halo concepts, or error-aware ensembles individually. Its contribution is their **unified integration** into a reliability-oriented framework jointly evaluating noise response, feature dependence, sample stability, and consensus error, yielding granular reliability diagnostics (which structures hold, which samples are uncertain, and which perturbation triggers failure).

### 1.13 Expected Outputs (Section 13)
1. Final consensus clusters
2. Consensus/connectivity matrix ($H$)
3. Selected or weighted features ($W$)
4. Sample stability scores
5. Core / Halo / Uncertain sample groups
6. Cluster reliability fingerprints
7. Noise-response curves
8. Internal and external validation results
9. KNN / RF / SVM downstream results
10. Baseline and ablation comparisons

### 1.14 Research Question (Section 14)
> *"Can cluster reliability in high-dimensional noisy data be characterized more effectively by jointly modeling noise response, feature stability, sample stability, and consensus error than by relying on a single reproducibility score?"*

### 1.15 NACC at a Glance (Summary Table in Source)
| Stage | Main Idea | Output |
| :--- | :--- | :--- |
| Base clustering | Multiple noisy/perturbed views | Base partitions |
| Feature optimization | GA/PSO searches robust features | Feature weights/subsets |
| Stability | Track repeated sample assignments | Core/halo/uncertain |
| Error modeling | Down-weight unreliable connectivity | Reliability weights |
| Consensus | Fuse similarity + stability + error | Final clusters |
| Reliability | Test several perturbations | Cluster fingerprints |
| Validation | Internal + external + supervised | Evidence of quality/utility |

---

## 2. Ambiguities, Underspecified Elements & Explicit Design Decisions

The concise NACC specification leaves several mathematical and algorithmic details open. Below is every identified ambiguity paired with the explicit, reproducible design decision adopted for this repository (all hyperparameters will also be exposed in `configs/` for sensitivity analysis).

| # | Underspecified Element in Source | Ambiguity / Risk | Explicit Design Decision for This Project |
| :--- | :--- | :--- | :--- |
| **D1** | **Data Preprocessing** | Scaling, imputation, and high-dimensional pre-filtering are unspecified. | Apply median imputation (if missing values exist), remove zero-variance features, and standardize features (`StandardScaler` zero mean, unit variance) fit on the input matrix. For extreme $p \gg n$ omics datasets during GA/PSO search, optionally allow variance-based pre-screening (e.g., top $p_{\max}=1000$ features if $p > 1000$) documented per dataset config while keeping raw $p$ available for classical/random-projection baselines. |
| **D2** | **"DIVI-style feature gating" & Noise-Aware Base Views** | The source cites "DIVI-style feature gating" without citing the exact paper or equation, and does not specify view proportions or base clusterer. | Operationalize **feature gating** as soft/hard feature-attention masking using variance-to-noise / local-contrast scores plus stochastic Bernoulli feature gates (dropout probability $q \in [0.1, 0.3]$) alongside Gaussian random projections (Johnson–Lindenstrauss target dim $d' = \min(d, \max(10, \lceil 4 \ln n / \epsilon^2 \rceil))$ or $\min(d, 50)$), mild additive Gaussian jitter ($\sigma \in \{0.05, 0.1\}$), and diverse $k$-means / GMM / hierarchical initializations across $M=30$ base partitions. *(In Phase 2, search for "DIVI" clustering/feature gating to verify whether a specific paper exists; document either way.)* |
| **D3** | **Representation of $W$ and GA vs. PSO vs. Hybrid** | Unclear whether $W$ is binary ($W \in \{0,1\}^d$) or continuous ($W \in [0,1]^d$), and whether GA and PSO run separately or as a hybrid. | Parameterize $W \in [0,1]^d$ continuously in PSO (with optional threshold $\tau_W = 0.5$ or soft weighting $X \odot W$) and binary/real-coded in GA; implement **GA-only**, **PSO-only**, and a **Hybrid GA-PSO** (PSO velocity updates for continuous weights + GA tournament selection, crossover, and mutation on top elites, defaulting to Hybrid GA-PSO in Full NACC). Evaluate all three in Phase 4–5 comparators. |
| **D4** | **Exact Mathematical Definitions in $F(W)$** | Terms `Stability`, `Separation`, `Noise Sensitivity`, `Feature Complexity`, and weights $\lambda_1, \lambda_2, \lambda_3, \lambda_4$ have no formulas or defaults. | Define all four terms on $[0, 1]$ scale over $R_{\text{opt}}$ repeated perturbations (e.g., $R_{\text{opt}}=5$ views combining additive noise + feature dropout) of $X \odot W$: <br>• **Stability:** mean pairwise ARI across base partitions on perturbed views (mapped to $[0,1]$ via $\max(0, \text{ARI})$). <br>• **Separation:** normalized mean Silhouette score $(\bar{s}+1)/2 \in [0,1]$ on the consensus/medoid partition. <br>• **Noise Sensitivity:** mean $1 - \text{ARI}(\pi_{\text{clean}}(W), \pi_{\text{pert}, r}(W))$ measuring partition drift under perturbation. <br>• **Feature Complexity:** $\|W\|_1 / d$ (or $\|W\|_0 / d$ for binary $W$). <br>Default weights: $\lambda_1 = 0.40, \lambda_2 = 0.25, \lambda_3 = 0.25, \lambda_4 = 0.10$ (subject to sensitivity / Pareto investigation in Phases 7–8). |
| **D5** | **Pipeline Ordering: Base Clustering vs. GA/PSO** | Section 3 places *Noise-aware base clustering* before *GA/PSO feature optimization*, while Section 5 implies GA/PSO produces $W$ evaluated across repeated perturbations, and Section 6 tracks assignments across base partitions. | Implement the exact Section 3 sequence cleanly: (1) initial noise-aware base partitions on full/diverse views provide an initial structural prior and perturbation benchmark; (2) GA/PSO optimizes $W$ using perturbed base clustering evaluations; (3) the **refined noise-aware base ensemble** is generated on $X \odot W$ across $M$ diverse perturbed views to feed Sample Stability (Section 6) and Error-Aware Consensus (Section 7). Also verify Ablation 2 (without GA/PSO) vs. Ablation 3 (with GA/PSO) cleanly under this modular flow. |
| **D6** | **Sample Stability Score & Core/Halo/Uncertain Thresholds** | No formula is given for sample stability or thresholds separating Core, Halo, and Uncertain. | Align base partition labels to a reference partition (via Hungarian algorithm / maximum overlap) or compute each sample $i$'s **co-association consistency** $s_i \in [0,1]$: let $p_i(c) = \frac{1}{M}\sum_{m=1}^M \mathbb{I}(\tilde{\pi}_m(i) = c)$ be the aligned cluster-assignment probability vector across $M$ partitions, and $s_i = \max_c p_i(c)$ (with normalized assignment entropy $h_i = -\sum_c p_i(c)\log_K p_i(c)$ as secondary diagnostic). Classify: <br>• **Core:** $s_i \ge 0.80$ <br>• **Halo:** $0.50 \le s_i < 0.80$ <br>• **Uncertain:** $s_i < 0.50$. |
| **D7** | **Computation of Partition Weight $w_m$ and Sample Reliability Matrix $R_m$** | $w_m$ and $R_m$ in $H = \frac{\sum_m w_m (R_m \circ A_m)}{\sum_m w_m}$ are conceptual only. | • **Partition reliability $w_m \ge 0$:** combine partition agreement with ensemble mean connectivity $\bar{A} = \frac{1}{M}\sum_j A_j$ and internal quality: $w_m = \text{softmax}_\beta\big(\text{sim}(A_m, \bar{A})\big)$ or normalized inverse Frobenius error $w_m \propto \exp(-\beta \|A_m - \bar{A}\|_F^2 / n^2)$ modulated by normalized Silhouette of partition $m$, ensuring $\sum_m w_m = 1$ (with floor $\epsilon = 10^{-6}$). <br>• **Sample reliability matrix $R_m \in [0,1]^{n \times n}$:** compute sample $i$'s partition-consistent reliability $r_{m,i} = s_i \cdot (1 - e_{m,i})$ where $s_i$ is global sample stability and $e_{m,i} \in [0,1]$ measures local disagreement of $A_m[i, :]$ with $\bar{A}[i, :]$; set $R_m[i,j] = \sqrt{r_{m,i} r_{m,j}}$ (symmetric, in $[0,1]$). |
| **D8** | **Incorporating Dissimilarity Information into Consensus** | Section 7 states *"NACC also considers dissimilarity information so that persistent separation between samples is not ignored"*, without a formula. | Define co-dissimilarity matrix $D_m = \mathbf{1}_{n\times n} - A_m$ (1 when samples $i,j$ are in different clusters in partition $m$). Compute weighted consensus dissimilarity $D_H = \frac{\sum_m w_m (R_m \circ D_m)}{\sum_m w_m}$ alongside weighted co-association $H^+ = \frac{\sum_m w_m (R_m \circ A_m)}{\sum_m w_m}$. Form the net reliability-aware affinity/distance: signed consensus score $S_H = H^+ - \alpha D_H$ (default $\alpha = 0.5$), clipped/shifted to non-negative affinity $\tilde{H} = \max(0, H^+ - \alpha D_H)$ (or distance $1 - H^+ + \alpha D_H$) for final clustering. Note: when $R_m$ is identical for $A_m$ and $D_m$, $H^+ + D_H = \bar{R}$, so keeping $R_m \circ D_m$ explicitly preserves down-weighted high-confidence separation against uncertain pairs. |
| **D9** | **Final Cluster Extraction & Number of Clusters $K$** | Neither the final clustering algorithm on $H$ nor how $K$ is determined is specified. | Use **Spectral Clustering** (or Average-Linkage Agglomerative Hierarchical Clustering on $1 - \tilde{H}$ as deterministic fallback) on the final consensus affinity $\tilde{H}$ to extract $K$ clusters. In benchmark experiments with known ground-truth $K_{\text{true}}$, evaluate with $K = K_{\text{true}}$ for fair ARI/NMI comparison against all baselines, AND include an automated $K$-selection mode (eigengap / consensus-CDF / silhouette sweep over $K \in [2, K_{\max}]$) as an auxiliary check. |
| **D10** | **Handling Sample Resampling / Deletion in Co-Association** | Co-association matrices $A_m$ require $n \times n$ pairs, whereas subsampling/deletion omits some samples in view $m$. | Maintain an $n \times n$ indicator mask $M_m[i,j] \in \{0,1\}$ recording whether both samples $i$ and $j$ were present in view $m$. Accumulate $H_{ij} = \frac{\sum_m w_m M_m[i,j] R_m[i,j] A_m[i,j]}{\sum_m w_m M_m[i,j] + \epsilon}$ (pairwise observed normalization), avoiding false zero co-associations for deleted samples. |
| **D11** | **Cluster Reliability Fingerprints Quantification** | Section 8 describes fingerprints qualitatively across 5 perturbation axes. | For each discovered cluster $c \in \{1, \dots, K\}$ and each perturbation axis $p \in \{\text{noise}, \text{feature\_dropout}, \text{sample\_variation}, \text{distribution\_shift}, \text{batch\_effect}\}$ across severity levels $\ell \in \{1, \dots, L\}$: re-run / evaluate NACC and compute **cluster-level retention** (Jaccard similarity / F1 of cluster $c$ members against clean cluster $c$ after Hungarian alignment), **mean sample stability $\bar{s}_c(\ell)$**, and **AUC of the cluster retention curve** over $\ell$. The vector $\mathbf{f}_c = [\text{AUC}_{\text{noise}}(c), \text{AUC}_{\text{dropout}}(c), \text{AUC}_{\text{sample}}(c), \text{AUC}_{\text{shift}}(c), \text{AUC}_{\text{batch}}(c)]$ is cluster $c$'s quantitative **reliability fingerprint**. |
| **D12** | **Downstream Validation Protocol (KNN, RF, SVM)** | Unclear what features/labels KNN, RF, SVM predict on. | Evaluate two complementary downstream probes via stratified 5-fold CV (fitting scalers/selectors strictly inside training folds): <br>1. **Feature utility:** Train KNN, RF, SVM on the NACC-selected/weighted features $X \odot W$ to predict ground-truth class labels (measures whether GA/PSO preserved discriminative signal). <br>2. **Cluster-structure utility:** Train KNN, RF, SVM using cluster-derived representations (consensus co-association profile / distance-to-cluster-medoids + soft membership features, or predicting consensus cluster labels from raw features with held-out ground-truth correlation) — specifically evaluate both (a) supervised classification on $W$-selected features and (b) supervised classification augmented with consensus cluster embeddings, reporting Accuracy and Macro-F1. |
| **D13** | **Ablation Variant Definitions (6 Variants)** | Exact mapping of the 6 variants in Section 10. | 1. **V1 (Conventional):** Standard single-run $k$-means / agglomerative / standard uniform consensus clustering on standardized features. <br>2. **V2 (Noise-aware base):** Diverse perturbed/projected/feature-gated base partitions + uniform co-association consensus ($w_m = 1/M, R_m = \mathbf{1}$). <br>3. **V3 (Noise-aware + GA/PSO):** V2 + GA/PSO feature optimization $W$, still with uniform consensus. <br>4. **V4 (+ Sample stability):** V3 + Core/Halo/Uncertain sample stability $R_m$, with uniform partition weights $w_m = 1/M$. <br>5. **V5 (+ Error-aware consensus):** V4 + learned/estimated partition weights $w_m$ and dissimilarity term $D_H$ (full consensus mechanics, excluding reliability fingerprint diagnostics—or V5 vs V6 separated by dissimilarity + full reliability-guided weighting/fingerprint loop). Let's make **V5** = V3 + partition error weights $w_m$ + dissimilarity $D_H$ (without $R_m$ sample stability) OR sequential V4 ($+ R_m$) $\rightarrow$ V5 ($+ w_m$ & $D_H$) $\rightarrow$ **V6 (Full NACC)**: complete pipeline including dissimilarity-aware consensus, Core/Halo/Uncertain sample-weighted consensus, and per-cluster multi-perturbation reliability profiling + uncertainty-aware refinement. |

---

## 3. Summary Check Against `MASTER_PROMPT.md` Phase 1 Requirements

- [x] Research problem extracted
- [x] Objective extracted
- [x] 8-step pipeline extracted
- [x] Noise-aware base clustering (random projections, DIVI-style gating, seeds, perturbations) extracted
- [x] GA/PSO objective $F(W)$ extracted
- [x] Sample stability & Core/Halo/Uncertain modeling extracted
- [x] Error-aware consensus $H$ + dissimilarity requirement extracted
- [x] Reliability profile / 5-axis fingerprint extracted
- [x] 3-level validation strategy (internal, external, downstream) extracted
- [x] 6 ablation variants extracted
- [x] Experimental setup & expected outputs extracted
- [x] Research question extracted
- [x] Ambiguities & explicit design decisions (`D1`–`D13`) documented
