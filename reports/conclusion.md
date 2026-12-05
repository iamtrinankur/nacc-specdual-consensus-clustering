# Conclusion and Future Work

> **Archival Note (Historical MP1 Snapshot):** This document records the initial Phase 9 (`n = 8` development-dataset) conclusions prior to held-out validation. It has been superseded by **[reports_v2/conclusion_v2.md](file:///c:/Users/trina/Downloads/FINAL%20YEAR%20PROJECT/reports_v2/conclusion_v2.md)** (the current conclusion incorporating all `15` held-out datasets and Parts A–C).

## 1. Summary of Empirical Findings

This project evaluated Noise-Aware Consensus Clustering (NACC) across `1,840` main benchmark runs (`8` cohorts × `10` seeds × `23` methods), `3,456` multi-axis perturbation runs (`6` cohorts × `6` perturbations × `4` levels × `3` seeds × `8` methods), `8` cluster reliability fingerprints, `3` diagnostic probes, and `635` controlled gap-validation runs (`270` clean, `360` stress, `5` bootstrap audits), grounded in a `54 + 7 = 61` paper verification corpus (`literature/papers.csv` and `literature/bibliography.bib`: `50 VERIFIED`, `11 VERIFIED_METADATA_ONLY`, `0 UNVERIFIED`). All experiments operated strictly without label leakage into feature optimization (`F(W)`), threshold calibration, batch detection, or outlier shielding, while supplying the true cluster count `K` uniformly across all methods.

Returning to the motivating research question, three empirically supported takeaways emerge:
1. **Perturbation-Evaluated Feature Weighting Drives Consensus Gains:** Across `8` datasets (`n = 8`), `NACC_V6_hybrid` earned the lowest average ARI rank (`6.375`; mean ARI `0.3948`, mean NMI `0.4345`, `4.04s` runtime) with a significant omnibus Friedman test on ARI (`χ² = 42.49, p = 0.00545`). Ablation `V2 → V3` accounted for the dominant jump (`+0.1082` mean ARI), while `V4`–`V6` accumulated steady gains on ultra-high-dimensional `lung` (`0.159 → 0.555`). However, statistical rigor requires reporting two crucial bounds: `NACC_V6_hybrid` performed equivalently to `NACC_V6_ga` (`0.3982`), `NACC_V6_pso` (`0.3938`), and `NACC_V3_hybrid` (`0.3843`), and under independent dataset-mean Holm correction (`n = 8`, `m = 22`), pairwise gains over the 14 classical and re-implemented literature baselines did not reach `α = 0.05` (`p_Holm ≥ 0.1719` at `n = 8`, vs. `p_Holm ≤ 0.00424` in the secondary non-independent `n = 80` run-level check).
2. **Per-Cluster Fingerprints Reveal Structural Fragility Hidden by Scalar Averages:** Five-axis perturbation profiling uncovered stark within-dataset cluster disparities (`lung` spread `0.5791`: `C3 = 0.8211` vs `C2 = 0.2420`; `leukemia` spread `0.3520`; `synth_hetero_reliability` spread `0.1552`). Stress tests also uncovered critical failure modes: all methods failed on `colon` (`ARI ≤ 0.004`), `NACC_V6_hybrid` degraded sharply under `outliers` (`0.1128` AUC vs `0.2112` for our `Lit_GMM3WD_2026` re-implementation), and dominant shift/outlier perturbations triggered spurious-factor consensus lock-on (`mean_stability` rising `0.7476 → 0.8781` as ARI dropped `0.4418 → -0.0042`).
3. **Audit-Driven Gap Extensions Operate as Targeted Mechanisms:** Auditing candidate gaps (`G1`–`G9`) disqualified `G1` (Hur, Nath & Allen, `arXiv:2604.03488`, Apr 2026; Nath, Hur & Allen, `arXiv:2606.00436`, Jun 2026 arXiv announcement cycle, `v1` submitted 29 May 2026, `v2` revised 6 Nov 2026) and `G2` (`YACHT`, `DREAM`, `FastEnsemble`) as already addressed. Among the four shortlisted extensions (`m = 5` Holm-corrected comparisons), only `NACC_G7_BootstrapFP` achieved an unqualified **`supported`** verdict—contributing descriptive 95% within-sample uncertainty intervals (`mean width = 0.1016`, `4/5` datasets showing disjoint cluster intervals). `NACC_G6_Pareto` (adding multimodal statistical priors and Pareto consensus beyond `DipDECK` [Leiber et al., KDD 2021], `GAUFS` [2026], `ClusterSwarm` [2025], and Tiffeau-Mayer [`arXiv:2607.20799`, Jul 2026]), `NACC_G5_BatchDeconfound`, and `NACC_G4_AdaptiveOutlier` are **`partially_supported`** mechanism demonstrations: each decisively corrected its target synthetic failure while failing dataset-level Holm significance (`p_Holm ≥ 0.3125` at `n = 5/6`) and exhibiting clean-regime or block-noise trade-offs.

---

## 2. Consolidated Assessment of Shortlisted Extensions

| Gap | Extension | Target Mechanism Result | Corrected `p_Holm` (Unit) | Verdict |
| :--- | :--- | :--- | :--- | :--- |
| **G7** | `NACC_G7_BootstrapFP` | Descriptive 95% intervals (`width 0.1016`) | N/A *(descriptive CIs)* | **`supported`** |
| **G6** | `NACC_G6_Pareto` | `synth_sparse_highdim`: `0.0658 → 1.0000` | `1.0000` (`n=6` ds); `0.4738` (`n=30` runs) | **`partially_supported`** |
| **G5** | `NACC_G5_BatchDeconfound` | `synth_batch_shift`: `0.1596 → 1.0000` | Clean: `1.0000` (`n=6`), `0.1574` (`n=30`) | **`partially_supported`** |
| **G4+G9** | `NACC_G4_AdaptiveOutlier` | `outliers` stress: `0.0419 → 0.3747` | Stress: `0.3125` (`n=5` ds), `1.56e-11` (`n=45`) | **`partially_supported`** |

*(Note: Phase 8 clean baseline ARI for `NACC_V6_hybrid` equals `0.4443` vs. `0.3948` in Phase 5 solely because Phase 8's 6-cohort × 5-seed suite omits `colon = -0.009` and defers `lung = 0.555` to `G7`; restricted to identical cohorts and seeds `[42..46]`, both yield `0.4443` identically.)*

---

## 3. Practical Recommendations and Future Directions

In practice, **`NACC_V6_hybrid`** (or `NACC_V6_ga` / `NACC_V6_pso`) remains the recommended default consensus backbone for high-dimensional noisy datasets, augmented with **`NACC_G7_BootstrapFP`** for descriptive reliability reporting. Rather than unconditional defaults, **`NACC_G6_Pareto`**, **`NACC_G5_BatchDeconfound`**, and **`NACC_G4_AdaptiveOutlier`** should be invoked selectively when sparse multimodal subsets, rank-1 global batch shifts, or multivariate outlier contamination are diagnosed. Key future directions include:
1. Developing unsupervised regime selectors that prevent dense-feature loss (`G6`) and clean-tail trimming (`G4+G9`).
2. Extending deconfounding (`G5`) beyond global rank-1 shifts to multi-factor, block-structured, and nonlinear batch artifacts.
3. Coupling unknown cluster count (`K`) estimation jointly with perturbation-resilient consensus extraction and `O(n)` anchor approximations (`G2`).
4. Performing Monte Carlo coverage calibration for `G7` reliability intervals beyond descriptive within-sample resampling bounds.
