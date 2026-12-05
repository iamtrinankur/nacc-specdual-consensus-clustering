# Phase 2 Report: Literature Collection & Verification

**Date:** 2026-12-02  
**Deliverables Produced:**
- [literature/papers.csv](file:///c:/Users/trina/Downloads/FINAL%20YEAR%20PROJECT/literature/papers.csv) (54 verified papers across 13 required fields)
- [literature/review.md](file:///c:/Users/trina/Downloads/FINAL%20YEAR%20PROJECT/literature/review.md) (structured taxonomy, comparative table, trends, and limitations)
- [literature/bibliography.bib](file:///c:/Users/trina/Downloads/FINAL%20YEAR%20PROJECT/literature/bibliography.bib) (54 BibTeX entries generated from verified API metadata)

---

## 1. Time-Bucket Coverage Summary

All four target time buckets exceeded the $\ge 8\text{--}10$ papers target:

| Time Bucket | Count | Examples of Key Verified Papers |
| :--- | :---: | :--- |
| **Archived / Foundational** ($\le$ Jun 2025) | **16** | Monti et al. (2003), Strehl & Ghosh (2002), Fern & Brodley (2003), Fred & Jain (2005), von Luxburg (2010), Rodriguez & Laio (2014), Kiselev et al. (SC3, 2017), Huang et al. (LWEC, 2017/2018), Yu (2017), John et al. (M3C, 2020), SDGCA (`arXiv:2411.00904`), Ohl & Lindsten (UAI 2025), GPEC (`arXiv:2506.02053`) |
| **Late 2025** (Jul–Dec 2025) | **12** | SCMax (`arXiv:2511.09211`, AAAI 2026), ClusterSwarm (*Computing*, Aug 2025), YACHT (IJCAI 2025), REC-GCN (*Pattern Recognition*, Nov 2025), ECM-RCL (*Electronics*, Dec 2025), FastEnsemble (*PLOS Complex Systems*, Oct 2025), MoDaH (`arXiv:2512.09259`), CAUSA (`arXiv:2509.13763`), Babichev et al. (*BSPC*, Nov 2025) |
| **Early 2026** (Jan–Jun 2026) | **11** | **DIVI** (`arXiv:2604.06864`, Apr 2026), **GMM-3WD-CE** (*Sci. Rep.*, Apr 2026), **CEDR** (*Brief. Bioinf.*, May 2026), **ScEnsemble** (*BMC Bioinf.*, Jun 2026), scHelix (KDD 2026), Deep Graph Clustering Survey (*IEEE TKDE*, Mar 2026), Mori & Anderlucci (*ADAC*, May 2026), Fair Streaming Consensus (AAMAS 2026) |
| **Late 2026** (Jul–Dec 2, 2026) | **15** | Qi et al. (*IEEE TNNLS*, Sep 2026), DREAM (*IEEE TKDE*, Jul 2026), **GAUFS** (*KBS*, Jul 2026), **SPEC** (*J. Appl. Stat.*, Aug 2026), BRKGA-CE (*RAIRO-OR*, Jul 2026), TWDPC (*IJAR*, Oct 2026), BACON (`arXiv:2611.36003`), Das et al. (`arXiv:2608.00346`) |
| **Total** | **54** | All 8 required thematic topics covered |

---

## 2. Verification Audit (Verified vs. Metadata-Only / Unverified)

- **Zero fabricated citations:** Every paper was retrieved and cross-checked directly through arXiv API (`export.arxiv.org`), OpenAlex API (`api.openalex.org`), Crossref API (`api.crossref.org`), Semantic Scholar API (`api.semanticscholar.org`), and targeted web search summaries.
- **43 / 54 papers (`VERIFIED`):** Full bibliographic metadata plus full abstract or verified open summary directly retrieved and inspected.
- **11 / 54 papers (`VERIFIED_METADATA_ONLY`):** Exact title, authors, publication date, venue, and DOI verified via OpenAlex/Crossref, but abstract text was paywalled (`F10`, `L25_04`, `L25_05`, `E26_05`, `E26_06`, `L26_05`–`L26_10`). For these 11 entries, `datasets_used` and `metrics` are explicitly recorded as `"Not disclosed in open-access abstract"` rather than guessed.
- **Unverified Phase 1 reference resolved:** *"DIVI-style feature gating"* from Section 4 of the NACC specification was verified as **DIVI** — *"A Data-Informed Variational Clustering Framework for Noisy High-Dimensional Data"* by Wan Ping Chen (`arXiv:2604.06864`, April 2026). The *"original four-page NACC document"* remains internal/unpublished (`UNVERIFIED` externally).

---

## 3. Notable Findings Shaping Phase 3 & Phase 4

1. **Literature Baselines Ready for Phase 4 Implementation:** Clear, directly implementable SOTA comparators verified across time buckets include **CSPA/MCLA** (`F15`), **EAC** (`F02`), **LWEC** (`F06`), **SDGCA** (`F12`, dissimilarity-guided CA), **DIVI-style feature gating** (`E26_01`), **GMM-3WD-CE** (`E26_02`, three-way core/boundary/trivial consensus), **ScEnsemble** (`E26_04`, validity-weighted consensus), **SPEC** (`L26_04`, item-stability weighted bipartite consensus), and **GAUFS / ClusterSwarm** (`L26_03`, `L25_02`, GA/BPSO unsupervised feature selection).
2. **Early Signal on NACC Positioning:** While 2025–2026 works address individual pillars (3-way uncertainty in `GMM-3WD-CE`, dissimilarity in `SDGCA`, error matrices in `ECM-RCL`, GA/PSO UFS in `GAUFS`/`ClusterSwarm`, differentiable feature gating in `DIVI`), none unifies perturbation-evaluated GA/PSO feature optimization, sample Core/Halo/Uncertain propagation into error- & dissimilarity-aware consensus, and 5-axis per-cluster reliability fingerprinting—setting up rigorous empirical testing and formal gap verification in Phases 4–7.

---

## 4. Checkpoint / Request for Approval

Phase 2 is complete. Please review [literature/papers.csv](file:///c:/Users/trina/Downloads/FINAL%20YEAR%20PROJECT/literature/papers.csv), [literature/review.md](file:///c:/Users/trina/Downloads/FINAL%20YEAR%20PROJECT/literature/review.md), and [reports/phase2_report.md](file:///c:/Users/trina/Downloads/FINAL%20YEAR%20PROJECT/reports/phase2_report.md), and let me know if you approve proceeding to **Phase 3: Datasets Selection & Preprocessing Scripts** (`data/README.md`, `data/datasets.csv`, download/synthetic generation scripts).
