"""Master Prompt 2 extensions: regime-gated NACC_Auto and Part C gap modules (C1-C4)."""

from src.extensions_v2.auto_nacc import NACC_Auto, diagnose_data_regime
from src.extensions_v2.coverage_bootstrap import NACC_C4_BCaFP, compute_refit_bca_fingerprint
from src.extensions_v2.k_estimation import (
    NACC_EstK,
    estimate_k_eigengap,
    estimate_k_gap,
    estimate_k_nacc,
    estimate_k_pac,
    estimate_k_silhouette,
)
from src.extensions_v2.multifactor_batch import NACC_C1_MultiBatch, detect_and_deflate_multifactor_batch
from src.extensions_v2.scalable_consensus import NACC_Scalable, scalable_error_aware_consensus

__all__ = [
    "NACC_Auto",
    "diagnose_data_regime",
    "NACC_C1_MultiBatch",
    "detect_and_deflate_multifactor_batch",
    "NACC_EstK",
    "estimate_k_silhouette",
    "estimate_k_gap",
    "estimate_k_pac",
    "estimate_k_eigengap",
    "estimate_k_nacc",
    "NACC_Scalable",
    "scalable_error_aware_consensus",
    "NACC_C4_BCaFP",
    "compute_refit_bca_fingerprint",
]
