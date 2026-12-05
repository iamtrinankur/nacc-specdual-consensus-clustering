"""Classical and Phase-2 literature clustering baselines."""

from src.baselines.classical import (
    CSPABaseline,
    GMMBaseline,
    HierarchicalBaseline,
    KMeansBaseline,
    MCLABaseline,
    SpectralBaseline,
    StandardConsensusBaseline,
)
from src.baselines.literature import (
    DIVIGatingBaseline,
    GMM3WDCEBaseline,
    GPECBaseline,
    LWECBaseline,
    SCMaxBaseline,
    SDGCABaseline,
    SPECBaseline,
)

__all__ = [
    "KMeansBaseline",
    "HierarchicalBaseline",
    "SpectralBaseline",
    "GMMBaseline",
    "StandardConsensusBaseline",
    "CSPABaseline",
    "MCLABaseline",
    "LWECBaseline",
    "SDGCABaseline",
    "GPECBaseline",
    "SCMaxBaseline",
    "DIVIGatingBaseline",
    "GMM3WDCEBaseline",
    "SPECBaseline",
]
