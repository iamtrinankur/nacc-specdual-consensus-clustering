"""Master Prompt 3 package: Phase 1 baselines and new clustering algorithms."""

from src.newalgo.baselines_v3 import (
    AgglomerativeBaselineV3,
    CoHiRFBaseline,
    GMMBaselineV3,
    HDBSCANBaseline,
    KMeansBaselineV3,
    MontiCCBaseline,
    SAFEHCBaseline,
    SC3BulkBaseline,
    SpectralBaselineV3,
    V3_BASELINE_NAMES,
    build_v3_baselines,
)
from src.newalgo.specdual_ec import (
    SpecDualEC,
    V3_NEWALGO_NAMES,
    build_v3_newalgo_suite,
)

__all__ = [
    "V3_BASELINE_NAMES",
    "build_v3_baselines",
    "SC3BulkBaseline",
    "GMMBaselineV3",
    "AgglomerativeBaselineV3",
    "KMeansBaselineV3",
    "MontiCCBaseline",
    "SAFEHCBaseline",
    "SpectralBaselineV3",
    "CoHiRFBaseline",
    "HDBSCANBaseline",
    "V3_NEWALGO_NAMES",
    "SpecDualEC",
    "build_v3_newalgo_suite",
]
