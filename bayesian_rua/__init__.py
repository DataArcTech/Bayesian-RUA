"""Bayesian-RUA: Posterior-Guided Epistemic Control Across Robot-Use Agents.

Harness-agnostic core library providing:
- ``PerceptionPerturber``: deterministic seeded RGB-D bias / noise / SAM3 dropout injector
- ``BayesianDepthCalibrator``: Step-0 1D inlier-outlier mixture depth-bias posterior
- ``BayesianGraspOffsetOptimizer``: local RBF-GP + UCB grasp-offset search
- ``BayesianMDAController``: MDA failure-mode belief tracking, failure-gated BED active
  perception, M-open PPC escalation and ``[BayesState]`` telemetry
- ``CellEvidence``: strictly observable evidence extracted from one executed agent cell
"""

from .depth_view import DepthView
from .geometry import Camera, triangulate
from .mda import (
    BayesianDepthCalibrator,
    BayesianGraspOffsetOptimizer,
    BayesianMDAController,
    CellEvidence,
    HYPOTHESES,
    PerceptionPerturber,
)

__all__ = [
    "HYPOTHESES",
    "Camera",
    "CellEvidence",
    "DepthView",
    "PerceptionPerturber",
    "BayesianDepthCalibrator",
    "BayesianGraspOffsetOptimizer",
    "BayesianMDAController",
    "triangulate",
]
