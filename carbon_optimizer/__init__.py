"""
Carbon-Aware Training Optimization Framework

A research-grade framework for optimizing ML training under carbon constraints.
Uses real energy measurements and Tamil Nadu grid data (920 gCO₂/kWh).
"""

from .config import Config
from .models import TrainingRun, EpochMetrics, CarbonReport
from .energy_tracker import CarbonAwareTracker
from .carbon_engine import CarbonEngine
from .saturation_detector import SaturationDetector
from .recommendation_engine import RecommendationEngine
from .storage import ExcelStorage

__version__ = "1.0.0"
__author__ = "Aadit"

__all__ = [
    "Config",
    "TrainingRun",
    "EpochMetrics", 
    "CarbonReport",
    "CarbonAwareTracker",
    "CarbonEngine",
    "SaturationDetector",
    "RecommendationEngine",
    "ExcelStorage",
]
