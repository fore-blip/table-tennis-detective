"""
Table Tennis Action Quality Assessment System
"""

__version__ = "1.0.0"
__author__ = "Your Name"

from .system_profiler import CPUMonitor, AdaptiveInferenceScheduler, PerformanceMonitor
from .pose_extractor import AdaptiveVideoPoseExtractor
from .feature_engineering import MultiGranularityFeatureExtractor
from .lightweight_regression import MultiGranularityScoringSystem
from .utils import load_config, create_project_structure

__all__ = [
    'CPUMonitor',
    'AdaptiveInferenceScheduler',
    'PerformanceMonitor',
    'AdaptiveVideoPoseExtractor',
    'MultiGranularityFeatureExtractor',
    'MultiGranularityScoringSystem',
    'load_config',
    'create_project_structure'
]