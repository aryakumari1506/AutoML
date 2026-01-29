"""
Core module for data ingestion, preprocessing, and feature extraction.
"""

from .stream_simulator import StreamSimulator
from .preprocessor import StreamPreprocessor
from .feature_extractor import FeatureExtractor

__all__ = [
    'StreamSimulator',
    'StreamPreprocessor',
    'FeatureExtractor'
]