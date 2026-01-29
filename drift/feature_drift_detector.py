"""
Feature Drift Detector Wrapper
Detects drift in feature space rather than prediction error space.
"""

import numpy as np
from typing import Optional
import logging

logger = logging.getLogger(__name__)


class FeatureDriftDetector:
    """
    Tracks drift in feature space using statistical measures.
    Updates drift detection based on feature distribution changes.
    """
    
    def __init__(self, window_size: int = 100, threshold: float = 0.5):
        """
        Initialize feature drift detector.
        
        Args:
            window_size: Size of rolling window
            threshold: Threshold for drift detection
        """
        self.window_size = window_size
        self.threshold = threshold
        
        self.feature_history = []
        self.drift_signal = 0.0
        
    def update(self, features: np.ndarray) -> float:
        """
        Update detector with new features and return drift signal.
        
        Args:
            features: Feature vector
            
        Returns:
            Drift signal strength (0-1)
        """
        self.feature_history.append(features.copy() if isinstance(features, np.ndarray) else np.array([features]))
        
        if len(self.feature_history) < self.window_size:
            self.drift_signal = 0.0
            return self.drift_signal
        
        # Compare recent window with older window
        recent = np.array(self.feature_history[-self.window_size//2:])
        older = np.array(self.feature_history[-(self.window_size):-(self.window_size//2)])
        
        # Compute mean shift across features
        mean_shift = np.abs(recent.mean(axis=0) - older.mean(axis=0))
        self.drift_signal = float(mean_shift.mean())
        
        return self.drift_signal
    
    def detect_drift(self) -> bool:
        """Check if drift is detected."""
        return self.drift_signal > self.threshold
