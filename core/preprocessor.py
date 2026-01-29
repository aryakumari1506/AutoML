"""
Stream Preprocessor
Online normalization, windowing, and transformation for streaming data.
"""

import numpy as np
from collections import deque
from typing import Optional, Dict, Any
from sklearn.preprocessing import StandardScaler
import logging

logger = logging.getLogger(__name__)


class StreamPreprocessor:
    """
    Online preprocessing for streaming data.
    Handles normalization, windowing, and missing values.
    """
    
    def __init__(self,
                 normalize: bool = True,
                 window_size: int = 100,
                 handle_missing: str = 'mean'):
        """
        Initialize preprocessor.
        
        Args:
            normalize: Whether to apply online normalization
            window_size: Size of sliding window for statistics
            handle_missing: Strategy for missing values ('mean', 'forward_fill', 'drop')
        """
        self.normalize = normalize
        self.window_size = window_size
        self.handle_missing = handle_missing
        
        # Online statistics tracking
        self.running_mean = None
        self.running_var = None
        self.n_samples_seen = 0
        
        # Sliding window for statistics
        self.window_buffer = deque(maxlen=window_size)
        
        # Feature-wise statistics
        self.feature_min = None
        self.feature_max = None
        
        logger.info(f"Initialized StreamPreprocessor: normalize={normalize}, "
                   f"window_size={window_size}")
    
    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        """
        Fit on data and transform (for initial batch).
        
        Args:
            X: Input features (n_samples, n_features)
            
        Returns:
            Transformed features
        """
        if X.ndim == 1:
            X = X.reshape(1, -1)
        
        # Initialize statistics
        if self.running_mean is None:
            self.running_mean = np.zeros(X.shape[1])
            self.running_var = np.ones(X.shape[1])
            self.feature_min = np.full(X.shape[1], np.inf)
            self.feature_max = np.full(X.shape[1], -np.inf)
        
        # Update statistics
        for sample in X:
            self._update_statistics(sample)
        
        # Transform
        if self.normalize:
            X_transformed = self._normalize(X)
        else:
            X_transformed = X
        
        return X_transformed
    
    def transform(self, x: np.ndarray) -> np.ndarray:
        """
        Transform single sample or batch using current statistics.
        
        Args:
            x: Input features (n_features,) or (n_samples, n_features)
            
        Returns:
            Transformed features
        """
        single_sample = x.ndim == 1
        if single_sample:
            x = x.reshape(1, -1)
        
        # Handle missing values
        x = self._handle_missing_values(x)
        
        # Update statistics (online learning)
        for sample in x:
            self._update_statistics(sample)
        
        # Normalize if enabled
        if self.normalize:
            x_transformed = self._normalize(x)
        else:
            x_transformed = x
        
        return x_transformed[0] if single_sample else x_transformed
    
    def _update_statistics(self, x: np.ndarray):
        """
        Update running statistics using Welford's online algorithm.
        
        Args:
            x: Single sample (n_features,)
        """
        self.n_samples_seen += 1
        
        # Update running mean and variance (Welford's method)
        delta = x - self.running_mean
        self.running_mean += delta / self.n_samples_seen
        delta2 = x - self.running_mean
        self.running_var += (delta * delta2 - self.running_var) / self.n_samples_seen
        
        # Update min/max
        self.feature_min = np.minimum(self.feature_min, x)
        self.feature_max = np.maximum(self.feature_max, x)
        
        # Add to sliding window
        self.window_buffer.append(x)
    
    def _normalize(self, X: np.ndarray) -> np.ndarray:
        """
        Apply z-score normalization using running statistics.
        
        Args:
            X: Input features
            
        Returns:
            Normalized features
        """
        std = np.sqrt(self.running_var)
        std = np.where(std < 1e-8, 1.0, std)  # Avoid division by zero
        
        X_normalized = (X - self.running_mean) / std
        
        # Clip outliers
        X_normalized = np.clip(X_normalized, -5, 5)
        
        return X_normalized
    
    def _handle_missing_values(self, X: np.ndarray) -> np.ndarray:
        """Handle missing values in data."""
        if not np.isnan(X).any():
            return X
        
        X_filled = X.copy()
        
        if self.handle_missing == 'mean':
            # Replace NaN with running mean
            nan_mask = np.isnan(X_filled)
            X_filled[nan_mask] = np.take(self.running_mean, np.where(nan_mask)[1])
        
        elif self.handle_missing == 'forward_fill':
            # Forward fill (use last valid value)
            for i in range(X_filled.shape[1]):
                mask = np.isnan(X_filled[:, i])
                if mask.any():
                    X_filled[:, i][mask] = np.interp(
                        np.flatnonzero(mask),
                        np.flatnonzero(~mask),
                        X_filled[:, i][~mask]
                    )
        
        elif self.handle_missing == 'drop':
            # This would require returning mask, simplified here
            X_filled = X_filled[~np.isnan(X_filled).any(axis=1)]
        
        return X_filled
    
    def get_window_statistics(self) -> Dict[str, np.ndarray]:
        """Get statistics from current sliding window."""
        if len(self.window_buffer) == 0:
            return {}
        
        window_data = np.array(self.window_buffer)
        
        return {
            'window_mean': window_data.mean(axis=0),
            'window_std': window_data.std(axis=0),
            'window_median': np.median(window_data, axis=0),
            'window_min': window_data.min(axis=0),
            'window_max': window_data.max(axis=0)
        }
    
    def reset(self):
        """Reset all statistics (for testing new stream)."""
        self.running_mean = None
        self.running_var = None
        self.n_samples_seen = 0
        self.window_buffer.clear()
        self.feature_min = None
        self.feature_max = None
        logger.info("Preprocessor statistics reset")
    
    def get_state(self) -> Dict[str, Any]:
        """Get current state for serialization."""
        return {
            'running_mean': self.running_mean,
            'running_var': self.running_var,
            'n_samples_seen': self.n_samples_seen,
            'feature_min': self.feature_min,
            'feature_max': self.feature_max
        }
    
    def set_state(self, state: Dict[str, Any]):
        """Restore state from serialization."""
        self.running_mean = state['running_mean']
        self.running_var = state['running_var']
        self.n_samples_seen = state['n_samples_seen']
        self.feature_min = state['feature_min']
        self.feature_max = state['feature_max']


class TimeWindowTransformer:
    """
    Creates temporal features from sliding windows.
    Useful for time series anomaly detection.
    """
    
    def __init__(self, window_size: int = 10):
        """
        Initialize time window transformer.
        
        Args:
            window_size: Number of past samples to include
        """
        self.window_size = window_size
        self.history = deque(maxlen=window_size)
    
    def transform(self, x: np.ndarray) -> np.ndarray:
        """
        Transform sample by adding temporal context.
        
        Args:
            x: Current sample (n_features,)
            
        Returns:
            Augmented features with temporal statistics
        """
        self.history.append(x)
        
        if len(self.history) < 2:
            # Not enough history, return original
            return x
        
        history_array = np.array(self.history)
        
        # Compute temporal features
        temporal_features = np.concatenate([
            x,  # Current value
            history_array.mean(axis=0),  # Moving average
            history_array.std(axis=0),   # Moving std
            x - history_array[-2],       # First-order difference
        ])
        
        return temporal_features
    
    def reset(self):
        """Clear history."""
        self.history.clear()