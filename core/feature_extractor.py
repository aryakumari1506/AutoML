"""
Feature Extractor
Extracts statistical and temporal features from streaming data.
"""

import numpy as np
from collections import deque
from typing import Dict, List
from scipy import stats
from scipy.fft import fft
import logging

logger = logging.getLogger(__name__)


class FeatureExtractor:
    """
    Extracts rich statistical features from streaming time series data.
    Includes temporal, frequency, and distribution features.
    """
    
    def __init__(self, 
                 window_size: int = 50,
                 extract_temporal: bool = True,
                 extract_frequency: bool = True,
                 extract_statistical: bool = True):
        """
        Initialize feature extractor.
        
        Args:
            window_size: Size of sliding window for feature computation
            extract_temporal: Extract temporal features (trends, differences)
            extract_frequency: Extract frequency domain features (FFT)
            extract_statistical: Extract statistical features (moments, quantiles)
        """
        self.window_size = window_size
        self.extract_temporal = extract_temporal
        self.extract_frequency = extract_frequency
        self.extract_statistical = extract_statistical
        
        # Sliding windows per feature
        self.feature_windows = {}
        
        logger.info(f"Initialized FeatureExtractor: window_size={window_size}")
    
    def extract(self, x: np.ndarray, feature_idx: int = 0) -> Dict[str, float]:
        """
        Extract features from single sample.
        
        Args:
            x: Input sample (can be scalar or vector)
            feature_idx: Index of feature to extract from (if x is vector)
            
        Returns:
            Dictionary of extracted features
        """
        # Handle vector input
        if x.ndim > 0 and len(x) > 1:
            value = x[feature_idx]
        else:
            value = float(x)
        
        # Initialize window for this feature if needed
        if feature_idx not in self.feature_windows:
            self.feature_windows[feature_idx] = deque(maxlen=self.window_size)
        
        # Add current value to window
        self.feature_windows[feature_idx].append(value)
        
        features = {'raw_value': value}
        
        # Need sufficient history for meaningful features
        if len(self.feature_windows[feature_idx]) < 3:
            return features
        
        window_data = np.array(self.feature_windows[feature_idx])
        
        # Extract different feature types
        if self.extract_statistical:
            features.update(self._extract_statistical_features(window_data))
        
        if self.extract_temporal:
            features.update(self._extract_temporal_features(window_data))
        
        if self.extract_frequency and len(window_data) >= 8:
            features.update(self._extract_frequency_features(window_data))
        
        return features
    
    def extract_all_features(self, x: np.ndarray) -> np.ndarray:
        """
        Extract features from all dimensions of input.
        
        Args:
            x: Input vector (n_features,)
            
        Returns:
            Concatenated feature vector
        """
        all_features = []
        
        if x.ndim == 0 or len(x) == 1:
            # Single feature
            feat_dict = self.extract(x, 0)
            all_features = list(feat_dict.values())
        else:
            # Multiple features
            for i in range(len(x)):
                feat_dict = self.extract(x, i)
                all_features.extend(feat_dict.values())
        
        return np.array(all_features)
    
    def _extract_statistical_features(self, window: np.ndarray) -> Dict[str, float]:
        """
        Extract statistical features: mean, std, skewness, kurtosis, quantiles.
        
        Args:
            window: Array of historical values
            
        Returns:
            Dictionary of statistical features
        """
        features = {}
        
        try:
            features['mean'] = np.mean(window)
            features['std'] = np.std(window)
            features['var'] = np.var(window)
            features['min'] = np.min(window)
            features['max'] = np.max(window)
            features['range'] = features['max'] - features['min']
            features['median'] = np.median(window)
            
            # Quantiles
            features['q25'] = np.percentile(window, 25)
            features['q75'] = np.percentile(window, 75)
            features['iqr'] = features['q75'] - features['q25']
            
            # Higher moments
            if len(window) >= 3:
                features['skewness'] = stats.skew(window)
                features['kurtosis'] = stats.kurtosis(window)
            
            # Coefficient of variation
            if features['mean'] != 0:
                features['cv'] = features['std'] / abs(features['mean'])
            else:
                features['cv'] = 0.0
                
        except Exception as e:
            logger.warning(f"Error extracting statistical features: {e}")
        
        return features
    
    def _extract_temporal_features(self, window: np.ndarray) -> Dict[str, float]:
        """
        Extract temporal features: trends, differences, autocorrelation.
        
        Args:
            window: Array of historical values
            
        Returns:
            Dictionary of temporal features
        """
        features = {}
        
        try:
            # Current vs. recent mean
            features['deviation_from_mean'] = window[-1] - np.mean(window[:-1])
            
            # First-order difference
            if len(window) >= 2:
                features['first_diff'] = window[-1] - window[-2]
                features['abs_first_diff'] = abs(features['first_diff'])
            
            # Second-order difference (acceleration)
            if len(window) >= 3:
                features['second_diff'] = (window[-1] - window[-2]) - (window[-2] - window[-3])
            
            # Trend (linear regression slope)
            if len(window) >= 5:
                x = np.arange(len(window))
                slope, _ = np.polyfit(x, window, 1)
                features['trend_slope'] = slope
            
            # Rate of change
            if len(window) >= 2 and window[-2] != 0:
                features['rate_of_change'] = (window[-1] - window[-2]) / abs(window[-2])
            else:
                features['rate_of_change'] = 0.0
            
            # Autocorrelation (lag-1)
            if len(window) >= 10:
                features['autocorr_lag1'] = np.corrcoef(window[:-1], window[1:])[0, 1]
                if np.isnan(features['autocorr_lag1']):
                    features['autocorr_lag1'] = 0.0
            
            # Number of zero crossings (around mean)
            mean_centered = window - np.mean(window)
            features['zero_crossings'] = np.sum(np.diff(np.sign(mean_centered)) != 0)
            
        except Exception as e:
            logger.warning(f"Error extracting temporal features: {e}")
        
        return features
    
    def _extract_frequency_features(self, window: np.ndarray) -> Dict[str, float]:
        """
        Extract frequency domain features using FFT.
        
        Args:
            window: Array of historical values
            
        Returns:
            Dictionary of frequency features
        """
        features = {}
        
        try:
            # Apply FFT
            fft_vals = fft(window)
            fft_mag = np.abs(fft_vals)[:len(window)//2]
            
            # Dominant frequency
            if len(fft_mag) > 0:
                features['dominant_freq_idx'] = np.argmax(fft_mag)
                features['dominant_freq_mag'] = np.max(fft_mag)
            
            # Spectral energy
            features['spectral_energy'] = np.sum(fft_mag ** 2)
            
            # Spectral entropy
            if features['spectral_energy'] > 0:
                psd = fft_mag ** 2 / features['spectral_energy']
                psd = psd[psd > 0]  # Remove zeros
                features['spectral_entropy'] = -np.sum(psd * np.log2(psd))
            else:
                features['spectral_entropy'] = 0.0
            
            # Spectral centroid (center of mass of spectrum)
            freqs = np.arange(len(fft_mag))
            if features['spectral_energy'] > 0:
                features['spectral_centroid'] = np.sum(freqs * fft_mag) / np.sum(fft_mag)
            else:
                features['spectral_centroid'] = 0.0
                
        except Exception as e:
            logger.warning(f"Error extracting frequency features: {e}")
        
        return features
    
    def get_feature_names(self) -> List[str]:
        """Get list of all possible feature names."""
        feature_names = ['raw_value']
        
        if self.extract_statistical:
            feature_names.extend([
                'mean', 'std', 'var', 'min', 'max', 'range', 'median',
                'q25', 'q75', 'iqr', 'skewness', 'kurtosis', 'cv'
            ])
        
        if self.extract_temporal:
            feature_names.extend([
                'deviation_from_mean', 'first_diff', 'abs_first_diff',
                'second_diff', 'trend_slope', 'rate_of_change',
                'autocorr_lag1', 'zero_crossings'
            ])
        
        if self.extract_frequency:
            feature_names.extend([
                'dominant_freq_idx', 'dominant_freq_mag',
                'spectral_energy', 'spectral_entropy', 'spectral_centroid'
            ])
        
        return feature_names
    
    def reset(self):
        """Clear all feature windows."""
        self.feature_windows = {}
        logger.info("Feature windows reset")


class AggregateFeatureExtractor:
    """
    Extracts features across multiple dimensions simultaneously.
    Useful for multivariate anomaly detection.
    """
    
    def __init__(self, n_features: int, window_size: int = 50):
        """
        Initialize aggregate feature extractor.
        
        Args:
            n_features: Number of input features
            window_size: Size of sliding window
        """
        self.n_features = n_features
        self.window_size = window_size
        self.window = deque(maxlen=window_size)
    
    def extract(self, x: np.ndarray) -> Dict[str, float]:
        """
        Extract aggregate features across all dimensions.
        
        Args:
            x: Input vector (n_features,)
            
        Returns:
            Dictionary of aggregate features
        """
        self.window.append(x)
        
        if len(self.window) < 2:
            return {}
        
        window_matrix = np.array(self.window)
        features = {}
        
        # Cross-feature correlation
        if len(self.window) >= 10:
            corr_matrix = np.corrcoef(window_matrix.T)
            features['mean_correlation'] = np.mean(np.abs(corr_matrix[np.triu_indices_from(corr_matrix, k=1)]))
            features['max_correlation'] = np.max(np.abs(corr_matrix[np.triu_indices_from(corr_matrix, k=1)]))
        
        # Global statistics
        features['global_mean'] = np.mean(window_matrix)
        features['global_std'] = np.std(window_matrix)
        
        # Mahalanobis distance (anomaly score)
        try:
            cov = np.cov(window_matrix.T)
            inv_cov = np.linalg.pinv(cov)
            mean_vec = np.mean(window_matrix, axis=0)
            diff = x - mean_vec
            features['mahalanobis_dist'] = np.sqrt(diff @ inv_cov @ diff)
        except:
            features['mahalanobis_dist'] = 0.0
        
        return features