"""
Drift Characterizer
Novel component that classifies detected drift into actionable types.
"""

import numpy as np
from dataclasses import dataclass, asdict
from typing import Literal, Optional, List
from collections import deque
from scipy import stats
import hashlib
import json
import logging

logger = logging.getLogger(__name__)


@dataclass
class DriftSignature:
    """
    Statistical fingerprint of detected drift.
    Used for characterization and recurring pattern matching.
    """
    timestamp: int
    drift_type: Literal['sudden', 'gradual', 'recurring', 'noise']
    magnitude: float  # KL divergence or effect size
    duration: int  # estimated samples to stabilize
    affected_features: List[int]
    confidence: float  # confidence in characterization
    statistical_hash: Optional[str] = None  # for recurring pattern matching
    
    def to_dict(self) -> dict:
        """Convert to dictionary for serialization."""
        return asdict(self)
    
    @classmethod
    def from_dict(cls, data: dict):
        """Create from dictionary."""
        return cls(**data)


class DriftCharacterizer:
    """
    Classifies detected drift into actionable categories using multi-scale analysis.
    
    Drift Types:
    - Sudden: Abrupt distribution shift (high short-term rate of change)
    - Gradual: Slow transition (consistent long-term trend)
    - Recurring: Pattern matches historical drift (similarity to past)
    - Noise: Temporary fluctuation (low magnitude, no persistence)
    """
    
    def __init__(self,
                 window_short: int = 100,
                 window_long: int = 500,
                 recurring_threshold: float = 0.85,
                 noise_magnitude_threshold: float = 0.15):
        """
        Initialize drift characterizer.
        
        Args:
            window_short: Short window for rate of change
            window_long: Long window for trend analysis
            recurring_threshold: Similarity threshold for recurring detection
            noise_magnitude_threshold: Maximum magnitude for noise classification
        """
        self.window_short = window_short
        self.window_long = window_long
        self.recurring_threshold = recurring_threshold
        self.noise_magnitude_threshold = noise_magnitude_threshold
        
        # Multi-scale error tracking
        self.error_short = deque(maxlen=window_short)
        self.error_long = deque(maxlen=window_long)
        
        # Feature-wise distribution tracking
        self.feature_distributions_pre = {}
        self.feature_distributions_post = {}
        
        # Historical signatures for recurring detection
        self.signature_history: List[DriftSignature] = []
        
        # State tracking
        self.last_drift_timestamp = 0
        self.current_timestamp = 0
        
        logger.info(f"Initialized DriftCharacterizer: "
                   f"windows=({window_short}, {window_long})")
    
    def update(self, error: float, features: Optional[np.ndarray] = None):
        """
        Update internal buffers with new observation.
        
        Args:
            error: Prediction error or performance metric
            features: Feature values (optional, for feature-wise analysis)
        """
        self.error_short.append(error)
        self.error_long.append(error)
        self.current_timestamp += 1
        
        # Track feature distributions if provided
        if features is not None:
            self._update_feature_distributions(features)
    
    def characterize(self,
                     drift_detected: bool,
                     current_error: float,
                     feature_values: Optional[np.ndarray] = None) -> Optional[DriftSignature]:
        """
        Characterize detected drift into actionable type.
        
        Args:
            drift_detected: Whether drift was detected
            current_error: Current prediction error
            feature_values: Current feature values
            
        Returns:
            DriftSignature if drift detected, None otherwise
        """
        # Update buffers
        self.update(current_error, feature_values)
        
        if not drift_detected:
            return None
        
        # Insufficient data for characterization
        if len(self.error_short) < 10:
            logger.warning("Insufficient data for drift characterization")
            return None
        
        # 1. Compute rate of change at different scales
        rate_short = self._compute_rate_of_change(list(self.error_short))
        rate_long = self._compute_rate_of_change(list(self.error_long))
        
        # 2. Compute magnitude of distribution shift
        magnitude = self._compute_shift_magnitude()
        
        # 3. Classify drift type based on statistical characteristics
        drift_type, confidence = self._classify_drift_type(
            rate_short, rate_long, magnitude
        )
        
        # 4. Estimate recovery duration
        duration = self._estimate_duration(magnitude, rate_short)
        
        # 5. Identify affected features
        affected_features = self._identify_affected_features(feature_values)
        
        # 6. Create statistical hash for recurring pattern matching
        statistical_hash = None
        if drift_type == 'recurring' or drift_type == 'sudden':
            statistical_hash = self._compute_statistical_hash(feature_values)
        
        # Create signature
        signature = DriftSignature(
            timestamp=self.current_timestamp,
            drift_type=drift_type,
            magnitude=magnitude,
            duration=duration,
            affected_features=affected_features,
            confidence=confidence,
            statistical_hash=statistical_hash
        )
        
        # Store for future recurring detection
        self.signature_history.append(signature)
        self.last_drift_timestamp = self.current_timestamp
        
        logger.info(f"Drift characterized: type={drift_type}, magnitude={magnitude:.3f}, "
                   f"confidence={confidence:.3f}")
        
        return signature
    
    def _compute_rate_of_change(self, buffer: list) -> float:
        """
        Compute rate of change using linear regression slope.
        
        Args:
            buffer: List of error values
            
        Returns:
            Absolute slope value
        """
        if len(buffer) < 5:
            return 0.0
        
        y = np.array(buffer)
        x = np.arange(len(y))
        
        try:
            slope, _ = np.polyfit(x, y, 1)
            return abs(slope)
        except:
            return 0.0
    
    def _compute_shift_magnitude(self) -> float:
        """
        Compute magnitude of distribution shift using KL divergence.
        
        Returns:
            KL divergence between pre and post drift distributions
        """
        if len(self.error_short) < 20:
            return 0.0
        
        # Split window into pre/post drift
        split_point = len(self.error_short) // 2
        pre_drift = list(self.error_short)[:split_point]
        post_drift = list(self.error_short)[split_point:]
        
        return self._kl_divergence(pre_drift, post_drift)
    
    def _kl_divergence(self, P: list, Q: list) -> float:
        """
        Compute KL divergence between two distributions.
        
        Args:
            P: First distribution (samples)
            Q: Second distribution (samples)
            
        Returns:
            KL divergence D_KL(P || Q)
        """
        if len(P) < 3 or len(Q) < 3:
            return 0.0
        
        try:
            # Create histograms
            P_array = np.array(P)
            Q_array = np.array(Q)
            
            # Use common bins
            all_data = np.concatenate([P_array, Q_array])
            bins = np.linspace(all_data.min(), all_data.max(), 20)
            
            P_hist, _ = np.histogram(P_array, bins=bins, density=True)
            Q_hist, _ = np.histogram(Q_array, bins=bins, density=True)
            
            # Add small epsilon to avoid log(0)
            P_hist = P_hist + 1e-10
            Q_hist = Q_hist + 1e-10
            
            # Normalize
            P_hist = P_hist / P_hist.sum()
            Q_hist = Q_hist / Q_hist.sum()
            
            # Compute KL divergence
            kl_div = stats.entropy(P_hist, Q_hist)
            
            return float(kl_div)
            
        except Exception as e:
            logger.warning(f"Error computing KL divergence: {e}")
            return 0.0
    
    def _classify_drift_type(self,
                             rate_short: float,
                             rate_long: float,
                             magnitude: float) -> tuple[str, float]:
        """
        Classify drift type based on statistical characteristics.
        
        Args:
            rate_short: Short-term rate of change
            rate_long: Long-term rate of change
            magnitude: Shift magnitude
            
        Returns:
            (drift_type, confidence) tuple
        """
        # Thresholds (could be learned from data)
        SUDDEN_THRESHOLD = 0.3
        GRADUAL_THRESHOLD = 0.1
        
        # Check for noise first
        if magnitude < self.noise_magnitude_threshold:
            confidence = 1.0 - (magnitude / self.noise_magnitude_threshold)
            return 'noise', confidence
        
        # Check for recurring pattern
        if len(self.signature_history) > 0:
            similarity = self._match_historical_pattern(rate_short, magnitude)
            if similarity > self.recurring_threshold:
                return 'recurring', similarity
        
        # Classify based on rate of change
        if rate_short > SUDDEN_THRESHOLD and rate_long < GRADUAL_THRESHOLD:
            # High short-term change, low long-term = sudden
            confidence = min(1.0, rate_short / SUDDEN_THRESHOLD)
            return 'sudden', confidence
        
        elif rate_short > GRADUAL_THRESHOLD and rate_long > GRADUAL_THRESHOLD:
            # Sustained change = gradual
            confidence = min(1.0, (rate_short + rate_long) / (2 * GRADUAL_THRESHOLD))
            return 'gradual', confidence
        
        else:
            # Default to sudden if magnitude is significant
            confidence = magnitude
            return 'sudden', confidence
    
    def _match_historical_pattern(self,
                                   current_rate: float,
                                   current_magnitude: float) -> float:
        """
        Check if current drift matches historical patterns.
        
        Args:
            current_rate: Current rate of change
            current_magnitude: Current shift magnitude
            
        Returns:
            Similarity score (0-1)
        """
        if not self.signature_history:
            return 0.0
        
        # Compare with recent historical signatures
        similarities = []
        
        for sig in self.signature_history[-10:]:  # Last 10 drifts
            # Compute feature similarity
            rate_sim = 1.0 - min(1.0, abs(sig.magnitude - current_magnitude) / (current_magnitude + 1e-6))
            mag_sim = 1.0 - min(1.0, abs(sig.magnitude - current_magnitude))
            
            # Combined similarity
            similarity = (rate_sim + mag_sim) / 2
            similarities.append(similarity)
        
        return max(similarities) if similarities else 0.0
    
    def _estimate_duration(self, magnitude: float, rate: float) -> int:
        """
        Estimate samples until stabilization.
        
        Args:
            magnitude: Drift magnitude
            rate: Rate of change
            
        Returns:
            Estimated duration in samples
        """
        # Heuristic: larger drift + faster rate = longer recovery
        base_duration = 100
        magnitude_factor = 1 + magnitude
        rate_factor = 1 + rate
        
        estimated = int(base_duration * magnitude_factor * rate_factor)
        
        # Clip to reasonable range
        return min(1000, max(50, estimated))
    
    def _identify_affected_features(self,
                                     features: Optional[np.ndarray]) -> List[int]:
        """
        Identify which features are most affected by drift.
        
        Args:
            features: Current feature values
            
        Returns:
            List of feature indices
        """
        if features is None or len(self.feature_distributions_pre) == 0:
            return []
        
        affected = []
        
        # Compare each feature's distribution pre/post drift
        for idx in range(len(features)):
            if (idx in self.feature_distributions_pre and 
                idx in self.feature_distributions_post):
                
                pre = self.feature_distributions_pre[idx]
                post = self.feature_distributions_post[idx]
                
                if len(pre) >= 10 and len(post) >= 10:
                    kl = self._kl_divergence(list(pre), list(post))
                    
                    # Feature significantly affected if KL > threshold
                    if kl > 0.1:
                        affected.append(idx)
        
        return affected if affected else list(range(len(features)))
    
    def _compute_statistical_hash(self,
                                   features: Optional[np.ndarray]) -> str:
        """
        Create comparable signature from distribution moments.
        
        Args:
            features: Feature values
            
        Returns:
            Hash string for pattern matching
        """
        if features is None or len(features) == 0:
            return "none"
        
        try:
            # Compute distribution moments
            moments = {
                'mean': float(np.mean(features)),
                'std': float(np.std(features)),
                'skew': float(stats.skew(features)) if len(features) > 2 else 0.0,
                'kurtosis': float(stats.kurtosis(features)) if len(features) > 2 else 0.0
            }
            
            # Quantize for robustness to noise
            quantized = {k: round(v, 2) for k, v in moments.items()}
            
            # Create hash
            hash_str = json.dumps(quantized, sort_keys=True)
            return hashlib.md5(hash_str.encode()).hexdigest()[:16]
            
        except Exception as e:
            logger.warning(f"Error computing statistical hash: {e}")
            return "error"
    
    def _update_feature_distributions(self, features: np.ndarray):
        """
        Update per-feature distribution tracking.
        
        Args:
            features: Feature values
        """
        # Determine if we're in pre or post drift period
        samples_since_drift = self.current_timestamp - self.last_drift_timestamp
        
        for idx, value in enumerate(features):
            # Initialize buffers if needed
            if idx not in self.feature_distributions_pre:
                self.feature_distributions_pre[idx] = deque(maxlen=self.window_short)
                self.feature_distributions_post[idx] = deque(maxlen=self.window_short)
            
            # Add to appropriate buffer
            if samples_since_drift < self.window_short // 2:
                self.feature_distributions_post[idx].append(value)
            else:
                self.feature_distributions_pre[idx].append(value)
    
    def reset(self):
        """Reset all internal state."""
        self.error_short.clear()
        self.error_long.clear()
        self.feature_distributions_pre.clear()
        self.feature_distributions_post.clear()
        self.current_timestamp = 0
        self.last_drift_timestamp = 0
        logger.info("DriftCharacterizer reset")
    
    def get_statistics(self) -> dict:
        """Get characterizer statistics."""
        return {
            'total_drifts': len(self.signature_history),
            'drift_types': {
                dtype: sum(1 for s in self.signature_history if s.drift_type == dtype)
                for dtype in ['sudden', 'gradual', 'recurring', 'noise']
            },
            'avg_magnitude': np.mean([s.magnitude for s in self.signature_history]) 
                            if self.signature_history else 0.0,
            'avg_duration': np.mean([s.duration for s in self.signature_history]) 
                           if self.signature_history else 0
        }