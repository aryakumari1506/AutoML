import numpy as np
from typing import Tuple, List, Dict, Optional
import logging

logger = logging.getLogger(__name__)


class DriftInjector:
    """
    Generates controlled drift scenarios for evaluation.
    """
    
    @staticmethod
    def sudden_drift(data: np.ndarray,
                     drift_point: int,
                     magnitude: float,
                     labels: Optional[np.ndarray] = None) -> Tuple[np.ndarray, List[int]]:
        """
        Inject sudden drift at specific point.
        
        Returns:
            (modified_data, drift_points)
        """
        data_copy = data.copy()
        n_features = data.shape[1] if data.ndim > 1 else 1
        
        if data.ndim == 1:
            data_copy[drift_point:] += magnitude * np.random.randn(len(data) - drift_point)
        else:
            shift = magnitude * np.random.randn(n_features)
            data_copy[drift_point:] += shift
        
        logger.info(f"Injected sudden drift at {drift_point} with magnitude {magnitude}")
        return data_copy, [drift_point]
    
    @staticmethod
    def gradual_drift(data: np.ndarray,
                      start: int,
                      end: int,
                      magnitude: float) -> Tuple[np.ndarray, List[int]]:
        """Inject gradual drift over period."""
        data_copy = data.copy()
        transition_length = end - start
        
        for i in range(transition_length):
            alpha = i / transition_length
            if data.ndim == 1:
                data_copy[start + i] += alpha * magnitude * np.random.randn()
            else:
                shift = alpha * magnitude * np.random.randn(data.shape[1])
                data_copy[start + i] += shift
        
        logger.info(f"Injected gradual drift from {start} to {end}")
        return data_copy, list(range(start, end, transition_length // 10))
    
    @staticmethod
    def recurring_drift(data: np.ndarray,
                        period: int,
                        magnitude: float,
                        n_cycles: int = 3) -> Tuple[np.ndarray, List[int]]:
        """Inject recurring drift pattern."""
        data_copy = data.copy()
        drift_points = []
        
        for cycle in range(n_cycles):
            start = cycle * period
            end = start + period // 2
            
            if end < len(data):
                if data.ndim == 1:
                    data_copy[start:end] += magnitude * np.sin(np.linspace(0, np.pi, end - start))
                else:
                    for i in range(start, end):
                        phase = (i - start) / (end - start) * np.pi
                        data_copy[i] += magnitude * np.sin(phase) * np.random.randn(data.shape[1])
                
                drift_points.append(start)
        
        logger.info(f"Injected {n_cycles} recurring drift cycles")
        return data_copy, drift_points
    
    @staticmethod
    def noise_drift(data: np.ndarray,
                    noise_points: List[int],
                    std_multiplier: float = 2.0) -> Tuple[np.ndarray, List[int]]:
        """Inject temporary noise spikes (false alarms)."""
        data_copy = data.copy()
        
        for point in noise_points:
            if point < len(data):
                if data.ndim == 1:
                    data_copy[point] *= std_multiplier
                else:
                    data_copy[point] *= std_multiplier
        
        logger.info(f"Injected noise at {len(noise_points)} points")
        return data_copy, noise_points