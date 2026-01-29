# """
# Drift Detectors
# Wrappers around River's drift detection algorithms.
# """

# import numpy as np
# from abc import ABC, abstractmethod
# from typing import Optional
# from river import drift
# import logging

# logger = logging.getLogger(__name__)


# class DriftDetectorWrapper(ABC):
#     """
#     Base wrapper for drift detectors.
#     Provides unified interface for different detection algorithms.
#     """
    
#     def __init__(self, detector_name: str):
#         """
#         Initialize drift detector.
        
#         Args:
#             detector_name: Name of the detector
#         """
#         self.detector_name = detector_name
#         self.detector = None
#         self.drift_detected_count = 0
#         self.warning_detected_count = 0
        
#     @abstractmethod
#     def _initialize_detector(self):
#         """Initialize the specific River drift detector."""
#         pass
    
#     def update(self, value: float) -> bool:
#         """
#         Update detector with new value and check for drift.
        
#         Args:
#             value: New observation (usually prediction error or performance metric)
            
#         Returns:
#             True if drift detected
#         """
#         if self.detector is None:
#             self._initialize_detector()
        
#         self.detector.update(value)
        
#         drift_detected = self.detector.drift_detected
        
#         if drift_detected:
#             self.drift_detected_count += 1
#             logger.info(f"{self.detector_name}: Drift detected (total: {self.drift_detected_count})")
        
#         # Check for warning (if supported)
#         if hasattr(self.detector, 'warning_detected') and self.detector.warning_detected:
#             self.warning_detected_count += 1
        
#         return drift_detected
    
#     def reset(self):
#         """Reset detector state."""
#         self._initialize_detector()
#         logger.info(f"{self.detector_name} reset")
    
#     def get_statistics(self) -> dict:
#         """Get detector statistics."""
#         stats = {
#             'detector_name': self.detector_name,
#             'drift_count': self.drift_detected_count,
#             'warning_count': self.warning_detected_count
#         }
        
#         # Add detector-specific stats if available
#         if hasattr(self.detector, 'estimation'):
#             stats['estimation'] = self.detector.estimation
#         if hasattr(self.detector, 'width'):
#             stats['width'] = self.detector.width
        
#         return stats


# class ADWINDetector(DriftDetectorWrapper):
#     """
#     ADWIN (Adaptive Windowing) drift detector.
#     Maintains adaptive-size window and detects changes in data distribution.
#     """
    
#     def __init__(self, delta: float = 0.002):
#         """
#         Initialize ADWIN detector.
        
#         Args:
#             delta: Confidence parameter (smaller = more sensitive)
#         """
#         super().__init__("ADWIN")
#         self.delta = delta
#         self._initialize_detector()
    
#     def _initialize_detector(self):
#         """Initialize ADWIN."""
#         self.detector = drift.ADWIN(delta=self.delta)
#         logger.info(f"Initialized {self.detector_name} with delta={self.delta}")


# class DDMDetector(DriftDetectorWrapper):
#     """
#     DDM (Drift Detection Method) detector.
#     Monitors error rate and standard deviation.
#     """
    
#     def __init__(self, 
#                  warning_level: float = 2.0,
#                  drift_level: float = 3.0):
#         """
#         Initialize DDM detector.
        
#         Args:
#             warning_level: Threshold for warning (std deviations)
#             drift_level: Threshold for drift detection (std deviations)
#         """
#         super().__init__("DDM")
#         self.warning_level = warning_level
#         self.drift_level = drift_level
#         self._initialize_detector()
    
#     def _initialize_detector(self):
#         """Initialize DDM."""
#         self.detector = drift.DDM(
#             warning_level=self.warning_level,
#             drift_level=self.drift_level
#         )
#         logger.info(f"Initialized {self.detector_name}")


# class EDDMDetector(DriftDetectorWrapper):
#     """
#     EDDM (Early Drift Detection Method) detector.
#     Enhanced version of DDM that detects drift earlier.
#     """
    
#     def __init__(self):
#         """Initialize EDDM detector."""
#         super().__init__("EDDM")
#         self._initialize_detector()
    
#     def _initialize_detector(self):
#         """Initialize EDDM."""
#         self.detector = drift.EDDM()
#         logger.info(f"Initialized {self.detector_name}")


# class PageHinkleyDetector(DriftDetectorWrapper):
#     """
#     Page-Hinkley test for detecting changes in signal mean.
#     """
    
#     def __init__(self,
#                  min_instances: int = 30,
#                  delta: float = 0.005,
#                  threshold: float = 50,
#                  alpha: float = 1 - 0.0001):
#         """
#         Initialize Page-Hinkley detector.
        
#         Args:
#             min_instances: Minimum samples before detection
#             delta: Magnitude of changes to detect
#             threshold: Threshold for change detection
#             alpha: Confidence level
#         """
#         super().__init__("PageHinkley")
#         self.min_instances = min_instances
#         self.delta = delta
#         self.threshold = threshold
#         self.alpha = alpha
#         self._initialize_detector()
    
#     def _initialize_detector(self):
#         """Initialize Page-Hinkley."""
#         self.detector = drift.PageHinkley(
#             min_instances=self.min_instances,
#             delta=self.delta,
#             threshold=self.threshold,
#             alpha=self.alpha
#         )
#         logger.info(f"Initialized {self.detector_name}")


# class CompositeDriftDetector:
#     """
#     Combines multiple drift detectors for more robust detection.
#     Drift is confirmed when multiple detectors agree.
#     """
    
#     def __init__(self, 
#                  detectors: Optional[list] = None,
#                  agreement_threshold: float = 0.5):
#         """
#         Initialize composite detector.
        
#         Args:
#             detectors: List of DriftDetectorWrapper instances
#             agreement_threshold: Fraction of detectors that must agree
#         """
#         if detectors is None:
#             detectors = [
#                 ADWINDetector(),
#                 DDMDetector(),
#                 EDDMDetector()
#             ]
        
#         self.detectors = detectors
#         self.agreement_threshold = agreement_threshold
#         self.n_detectors = len(detectors)
        
#         logger.info(f"Initialized CompositeDriftDetector with {self.n_detectors} detectors")
    
#     def update(self, value: float) -> bool:
#         """
#         Update all detectors and check for consensus.
        
#         Args:
#             value: New observation
            
#         Returns:
#             True if drift detected by sufficient detectors
#         """
#         detections = []
        
#         for detector in self.detectors:
#             detected = detector.update(value)
#             detections.append(detected)
        
#         # Check for agreement
#         agreement_ratio = sum(detections) / self.n_detectors
#         drift_confirmed = agreement_ratio >= self.agreement_threshold
        
#         if drift_confirmed:
#             logger.info(f"Drift confirmed by {sum(detections)}/{self.n_detectors} detectors")
        
#         return drift_confirmed
    
#     def reset(self):
#         """Reset all detectors."""
#         for detector in self.detectors:
#             detector.reset()
    
#     def get_statistics(self) -> dict:
#         """Get statistics from all detectors."""
#         return {
#             'n_detectors': self.n_detectors,
#             'individual_stats': [det.get_statistics() for det in self.detectors]
#         }


# def create_drift_detector(detector_type: str, **kwargs) -> DriftDetectorWrapper:
#     """
#     Factory function to create drift detectors.
    
#     Args:
#         detector_type: Type of detector ('adwin', 'ddm', 'eddm', 'pagehinkley')
#         **kwargs: Parameters for specific detector
        
#     Returns:
#         Initialized detector instance
#     """
#     detector_map = {
#         'adwin': ADWINDetector,
#         'ddm': DDMDetector,
#         'eddm': EDDMDetector,
#         'pagehinkley': PageHinkleyDetector
#     }
    
#     if detector_type not in detector_map:
#         raise ValueError(f"Unknown detector type: {detector_type}. "
#                         f"Choose from {list(detector_map.keys())}")
    
#     return detector_map[detector_type](**kwargs)

"""
Drift Detectors
Wrappers around River's drift detection algorithms.
"""

import numpy as np
from abc import ABC, abstractmethod
from typing import Optional
from river import drift
import logging

logger = logging.getLogger(__name__)


class DriftDetectorWrapper(ABC):
    """
    Base wrapper for drift detectors.
    Provides unified interface for different detection algorithms.
    """
    
    def __init__(self, detector_name: str):
        """
        Initialize drift detector.
        
        Args:
            detector_name: Name of the detector
        """
        self.detector_name = detector_name
        self.detector = None
        self.drift_detected_count = 0
        self.warning_detected_count = 0
        
    @abstractmethod
    def _initialize_detector(self):
        """Initialize the specific River drift detector."""
        pass
    
    def update(self, value: float) -> bool:
        """
        Update detector with new value and check for drift.
        
        Args:
            value: New observation (usually prediction error or performance metric)
            
        Returns:
            True if drift detected
        """
        if self.detector is None:
            self._initialize_detector()
        
        self.detector.update(value)
        
        drift_detected = self.detector.drift_detected
        
        if drift_detected:
            self.drift_detected_count += 1
            logger.info(f"{self.detector_name}: Drift detected (total: {self.drift_detected_count})")
        
        # Check for warning (if supported)
        if hasattr(self.detector, 'warning_detected') and self.detector.warning_detected:
            self.warning_detected_count += 1
        
        return drift_detected
    
    def reset(self):
        """Reset detector state."""
        self._initialize_detector()
        logger.info(f"{self.detector_name} reset")
    
    def get_statistics(self) -> dict:
        """Get detector statistics."""
        stats = {
            'detector_name': self.detector_name,
            'drift_count': self.drift_detected_count,
            'warning_count': self.warning_detected_count
        }
        
        # Add detector-specific stats if available
        if hasattr(self.detector, 'estimation'):
            stats['estimation'] = self.detector.estimation
        if hasattr(self.detector, 'width'):
            stats['width'] = self.detector.width
        
        return stats


class ADWINDetector(DriftDetectorWrapper):
    """
    ADWIN (Adaptive Windowing) drift detector.
    Maintains adaptive-size window and detects changes in data distribution.
    """
    
    def __init__(self, delta: float = 0.002):
        """
        Initialize ADWIN detector.
        
        Args:
            delta: Confidence parameter (smaller = more sensitive)
        """
        super().__init__("ADWIN")
        self.delta = delta
        self._initialize_detector()
    
    def _initialize_detector(self):
        """Initialize ADWIN."""
        self.detector = drift.ADWIN(delta=self.delta)
        logger.info(f"Initialized {self.detector_name} with delta={self.delta}")


class KSWINDetector(DriftDetectorWrapper):
    """
    KSWIN (Kolmogorov-Smirnov Windowing) drift detector.
    Uses statistical test to detect distribution changes.
    """
    
    def __init__(self, alpha: float = 0.005, window_size: int = 300):
        """
        Initialize KSWIN detector.
        
        Args:
            alpha: Significance level
            window_size: Size of the sliding window
        """
        super().__init__("KSWIN")
        self.alpha = alpha
        self.window_size = window_size
        self._initialize_detector()
    
    def _initialize_detector(self):
        """Initialize KSWIN."""
        self.detector = drift.KSWIN(alpha=self.alpha, window_size=self.window_size)
        logger.info(f"Initialized {self.detector_name} with alpha={self.alpha}")


class PageHinkleyDetector(DriftDetectorWrapper):
    """
    Page-Hinkley test for detecting changes in signal mean.
    """
    
    def __init__(self,
                 min_instances: int = 30,
                 delta: float = 0.005,
                 threshold: float = 50,
                 alpha: float = 1 - 0.0001):
        """
        Initialize Page-Hinkley detector.
        
        Args:
            min_instances: Minimum samples before detection
            delta: Magnitude of changes to detect
            threshold: Threshold for change detection
            alpha: Confidence level
        """
        super().__init__("PageHinkley")
        self.min_instances = min_instances
        self.delta = delta
        self.threshold = threshold
        self.alpha = alpha
        self._initialize_detector()
    
    def _initialize_detector(self):
        """Initialize Page-Hinkley."""
        self.detector = drift.PageHinkley(
            min_instances=self.min_instances,
            delta=self.delta,
            threshold=self.threshold,
            alpha=self.alpha
        )
        logger.info(f"Initialized {self.detector_name}")


class CompositeDriftDetector:
    """
    Combines multiple drift detectors for more robust detection.
    Drift is confirmed when multiple detectors agree.
    """
    
    def __init__(self, 
                 detectors: Optional[list] = None,
                 agreement_threshold: float = 0.5):
        """
        Initialize composite detector.
        
        Args:
            detectors: List of DriftDetectorWrapper instances
            agreement_threshold: Fraction of detectors that must agree
        """
        if detectors is None:
            detectors = [
                ADWINDetector(),
                KSWINDetector(),
                PageHinkleyDetector()
            ]
        
        self.detectors = detectors
        self.agreement_threshold = agreement_threshold
        self.n_detectors = len(detectors)
        
        logger.info(f"Initialized CompositeDriftDetector with {self.n_detectors} detectors")
    
    def update(self, value: float) -> bool:
        """
        Update all detectors and check for consensus.
        
        Args:
            value: New observation
            
        Returns:
            True if drift detected by sufficient detectors
        """
        detections = []
        
        for detector in self.detectors:
            detected = detector.update(value)
            detections.append(detected)
        
        # Check for agreement
        agreement_ratio = sum(detections) / self.n_detectors
        drift_confirmed = agreement_ratio >= self.agreement_threshold
        
        if drift_confirmed:
            logger.info(f"Drift confirmed by {sum(detections)}/{self.n_detectors} detectors")
        
        return drift_confirmed
    
    def reset(self):
        """Reset all detectors."""
        for detector in self.detectors:
            detector.reset()
    
    def get_statistics(self) -> dict:
        """Get statistics from all detectors."""
        return {
            'n_detectors': self.n_detectors,
            'individual_stats': [det.get_statistics() for det in self.detectors]
        }


def create_drift_detector(detector_type: str, **kwargs) -> DriftDetectorWrapper:
    """
    Factory function to create drift detectors.
    
    Args:
        detector_type: Type of detector ('adwin', 'kswin', 'pagehinkley')
        **kwargs: Parameters for specific detector
        
    Returns:
        Initialized detector instance
    """
    detector_map = {
        'adwin': ADWINDetector,
        'kswin': KSWINDetector,
        'pagehinkley': PageHinkleyDetector
    }
    
    if detector_type not in detector_map:
        raise ValueError(f"Unknown detector type: {detector_type}. "
                        f"Choose from {list(detector_map.keys())}")
    
    return detector_map[detector_type](**kwargs)