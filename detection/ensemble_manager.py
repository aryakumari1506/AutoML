"""
Ensemble Manager
Manages dynamic ensemble of anomaly detectors with weighted voting.
"""

import numpy as np
from typing import List, Dict, Any, Optional
from collections import deque
import logging

from .anomaly_detectors import RiverAnomalyDetector, create_detector

logger = logging.getLogger(__name__)


class EnsembleManager:
    """
    Dynamic ensemble that manages multiple anomaly detectors.
    Supports adding/removing models and weighted voting.
    """
    
    def __init__(self,
                 base_detectors: Optional[List[str]] = None,
                 voting: str = 'soft',
                 weight_strategy: str = 'performance'):
        """
        Initialize ensemble manager.
        
        Args:
            base_detectors: List of detector types to initialize
            voting: 'soft' (probability), 'hard' (majority), or 'weighted'
            weight_strategy: How to weight models ('uniform', 'performance', 'recency')
        """
        self.voting = voting
        self.weight_strategy = weight_strategy
        
        # Ensemble components
        self.detectors: List[RiverAnomalyDetector] = []
        self.detector_weights: List[float] = []
        self.detector_performance: List[deque] = []
        
        # Tracking
        self.n_predictions = 0
        self.ensemble_accuracy_history = deque(maxlen=1000)
        
        # Initialize base detectors
        if base_detectors is None:
            base_detectors = ['hoeffding', 'arf', 'lr']
        
        for det_type in base_detectors:
            self.add_detector(det_type)
        
        logger.info(f"Initialized EnsembleManager with {len(self.detectors)} detectors")
    
    def add_detector(self, detector_type: str, **kwargs):
        """
        Add new detector to ensemble.
        
        Args:
            detector_type: Type of detector to add
            **kwargs: Parameters for detector initialization
        """
        detector = create_detector(detector_type, **kwargs)
        self.detectors.append(detector)
        self.detector_weights.append(1.0)
        self.detector_performance.append(deque(maxlen=100))
        
        logger.info(f"Added {detector_type} detector to ensemble "
                   f"(total: {len(self.detectors)})")
    
    def remove_detector(self, index: int):
        """
        Remove detector from ensemble.
        
        Args:
            index: Index of detector to remove
        """
        if 0 <= index < len(self.detectors):
            removed = self.detectors.pop(index)
            self.detector_weights.pop(index)
            self.detector_performance.pop(index)
            logger.info(f"Removed {removed.model_name} from ensemble")
    
    def predict(self, x: np.ndarray) -> int:
        """
        Ensemble prediction using voting.
        
        Args:
            x: Input features
            
        Returns:
            Predicted label
        """
        if len(self.detectors) == 0:
            return 0
        
        predictions = []
        probas = []
        
        for detector in self.detectors:
            pred = detector.predict(x)
            predictions.append(pred)
            
            if self.voting == 'soft':
                proba = detector.predict_proba(x)
                probas.append(proba.get(1, 0.5))  # Probability of anomaly
        
        self.n_predictions += 1
        
        # Apply voting strategy
        if self.voting == 'hard':
            # Majority voting
            ensemble_pred = int(np.round(np.mean(predictions)))
        
        elif self.voting == 'soft':
            # Weighted average of probabilities
            weighted_proba = np.average(probas, weights=self.detector_weights[:len(probas)])
            ensemble_pred = 1 if weighted_proba > 0.5 else 0
        
        elif self.voting == 'weighted':
            # Weighted majority
            weighted_votes = np.average(predictions, weights=self.detector_weights[:len(predictions)])
            ensemble_pred = int(np.round(weighted_votes))
        
        else:
            ensemble_pred = int(np.round(np.mean(predictions)))
        
        return ensemble_pred
    
    def learn(self, x: np.ndarray, y: int):
        """
        Update all detectors with labeled sample.
        
        Args:
            x: Input features
            y: True label
        """
        # Get predictions before learning
        predictions = [det.predict(x) for det in self.detectors]
        
        # Update each detector
        for i, detector in enumerate(self.detectors):
            detector.learn(x, y)
            
            # Track individual performance
            correct = int(predictions[i] == y)
            self.detector_performance[i].append(correct)
        
        # Update weights based on recent performance
        self._update_weights()
        
        # Track ensemble accuracy
        ensemble_pred = self.predict(x)
        self.ensemble_accuracy_history.append(int(ensemble_pred == y))
    
    def _update_weights(self):
        """Update detector weights based on strategy."""
        if self.weight_strategy == 'uniform':
            self.detector_weights = [1.0] * len(self.detectors)
        
        elif self.weight_strategy == 'performance':
            # Weight by recent accuracy
            for i, perf_history in enumerate(self.detector_performance):
                if len(perf_history) > 0:
                    accuracy = np.mean(perf_history)
                    self.detector_weights[i] = max(0.1, accuracy)
                else:
                    self.detector_weights[i] = 1.0
        
        elif self.weight_strategy == 'recency':
            # Exponential decay (newer detectors weighted more)
            for i in range(len(self.detectors)):
                age = len(self.detectors) - i
                self.detector_weights[i] = np.exp(-0.1 * age)
        
        # Normalize weights
        total_weight = sum(self.detector_weights)
        if total_weight > 0:
            self.detector_weights = [w / total_weight for w in self.detector_weights]
    
    def get_ensemble_performance(self) -> Dict[str, Any]:
        """Get performance metrics for ensemble and individual detectors."""
        ensemble_acc = (np.mean(self.ensemble_accuracy_history) 
                       if len(self.ensemble_accuracy_history) > 0 else 0.0)
        
        individual_perfs = []
        for i, detector in enumerate(self.detectors):
            perf = detector.get_performance()
            perf['weight'] = self.detector_weights[i]
            perf['recent_accuracy'] = (np.mean(self.detector_performance[i]) 
                                       if len(self.detector_performance[i]) > 0 else 0.0)
            individual_perfs.append({
                'name': detector.model_name,
                'metrics': perf
            })
        
        return {
            'ensemble_accuracy': ensemble_acc,
            'n_predictions': self.n_predictions,
            'n_detectors': len(self.detectors),
            'individual_performance': individual_perfs
        }
    
    def reset_all(self):
        """Reset all detectors in ensemble."""
        for detector in self.detectors:
            detector.reset()
        
        self.detector_performance = [deque(maxlen=100) for _ in self.detectors]
        self.detector_weights = [1.0] * len(self.detectors)
        self.n_predictions = 0
        self.ensemble_accuracy_history.clear()
        
        logger.info("All detectors in ensemble reset")
    
    def get_state(self) -> Dict[str, Any]:
        """Get current state for serialization."""
        return {
            'voting': self.voting,
            'weight_strategy': self.weight_strategy,
            'n_detectors': len(self.detectors),
            'detector_types': [det.model_name for det in self.detectors],
            'weights': self.detector_weights,
            'n_predictions': self.n_predictions
        }


class AdaptiveEnsemble(EnsembleManager):
    """
    Adaptive ensemble that automatically adjusts composition based on performance.
    Can prune weak learners and add new ones.
    """
    
    def __init__(self,
                 max_detectors: int = 10,
                 min_detectors: int = 3,
                 prune_threshold: float = 0.4,
                 **kwargs):
        """
        Initialize adaptive ensemble.
        
        Args:
            max_detectors: Maximum number of detectors
            min_detectors: Minimum number of detectors
            prune_threshold: Remove detectors below this accuracy
            **kwargs: Arguments for EnsembleManager
        """
        super().__init__(**kwargs)
        self.max_detectors = max_detectors
        self.min_detectors = min_detectors
        self.prune_threshold = prune_threshold
        
        self.adaptation_count = 0
    
    def adapt(self):
        """
        Adapt ensemble composition based on performance.
        Prune weak learners and add new ones if needed.
        """
        # Prune weak detectors
        if len(self.detectors) > self.min_detectors:
            for i in reversed(range(len(self.detectors))):
                if len(self.detector_performance[i]) >= 50:
                    accuracy = np.mean(self.detector_performance[i])
                    if accuracy < self.prune_threshold:
                        logger.info(f"Pruning detector {i} with accuracy {accuracy:.3f}")
                        self.remove_detector(i)
                        self.adaptation_count += 1
        
        # Add new detector if below max
        if len(self.detectors) < self.max_detectors:
            # Diversify: add different type than existing
            existing_types = set(det.model_name for det in self.detectors)
            all_types = ['hoeffding', 'arf', 'lr', 'knn']
            available_types = [t for t in all_types 
                              if create_detector(t).model_name not in existing_types]
            
            if available_types:
                new_type = np.random.choice(available_types)
                self.add_detector(new_type)
                self.adaptation_count += 1
                logger.info(f"Added new {new_type} detector")
    
    def learn(self, x: np.ndarray, y: int):
        """Override learn to trigger periodic adaptation."""
        super().learn(x, y)
        
        # Adapt every 500 samples
        if self.n_predictions % 500 == 0:
            self.adapt()