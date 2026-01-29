"""
Adaptation Strategies
Concrete implementations of adaptation actions.
"""

import numpy as np
import pickle
from typing import Any, Dict, Optional
import logging

from .automl_controller import AdaptationAction

logger = logging.getLogger(__name__)


class AdaptationStrategies:
    """
    Implements concrete adaptation actions for drift handling.
    """
    
    def __init__(self):
        """Initialize adaptation strategies."""
        self.historical_models: Dict[str, bytes] = {}
        self.adaptation_count: Dict[AdaptationAction, int] = {
            action: 0 for action in AdaptationAction
        }
    
    def execute_adaptation(self,
                          action: AdaptationAction,
                          detector: Any,
                          drift_sig: Any,
                          buffer_X: Optional[np.ndarray] = None,
                          buffer_y: Optional[np.ndarray] = None) -> bool:
        """
        Execute adaptation action.
        
        Args:
            action: Adaptation action to execute
            detector: Anomaly detector or ensemble
            drift_sig: Drift signature
            buffer_X: Recent feature buffer
            buffer_y: Recent label buffer
            
        Returns:
            True if adaptation successful
        """
        try:
            if action == AdaptationAction.NO_ACTION:
                return True
            
            elif action == AdaptationAction.RESET_MODEL:
                return self.reset_model(detector)
            
            elif action == AdaptationAction.PARTIAL_RETRAIN:
                return self.partial_retrain(detector, buffer_X, buffer_y)
            
            elif action == AdaptationAction.RESIZE_WINDOW:
                return self.resize_window(detector, drift_sig)
            
            elif action == AdaptationAction.EXPAND_ENSEMBLE:
                return self.expand_ensemble(detector)
            
            elif action == AdaptationAction.REUSE_HISTORICAL:
                return self.reuse_historical_model(detector, drift_sig)
            
            elif action == AdaptationAction.PRUNE_ENSEMBLE:
                return self.prune_ensemble(detector)
            
            else:
                logger.warning(f"Unknown action: {action}")
                return False
            
        except Exception as e:
            logger.error(f"Error executing {action.name}: {e}")
            return False
    
    def reset_model(self, detector: Any) -> bool:
        """Full model reinitialization."""
        if hasattr(detector, 'reset'):
            detector.reset()
            logger.info("Model reset completed")
            self.adaptation_count[AdaptationAction.RESET_MODEL] += 1
            return True
        elif hasattr(detector, 'reset_all'):
            detector.reset_all()
            logger.info("Ensemble reset completed")
            self.adaptation_count[AdaptationAction.RESET_MODEL] += 1
            return True
        return False
    
    def partial_retrain(self,
                       detector: Any,
                       buffer_X: np.ndarray,
                       buffer_y: np.ndarray,
                       n_samples: int = 100) -> bool:
        """Retrain on recent buffer."""
        if buffer_X is None or buffer_y is None:
            return False
        
        n_samples = min(n_samples, len(buffer_X))
        
        for i in range(n_samples):
            if hasattr(detector, 'learn'):
                detector.learn(buffer_X[i], buffer_y[i])
            else:
                logger.warning("Detector does not support learn()")
                return False
        
        logger.info(f"Partial retrain on {n_samples} samples completed")
        self.adaptation_count[AdaptationAction.PARTIAL_RETRAIN] += 1
        return True
    
    def resize_window(self, detector: Any, drift_sig: Any) -> bool:
        """Adaptive window sizing."""
        if not hasattr(detector, 'window_size'):
            return False
        
        current_size = detector.window_size
        magnitude = drift_sig.magnitude
        
        # Larger drift -> larger window for stability
        scale_factor = 1 + magnitude
        new_size = int(current_size * scale_factor)
        
        # Clip to reasonable range
        new_size = min(2000, max(200, new_size))
        
        detector.window_size = new_size
        logger.info(f"Window resized: {current_size} -> {new_size}")
        self.adaptation_count[AdaptationAction.RESIZE_WINDOW] += 1
        return True
    
    def expand_ensemble(self, detector: Any) -> bool:
        """Add new base learner to ensemble."""
        if not hasattr(detector, 'add_detector'):
            return False
        
        # Add different detector type for diversity
        detector_types = ['hoeffding', 'arf', 'lr']
        import random
        new_type = random.choice(detector_types)
        
        detector.add_detector(new_type)
        logger.info(f"Ensemble expanded with {new_type}")
        self.adaptation_count[AdaptationAction.EXPAND_ENSEMBLE] += 1
        return True
    
    def prune_ensemble(self, detector: Any) -> bool:
        """Remove weakest learner from ensemble."""
        if not hasattr(detector, 'remove_detector'):
            return False
        
        # Find worst performing detector
        if hasattr(detector, 'detector_performance'):
            worst_idx = -1
            worst_perf = float('inf')
            
            for i, perf_history in enumerate(detector.detector_performance):
                if len(perf_history) > 0:
                    avg_perf = np.mean(perf_history)
                    if avg_perf < worst_perf:
                        worst_perf = avg_perf
                        worst_idx = i
            
            if worst_idx >= 0:
                detector.remove_detector(worst_idx)
                logger.info(f"Pruned detector {worst_idx} (perf={worst_perf:.3f})")
                self.adaptation_count[AdaptationAction.PRUNE_ENSEMBLE] += 1
                return True
        
        return False
    
    def reuse_historical_model(self, detector: Any, drift_sig: Any) -> bool:
        """Retrieve and load best matching historical model."""
        if drift_sig.statistical_hash is None:
            return False
        
        sig_hash = drift_sig.statistical_hash
        
        if sig_hash in self.historical_models:
            try:
                # Load serialized model
                model_state = pickle.loads(self.historical_models[sig_hash])
                
                # Restore model state
                if hasattr(detector, 'set_state'):
                    detector.set_state(model_state)
                    logger.info("Historical model loaded successfully")
                    self.adaptation_count[AdaptationAction.REUSE_HISTORICAL] += 1
                    return True
            except Exception as e:
                logger.error(f"Error loading historical model: {e}")
        
        return False
    
    def store_model(self, detector: Any, drift_sig: Any):
        """Save model for potential reuse."""
        if drift_sig.statistical_hash is None:
            return
        
        try:
            if hasattr(detector, 'get_state'):
                model_state = detector.get_state()
                self.historical_models[drift_sig.statistical_hash] = pickle.dumps(model_state)
                logger.info("Model stored for reuse")
        except Exception as e:
            logger.error(f"Error storing model: {e}")
    
    def get_adaptation_statistics(self) -> Dict:
        """Get adaptation statistics."""
        total = sum(self.adaptation_count.values())
        
        return {
            'total_adaptations': total,
            'by_action': {
                action.name: count 
                for action, count in self.adaptation_count.items()
                if count > 0
            }
        }