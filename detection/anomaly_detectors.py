"""
Anomaly Detectors using River
Wrappers around River's online learning models for anomaly detection.
"""

import numpy as np
from abc import ABC, abstractmethod
from typing import Dict, Any, Optional
from river import tree, ensemble, linear_model, metrics
import logging

logger = logging.getLogger(__name__)


class RiverAnomalyDetector(ABC):
    """
    Base class for River-based anomaly detectors.
    Provides common interface for online learning models.
    """
    
    def __init__(self, model_name: str):
        """
        Initialize detector.
        
        Args:
            model_name: Name of the detection model
        """
        self.model_name = model_name
        self.model = None
        self.n_samples_trained = 0
        
        # Performance tracking
        self.metric = metrics.Accuracy()
        self.predictions_history = []
        
    @abstractmethod
    def _initialize_model(self):
        """Initialize the specific River model."""
        pass
    
    def predict(self, x: np.ndarray) -> int:
        """
        Predict anomaly label for sample.
        
        Args:
            x: Input features (n_features,)
            
        Returns:
            Predicted label (0=normal, 1=anomaly)
        """
        if self.model is None:
            self._initialize_model()
        
        # Convert numpy array to dict (River format)
        x_dict = self._to_river_format(x)
        
        # Predict
        try:
            prediction = self.model.predict_one(x_dict)
            # Handle None prediction (untrained model)
            if prediction is None:
                prediction = 0
            prediction = int(prediction)
        except Exception as e:
            logger.warning(f"Prediction error: {e}, returning 0")
            prediction = 0
        
        self.predictions_history.append(prediction)
        
        return prediction
    
    def predict_proba(self, x: np.ndarray) -> Dict[int, float]:
        """
        Predict probability distribution over labels.
        
        Args:
            x: Input features
            
        Returns:
            Dictionary mapping labels to probabilities
        """
        if self.model is None:
            self._initialize_model()
        
        x_dict = self._to_river_format(x)
        
        try:
            proba = self.model.predict_proba_one(x_dict)
            if proba is None or len(proba) == 0:
                return {0: 0.5, 1: 0.5}
            return proba
        except:
            return {0: 0.5, 1: 0.5}
    
    def learn(self, x: np.ndarray, y: int):
        """
        Update model with new labeled sample.
        
        Args:
            x: Input features
            y: True label
        """
        if self.model is None:
            self._initialize_model()
        
        x_dict = self._to_river_format(x)
        
        # Learn from sample
        self.model.learn_one(x_dict, y)
        self.n_samples_trained += 1
        
        # Update metrics (if we have a prediction)
        if len(self.predictions_history) > 0:
            y_pred = self.predictions_history[-1]
            self.metric.update(y, y_pred)
    
    def _to_river_format(self, x: np.ndarray) -> Dict[str, float]:
        """
        Convert numpy array to River's dict format.
        
        Args:
            x: Input array
            
        Returns:
            Dictionary with feature names as keys
        """
        if x.ndim == 0:
            return {'f0': float(x)}
        return {f'f{i}': float(val) for i, val in enumerate(x)}
    
    def get_performance(self) -> Dict[str, float]:
        """Get current performance metrics."""
        return {
            'accuracy': self.metric.get(),
            'n_samples_trained': self.n_samples_trained
        }
    
    def reset(self):
        """Reset model to initial state."""
        self._initialize_model()
        self.n_samples_trained = 0
        self.metric = metrics.Accuracy()
        self.predictions_history = []
        logger.info(f"{self.model_name} reset")


class HoeffdingTreeDetector(RiverAnomalyDetector):
    """
    Hoeffding Tree (VFDT) for anomaly detection.
    Fast, incremental decision tree learner.
    """
    
    def __init__(self, 
                 grace_period: int = 200,
                 max_depth: Optional[int] = None,
                 delta: float = 1e-7):
        """
        Initialize Hoeffding Tree detector.
        
        Args:
            grace_period: Number of instances between split attempts
            max_depth: Maximum tree depth
            delta: Confidence level for splitting (Hoeffding bound parameter)
        """
        super().__init__("HoeffdingTree")
        self.grace_period = grace_period
        self.max_depth = max_depth
        self.delta = delta
        self._initialize_model()
    
    def _initialize_model(self):
        """Initialize Hoeffding Tree."""
        self.model = tree.HoeffdingTreeClassifier(
            grace_period=self.grace_period,
            max_depth=self.max_depth,
            delta=self.delta
        )
        logger.info(f"Initialized {self.model_name}")

# class AdaptiveRandomForestDetector(RiverAnomalyDetector):
#     """
#     Adaptive Random Forest for streaming anomaly detection.
#     Ensemble of Hoeffding Trees with drift adaptation.
#     """
    
#     def __init__(self,
#                  n_models: int = 10,
#                  max_features: str = 'sqrt',
#                  lambda_value: int = 6):
#         """
#         Initialize ARF detector.
        
#         Args:
#             n_models: Number of trees in the forest
#             max_features: Features per split ('sqrt', 'log2', int, or None)
#             lambda_value: Poisson distribution parameter for bagging
#         """
#         super().__init__("AdaptiveRandomForest")
#         self.n_models = n_models
#         self.max_features = max_features
#         self.lambda_value = lambda_value
#         self._initialize_model()
    
#     def _initialize_model(self):
#         """Initialize ARF."""
#         self.model = ensemble.AdaptiveRandomForestClassifier(
#             n_models=self.n_models,
#             max_features=self.max_features,
#             lambda_value=self.lambda_value
#         )
#         logger.info(f"Initialized {self.model_name} with {self.n_models} trees")

class AdaptiveRandomForestDetector(RiverAnomalyDetector):
    """
    ADWIN Bagging for streaming anomaly detection.
    Adaptive ensemble with drift detection.
    """
    
    def __init__(self,
                 n_models: int = 10):
        """
        Initialize ADWIN Bagging detector.
        
        Args:
            n_models: Number of models in the ensemble
        """
        super().__init__("ADWINBagging")
        self.n_models = n_models
        self._initialize_model()
    
    def _initialize_model(self):
        """Initialize ADWIN Bagging."""
        base_model = tree.HoeffdingTreeClassifier()
        self.model = ensemble.ADWINBaggingClassifier(
            model=base_model,
            n_models=self.n_models
        )
        logger.info(f"Initialized {self.model_name} with {self.n_models} models")
        
class OnlineLogisticRegressionDetector(RiverAnomalyDetector):
    """
    Online Logistic Regression for anomaly detection.
    Simple linear model with SGD updates.
    """
    
    def __init__(self,
                 optimizer: Optional[Any] = None,
                 l2: float = 0.0):
        """
        Initialize Online LR detector.
        
        Args:
            optimizer: River optimizer (default: SGD)
            l2: L2 regularization parameter
        """
        super().__init__("OnlineLogisticRegression")
        self.optimizer = optimizer
        self.l2 = l2
        self._initialize_model()
    
    def _initialize_model(self):
        """Initialize Logistic Regression."""
        from river import optim
        
        if self.optimizer is None:
            self.optimizer = optim.SGD(lr=0.01)
        
        self.model = linear_model.LogisticRegression(
            optimizer=self.optimizer,
            l2=self.l2
        )
        logger.info(f"Initialized {self.model_name}")


class StreamingKNNDetector(RiverAnomalyDetector):
    """
    K-Nearest Neighbors for streaming anomaly detection.
    Uses distance-based anomaly scoring.
    """
    
    def __init__(self, 
                 n_neighbors: int = 5,
                 window_size: int = 1000):
        """
        Initialize KNN detector.
        
        Args:
            n_neighbors: Number of neighbors
            window_size: Size of sample buffer
        """
        super().__init__("StreamingKNN")
        self.n_neighbors = n_neighbors
        self.window_size = window_size
        self._initialize_model()
    
    def _initialize_model(self):
        """Initialize KNN."""
        from river import neighbors
        
        self.model = neighbors.KNNClassifier(
            n_neighbors=self.n_neighbors,
            window_size=self.window_size
        )
        logger.info(f"Initialized {self.model_name} with k={self.n_neighbors}")


def create_detector(detector_type: str, **kwargs) -> RiverAnomalyDetector:
    """
    Factory function to create detectors.
    
    Args:
        detector_type: Type of detector ('hoeffding', 'arf', 'lr', 'knn')
        **kwargs: Parameters for specific detector
        
    Returns:
        Initialized detector instance
    """
    detector_map = {
        'hoeffding': HoeffdingTreeDetector,
        'arf': AdaptiveRandomForestDetector,
        'lr': OnlineLogisticRegressionDetector,
        'knn': StreamingKNNDetector
    }
    
    if detector_type not in detector_map:
        raise ValueError(f"Unknown detector type: {detector_type}. "
                        f"Choose from {list(detector_map.keys())}")
    
    return detector_map[detector_type](**kwargs)