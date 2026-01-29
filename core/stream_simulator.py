"""
Stream Simulator for IoT Time Series Data
Handles data ingestion, replay, and streaming simulation.
"""

import numpy as np
import pandas as pd
from typing import Iterator, Tuple, Optional, List
from pathlib import Path
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class StreamSimulator:
    """
    Simulates streaming data from static datasets.
    Supports multiple IoT/network intrusion datasets.
    """
    
    SUPPORTED_DATASETS = ['NSL-KDD', 'UNSW-NB15', 'KDD99', 'synthetic']
    
    def __init__(self, 
                 dataset_name: str = 'synthetic',
                 data_path: Optional[str] = None,
                 shuffle: bool = False,
                 random_seed: int = 42):
        """
        Initialize stream simulator.
        
        Args:
            dataset_name: Name of dataset to load
            data_path: Path to dataset file (if custom)
            shuffle: Whether to shuffle data before streaming
            random_seed: Random seed for reproducibility
        """
        self.dataset_name = dataset_name
        self.data_path = data_path
        self.shuffle = shuffle
        self.random_seed = random_seed
        
        np.random.seed(random_seed)
        
        # Load data
        self.X, self.y = self._load_data()
        self.total_samples = len(self.X)
        self.current_index = 0
        
        logger.info(f"Loaded {self.dataset_name}: {self.total_samples} samples, "
                   f"{self.X.shape[1]} features")
        
    def _load_data(self) -> Tuple[np.ndarray, np.ndarray]:
        """Load dataset based on name or path."""
        
        if self.dataset_name == 'synthetic':
            return self._generate_synthetic_data()
        
        elif self.data_path:
            return self._load_custom_data(self.data_path)
        
        else:
            # For real datasets, would load from data/raw/
            logger.warning(f"Real dataset {self.dataset_name} not implemented. "
                          f"Using synthetic data.")
            return self._generate_synthetic_data()
    
    def _generate_synthetic_data(self, 
                                  n_samples: int = 5000,
                                  n_features: int = 10,
                                  anomaly_ratio: float = 0.1) -> Tuple[np.ndarray, np.ndarray]:
        """
        Generate synthetic IoT-like time series with anomalies.
        
        Normal class: Multivariate Gaussian
        Anomaly class: Shifted Gaussian + noise
        """
        n_normal = int(n_samples * (1 - anomaly_ratio))
        n_anomaly = n_samples - n_normal
        
        # Normal samples: mean=0, std=1
        X_normal = np.random.randn(n_normal, n_features)
        y_normal = np.zeros(n_normal)
        
        # Anomaly samples: mean shifted, higher variance
        X_anomaly = np.random.randn(n_anomaly, n_features) * 2.5 + 3.0
        y_anomaly = np.ones(n_anomaly)
        
        # Combine and shuffle
        X = np.vstack([X_normal, X_anomaly])
        y = np.concatenate([y_normal, y_anomaly])
        
        if self.shuffle:
            indices = np.random.permutation(n_samples)
            X = X[indices]
            y = y[indices]
        
        return X, y
    
    def _load_custom_data(self, path: str) -> Tuple[np.ndarray, np.ndarray]:
        """Load custom CSV dataset."""
        try:
            df = pd.read_csv(path)
            
            # Assume last column is label
            X = df.iloc[:, :-1].values
            y = df.iloc[:, -1].values
            
            # Handle categorical labels
            if y.dtype == object:
                from sklearn.preprocessing import LabelEncoder
                le = LabelEncoder()
                y = le.fit_transform(y)
            
            return X.astype(np.float64), y.astype(np.int32)
        
        except Exception as e:
            logger.error(f"Failed to load custom data: {e}")
            return self._generate_synthetic_data()
    
    def stream(self, batch_size: int = 1) -> Iterator[Tuple[np.ndarray, int]]:
        """
        Stream data one sample (or batch) at a time.
        
        Args:
            batch_size: Number of samples per iteration
            
        Yields:
            (features, label) tuples
        """
        self.current_index = 0
        
        while self.current_index < self.total_samples:
            end_idx = min(self.current_index + batch_size, self.total_samples)
            
            if batch_size == 1:
                yield self.X[self.current_index], self.y[self.current_index]
            else:
                yield (self.X[self.current_index:end_idx], 
                       self.y[self.current_index:end_idx])
            
            self.current_index = end_idx
    
    def reset(self):
        """Reset stream to beginning."""
        self.current_index = 0
        logger.info("Stream reset to beginning")
    
    def get_batch(self, start: int, end: int) -> Tuple[np.ndarray, np.ndarray]:
        """Get specific range of data (for buffering)."""
        end = min(end, self.total_samples)
        return self.X[start:end], self.y[start:end]
    
    def get_statistics(self) -> dict:
        """Get dataset statistics."""
        return {
            'total_samples': self.total_samples,
            'n_features': self.X.shape[1],
            'n_classes': len(np.unique(self.y)),
            'class_distribution': {
                int(cls): int(count) 
                for cls, count in zip(*np.unique(self.y, return_counts=True))
            },
            'feature_means': self.X.mean(axis=0).tolist(),
            'feature_stds': self.X.std(axis=0).tolist()
        }


class MultiStreamSimulator:
    """
    Manages multiple concurrent data streams (for multi-sensor scenarios).
    """
    
    def __init__(self, n_streams: int = 3, **kwargs):
        """Initialize multiple stream simulators."""
        self.n_streams = n_streams
        self.streams = [
            StreamSimulator(**kwargs) 
            for _ in range(n_streams)
        ]
    
    def stream_all(self) -> Iterator[Tuple[List[np.ndarray], List[int]]]:
        """Stream from all sources simultaneously."""
        stream_iters = [s.stream() for s in self.streams]
        
        while True:
            try:
                batch = [next(it) for it in stream_iters]
                X_list = [x for x, _ in batch]
                y_list = [y for _, y in batch]
                yield X_list, y_list
            except StopIteration:
                break