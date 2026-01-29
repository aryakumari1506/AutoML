import pandas as pd
import numpy as np
from collections import deque
from dataclasses import dataclass, field
from typing import List, Optional
import logging
from typing import Dict

logger = logging.getLogger(__name__)


@dataclass
class MetricsSnapshot:
    """Single time point metrics."""
    timestamp: int
    y_true: int
    y_pred: int
    accuracy: float
    drift_detected: bool
    drift_type: Optional[str] = None
    adaptation_action: Optional[str] = None
    adaptation_cost: float = 0.0


class MetricsTracker:
    """
    Comprehensive metrics tracking for evaluation.
    """
    
    def __init__(self, window_size: int = 100):
        """
        Initialize tracker.
        
        Args:
            window_size: Window for running metrics
        """
        self.window_size = window_size
        
        # Per-sample tracking
        self.snapshots: List[MetricsSnapshot] = []
        
        # Running metrics
        self.accuracy_buffer = deque(maxlen=window_size)
        self.precision_buffer = deque(maxlen=window_size)
        self.recall_buffer = deque(maxlen=window_size)
        
        # Drift tracking
        self.drift_ground_truth: List[int] = []
        self.drift_detections: List[int] = []
        
        # Adaptation tracking
        self.adaptation_history: List[Dict] = []
        
        # Recovery tracking
        self.last_drift_timestamp = -1
        self.pre_drift_accuracy = 1.0
        
    def update(self,
               timestamp: int,
               y_true: int,
               y_pred: int,
               drift_detected: bool = False,
               drift_type: Optional[str] = None,
               adaptation_action: Optional[str] = None,
               adaptation_cost: float = 0.0):
        """Update metrics with new prediction."""
        
        # Compute running accuracy
        correct = int(y_true == y_pred)
        self.accuracy_buffer.append(correct)
        
        running_accuracy = sum(self.accuracy_buffer) / len(self.accuracy_buffer)
        
        # Create snapshot
        snapshot = MetricsSnapshot(
            timestamp=timestamp,
            y_true=y_true,
            y_pred=y_pred,
            accuracy=running_accuracy,
            drift_detected=drift_detected,
            drift_type=drift_type,
            adaptation_action=adaptation_action,
            adaptation_cost=adaptation_cost
        )
        
        self.snapshots.append(snapshot)
        
        # Track drift
        if drift_detected:
            self.drift_detections.append(timestamp)
            self.last_drift_timestamp = timestamp
            self.pre_drift_accuracy = running_accuracy
        
        # Track adaptation
        if adaptation_action:
            self.adaptation_history.append({
                'timestamp': timestamp,
                'action': adaptation_action,
                'cost': adaptation_cost
            })
    
    def compute_recovery_time(self, drift_point: int, target_fraction: float = 0.9) -> int:
        """Compute samples from drift to performance recovery."""
        if drift_point >= len(self.snapshots):
            return -1
        
        target_acc = self.pre_drift_accuracy * target_fraction
        
        for i in range(drift_point, len(self.snapshots)):
            if self.snapshots[i].accuracy >= target_acc:
                return i - drift_point
        
        return len(self.snapshots) - drift_point  # Didn't recover
    
    def compute_false_alarm_rate(self) -> float:
        """Compute drift detection false alarm rate."""
        if not self.drift_ground_truth:
            return 0.0
        
        detected = set(self.drift_detections)
        ground_truth = set(self.drift_ground_truth)
        
        false_alarms = detected - ground_truth
        
        if len(detected) == 0:
            return 0.0
        
        return len(false_alarms) / len(detected)
    
    def compute_detection_delay(self) -> float:
        """Average delay between actual and detected drift."""
        if not self.drift_ground_truth:
            return 0.0
        
        delays = []
        for true_point in self.drift_ground_truth:
            # Find nearest detection
            nearest = min(self.drift_detections, 
                         key=lambda x: abs(x - true_point),
                         default=None)
            
            if nearest and nearest >= true_point:
                delays.append(nearest - true_point)
        
        return np.mean(delays) if delays else float('inf')
    
    def get_summary(self) -> Dict:
        """Get summary statistics."""
        if not self.snapshots:
            return {}
        
        final_acc = self.snapshots[-1].accuracy
        total_adaptations = len(self.adaptation_history)
        total_cost = sum(a['cost'] for a in self.adaptation_history)
        
        return {
            'final_accuracy': final_acc,
            'avg_accuracy': np.mean([s.accuracy for s in self.snapshots]),
            'total_samples': len(self.snapshots),
            'drifts_detected': len(self.drift_detections),
            'false_alarm_rate': self.compute_false_alarm_rate(),
            'detection_delay': self.compute_detection_delay(),
            'total_adaptations': total_adaptations,
            'total_adaptation_cost': total_cost,
            'avg_adaptation_cost': total_cost / max(1, total_adaptations)
        }
    
    def export_to_dataframe(self) -> pd.DataFrame:
        """Export metrics to pandas DataFrame."""
        data = []
        for snapshot in self.snapshots:
            data.append({
                'timestamp': snapshot.timestamp,
                'y_true': snapshot.y_true,
                'y_pred': snapshot.y_pred,
                'accuracy': snapshot.accuracy,
                'drift_detected': snapshot.drift_detected,
                'drift_type': snapshot.drift_type,
                'adaptation_action': snapshot.adaptation_action,
                'adaptation_cost': snapshot.adaptation_cost
            })
        
        return pd.DataFrame(data)
    
    def save_results(self, filepath: str):
        """Save results to CSV."""
        df = self.export_to_dataframe()
        df.to_csv(filepath, index=False)
        logger.info(f"Results saved to {filepath}")


