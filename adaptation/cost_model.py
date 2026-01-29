"""
Cost Model
Tracks computational and memory costs of adaptations.
"""

import time
from dataclasses import dataclass
from typing import Dict
from collections import deque
import psutil
import logging

from .automl_controller import AdaptationAction

logger = logging.getLogger(__name__)


@dataclass
class AdaptationCost:
    """Cost metrics for an adaptation."""
    action: AdaptationAction
    time_ms: float
    memory_mb: float
    cpu_percent: float
    timestamp: float


class CostModel:
    """
    Tracks and models computational costs of adaptation strategies.
    """
    
    def __init__(self, history_size: int = 1000):
        """
        Initialize cost model.
        
        Args:
            history_size: Number of cost records to keep
        """
        self.history_size = history_size
        self.cost_history: deque = deque(maxlen=history_size)
        
        # Aggregate statistics
        self.total_adaptation_time = 0.0
        self.total_adaptations = 0
        
        # Per-action statistics
        self.action_costs: Dict[AdaptationAction, list] = {
            action: [] for action in AdaptationAction
        }
    
    def start_tracking(self) -> Dict:
        """
        Start tracking resources for an adaptation.
        
        Returns:
            Initial resource snapshot
        """
        return {
            'start_time': time.time(),
            'start_memory': psutil.Process().memory_info().rss / 1024 / 1024,  # MB
            'start_cpu': psutil.cpu_percent(interval=0.1)
        }
    
    def end_tracking(self,
                     start_snapshot: Dict,
                     action: AdaptationAction) -> AdaptationCost:
        """
        End tracking and compute costs.
        
        Args:
            start_snapshot: Initial resource snapshot
            action: Action that was executed
            
        Returns:
            Computed adaptation cost
        """
        end_time = time.time()
        end_memory = psutil.Process().memory_info().rss / 1024 / 1024
        end_cpu = psutil.cpu_percent(interval=0.1)
        
        # Compute deltas
        time_ms = (end_time - start_snapshot['start_time']) * 1000
        memory_mb = end_memory - start_snapshot['start_memory']
        cpu_percent = (start_snapshot['start_cpu'] + end_cpu) / 2
        
        cost = AdaptationCost(
            action=action,
            time_ms=time_ms,
            memory_mb=max(0, memory_mb),
            cpu_percent=cpu_percent,
            timestamp=end_time
        )
        
        # Record
        self.cost_history.append(cost)
        self.action_costs[action].append(cost)
        self.total_adaptation_time += time_ms
        self.total_adaptations += 1
        
        logger.debug(f"Cost recorded for {action.name}: {time_ms:.2f}ms, "
                    f"{memory_mb:.2f}MB, {cpu_percent:.1f}% CPU")
        
        return cost
    
    def get_average_cost(self, action: AdaptationAction) -> Dict[str, float]:
        """
        Get average cost for specific action.
        
        Args:
            action: Adaptation action
            
        Returns:
            Dictionary of average costs
        """
        costs = self.action_costs[action]
        
        if not costs:
            return {'time_ms': 0.0, 'memory_mb': 0.0, 'cpu_percent': 0.0}
        
        import numpy as np
        
        return {
            'time_ms': np.mean([c.time_ms for c in costs]),
            'memory_mb': np.mean([c.memory_mb for c in costs]),
            'cpu_percent': np.mean([c.cpu_percent for c in costs]),
            'count': len(costs)
        }
    
    def get_total_cost(self) -> Dict[str, float]:
        """Get total accumulated costs."""
        import numpy as np
        
        if not self.cost_history:
            return {}
        
        return {
            'total_time_ms': sum(c.time_ms for c in self.cost_history),
            'total_memory_mb': sum(c.memory_mb for c in self.cost_history),
            'avg_time_ms': np.mean([c.time_ms for c in self.cost_history]),
            'avg_memory_mb': np.mean([c.memory_mb for c in self.cost_history]),
            'total_adaptations': self.total_adaptations
        }
    
    def get_cost_report(self) -> Dict:
        """Generate comprehensive cost report."""
        report = {
            'total': self.get_total_cost(),
            'by_action': {}
        }
        
        for action in AdaptationAction:
            if self.action_costs[action]:
                report['by_action'][action.name] = self.get_average_cost(action)
        
        return report
    
    def estimate_computational_budget(self,
                                       max_ops_per_sec: float = 1000.0) -> float:
        """
        Estimate remaining computational budget.
        
        Args:
            max_ops_per_sec: Maximum operations per second
            
        Returns:
            Remaining budget (0-1)
        """
        if not self.cost_history:
            return 1.0
        
        # Compute recent throughput
        recent_costs = list(self.cost_history)[-100:]
        recent_time = sum(c.time_ms for c in recent_costs) / 1000.0  # seconds
        
        if recent_time == 0:
            return 1.0
        
        current_ops_per_sec = len(recent_costs) / recent_time
        budget = 1.0 - (current_ops_per_sec / max_ops_per_sec)
        
        return max(0.0, min(1.0, budget))