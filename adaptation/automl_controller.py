"""
AutoML Controller
Meta-learning controller that selects adaptation strategies based on drift type and system state.
"""

import numpy as np
from enum import Enum
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
from collections import defaultdict, deque
import logging

logger = logging.getLogger(__name__)


class AdaptationAction(Enum):
    """Available adaptation actions."""
    NO_ACTION = 0
    RESET_MODEL = 1
    PARTIAL_RETRAIN = 2
    RESIZE_WINDOW = 3
    EXPAND_ENSEMBLE = 4
    REUSE_HISTORICAL = 5
    PRUNE_ENSEMBLE = 6


@dataclass
class SystemState:
    """Current system operational state."""
    current_accuracy: float
    recent_adaptation_count: int
    ensemble_size: int
    window_size: int
    computational_budget: float  # Remaining compute capacity (0-1)
    memory_usage: float  # Memory usage in MB
    samples_since_last_drift: int
    
    def to_dict(self) -> dict:
        """Convert to dictionary."""
        return {
            'accuracy': self.current_accuracy,
            'recent_adaptations': self.recent_adaptation_count,
            'ensemble_size': self.ensemble_size,
            'window_size': self.window_size,
            'compute_budget': self.computational_budget,
            'memory_mb': self.memory_usage,
            'samples_since_drift': self.samples_since_last_drift
        }


class AutoMLController:
    """
    Meta-learning controller that maps (drift_signature, system_state) to adaptation strategies.
    
    Optimizes for:
    - Accuracy: Maximize anomaly detection performance
    - Stability: Minimize disruption from adaptations
    - Cost: Minimize computational overhead
    """
    
    def __init__(self,
                 accuracy_weight: float = 0.5,
                 stability_weight: float = 0.3,
                 cost_weight: float = 0.2,
                 learning_mode: str = 'rule'):
        """
        Initialize AutoML controller.
        
        Args:
            accuracy_weight: Weight for accuracy objective
            stability_weight: Weight for stability objective
            cost_weight: Weight for cost objective
            learning_mode: 'rule' (rule-based), 'learned' (adaptive)
        """
        assert abs(accuracy_weight + stability_weight + cost_weight - 1.0) < 0.01, \
            "Weights must sum to 1.0"
        
        self.accuracy_weight = accuracy_weight
        self.stability_weight = stability_weight
        self.cost_weight = cost_weight
        self.learning_mode = learning_mode
        
        # Strategy performance tracking
        self.strategy_performance: Dict[AdaptationAction, Dict] = {
            action: {'attempts': 0, 'successes': 0, 'failures': 0, 'avg_value': 0.0}
            for action in AdaptationAction
        }
        
        # Action history for learning
        self.action_history: deque = deque(maxlen=1000)
        
        # Decision thresholds (learned over time)
        self.thresholds = {
            'high_magnitude': 0.5,
            'low_magnitude': 0.15,
            'min_ensemble_size': 2,
            'max_ensemble_size': 10,
            'min_window_size': 200,
            'max_window_size': 2000
        }
        
        logger.info(f"Initialized AutoMLController: weights=({accuracy_weight:.2f}, "
                   f"{stability_weight:.2f}, {cost_weight:.2f})")
    
    def select_adaptation(self,
                          drift_sig,  # DriftSignature
                          system_state: SystemState) -> AdaptationAction:
        """
        Select optimal adaptation action based on drift and system state.
        
        Args:
            drift_sig: Detected drift signature
            system_state: Current system state
            
        Returns:
            Selected adaptation action
        """
        if drift_sig is None or drift_sig.drift_type == 'noise':
            return AdaptationAction.NO_ACTION
        
        # Compute expected value for each action
        action_values = {}
        for action in AdaptationAction:
            if self._is_action_feasible(action, system_state):
                value = self._compute_action_value(action, drift_sig, system_state)
                action_values[action] = value
        
        if not action_values:
            return AdaptationAction.NO_ACTION
        
        # Select action with highest value
        selected_action = max(action_values.items(), key=lambda x: x[1])[0]
        
        # Log decision
        logger.info(f"Selected {selected_action.name} for {drift_sig.drift_type} drift "
                   f"(magnitude={drift_sig.magnitude:.3f}, value={action_values[selected_action]:.3f})")
        
        # Record for learning
        self.action_history.append({
            'action': selected_action,
            'drift_type': drift_sig.drift_type,
            'magnitude': drift_sig.magnitude,
            'system_state': system_state.to_dict(),
            'timestamp': len(self.action_history)
        })
        
        return selected_action
    
    def _is_action_feasible(self,
                            action: AdaptationAction,
                            system_state: SystemState) -> bool:
        """
        Check if action is feasible given current system constraints.
        
        Args:
            action: Proposed action
            system_state: Current state
            
        Returns:
            True if action can be executed
        """
        if action == AdaptationAction.NO_ACTION:
            return True
        
        elif action == AdaptationAction.EXPAND_ENSEMBLE:
            return (system_state.ensemble_size < self.thresholds['max_ensemble_size'] and
                    system_state.computational_budget > 0.3)
        
        elif action == AdaptationAction.PRUNE_ENSEMBLE:
            return system_state.ensemble_size > self.thresholds['min_ensemble_size']
        
        elif action == AdaptationAction.RESIZE_WINDOW:
            # Can always resize within bounds
            return True
        
        elif action == AdaptationAction.RESET_MODEL:
            # Expensive, need sufficient budget
            return system_state.computational_budget > 0.2
        
        elif action == AdaptationAction.PARTIAL_RETRAIN:
            return system_state.computational_budget > 0.1
        
        elif action == AdaptationAction.REUSE_HISTORICAL:
            # Always feasible (cheap)
            return True
        
        return True
    
    def _compute_action_value(self,
                              action: AdaptationAction,
                              drift_sig,
                              system_state: SystemState) -> float:
        """
        Compute expected value of taking action.
        
        V(a) = w_acc * E[Δaccuracy] - w_stab * disruption - w_cost * cost
        
        Args:
            action: Adaptation action
            drift_sig: Drift signature
            system_state: System state
            
        Returns:
            Expected value
        """
        # Expected accuracy improvement
        acc_gain = self._estimate_accuracy_gain(action, drift_sig, system_state)
        
        # Disruption cost (temporary performance degradation)
        disruption = self._estimate_disruption(action, drift_sig)
        
        # Computational cost
        comp_cost = self._estimate_computational_cost(action, system_state)
        
        # Combined value
        value = (self.accuracy_weight * acc_gain -
                 self.stability_weight * disruption -
                 self.cost_weight * comp_cost)
        
        # Adjust based on historical performance
        if self.learning_mode == 'learned':
            success_rate = self._get_success_rate(action)
            value *= (0.5 + 0.5 * success_rate)  # Dampen value if low success
        
        return value
    
    def _estimate_accuracy_gain(self,
                                 action: AdaptationAction,
                                 drift_sig,
                                 system_state: SystemState) -> float:
        """Estimate expected accuracy improvement."""
        # Base gains (empirical estimates)
        base_gains = {
            AdaptationAction.NO_ACTION: 0.0,
            AdaptationAction.RESET_MODEL: 0.4,
            AdaptationAction.PARTIAL_RETRAIN: 0.2,
            AdaptationAction.RESIZE_WINDOW: 0.1,
            AdaptationAction.EXPAND_ENSEMBLE: 0.25,
            AdaptationAction.REUSE_HISTORICAL: 0.35,
            AdaptationAction.PRUNE_ENSEMBLE: 0.05
        }
        
        gain = base_gains[action]
        
        # Scale by drift magnitude
        gain *= drift_sig.magnitude
        
        # Scale by current performance (more room for improvement if low)
        performance_factor = 1.0 + (1.0 - system_state.current_accuracy)
        gain *= performance_factor
        
        # Drift-specific adjustments
        if drift_sig.drift_type == 'sudden' and action == AdaptationAction.RESET_MODEL:
            gain *= 1.5  # Reset very effective for sudden drift
        elif drift_sig.drift_type == 'gradual' and action == AdaptationAction.PARTIAL_RETRAIN:
            gain *= 1.3  # Incremental update good for gradual
        elif drift_sig.drift_type == 'recurring' and action == AdaptationAction.REUSE_HISTORICAL:
            gain *= 2.0  # Reuse ideal for recurring
        
        return min(1.0, gain)  # Cap at 1.0
    
    def _estimate_disruption(self,
                             action: AdaptationAction,
                             drift_sig) -> float:
        """Estimate temporary disruption from adaptation."""
        disruption_costs = {
            AdaptationAction.NO_ACTION: 0.0,
            AdaptationAction.RESET_MODEL: 1.0,
            AdaptationAction.PARTIAL_RETRAIN: 0.3,
            AdaptationAction.RESIZE_WINDOW: 0.1,
            AdaptationAction.EXPAND_ENSEMBLE: 0.2,
            AdaptationAction.REUSE_HISTORICAL: 0.05,
            AdaptationAction.PRUNE_ENSEMBLE: 0.15
        }
        
        disruption = disruption_costs[action]
        
        # Adjust by drift severity (larger drift = more disruption acceptable)
        severity_factor = drift_sig.magnitude
        disruption *= (1.0 - 0.3 * severity_factor)
        
        return max(0.0, disruption)
    
    def _estimate_computational_cost(self,
                                      action: AdaptationAction,
                                      system_state: SystemState) -> float:
        """Estimate computational cost."""
        computational_costs = {
            AdaptationAction.NO_ACTION: 0.0,
            AdaptationAction.RESET_MODEL: 0.9,
            AdaptationAction.PARTIAL_RETRAIN: 0.4,
            AdaptationAction.RESIZE_WINDOW: 0.05,
            AdaptationAction.EXPAND_ENSEMBLE: 0.7,
            AdaptationAction.REUSE_HISTORICAL: 0.1,
            AdaptationAction.PRUNE_ENSEMBLE: 0.1
        }
        
        cost = computational_costs[action]
        
        # Scale by available budget (cost higher if budget low)
        if system_state.computational_budget < 0.5:
            cost *= 1.5
        
        # Ensemble operations scale with ensemble size
        if action in [AdaptationAction.EXPAND_ENSEMBLE, AdaptationAction.PRUNE_ENSEMBLE]:
            cost *= (1.0 + 0.1 * system_state.ensemble_size)
        
        return cost
    
    def _get_success_rate(self, action: AdaptationAction) -> float:
        """Get historical success rate for action."""
        perf = self.strategy_performance[action]
        total = perf['attempts']
        
        if total == 0:
            return 0.5  # Neutral prior
        
        return perf['successes'] / total
    
    def update_strategy_performance(self,
                                     action: AdaptationAction,
                                     pre_accuracy: float,
                                     post_accuracy: float,
                                     recovery_time: int):
        """
        Update strategy performance based on outcome.
        
        Args:
            action: Action that was taken
            pre_accuracy: Accuracy before adaptation
            post_accuracy: Accuracy after adaptation
            recovery_time: Samples to recover performance
        """
        self.strategy_performance[action]['attempts'] += 1
        
        # Define success criteria
        accuracy_improved = post_accuracy > pre_accuracy + 0.05
        quick_recovery = recovery_time < 200
        
        if accuracy_improved and quick_recovery:
            self.strategy_performance[action]['successes'] += 1
        else:
            self.strategy_performance[action]['failures'] += 1
        
        # Update average value
        value = (post_accuracy - pre_accuracy) - (recovery_time / 1000.0)
        current_avg = self.strategy_performance[action]['avg_value']
        n = self.strategy_performance[action]['attempts']
        self.strategy_performance[action]['avg_value'] = (
            (current_avg * (n - 1) + value) / n
        )
        
        logger.debug(f"Updated {action.name}: success_rate="
                    f"{self._get_success_rate(action):.3f}")
    
    def get_performance_report(self) -> Dict:
        """Get strategy performance report."""
        report = {}
        
        for action, perf in self.strategy_performance.items():
            if perf['attempts'] > 0:
                report[action.name] = {
                    'attempts': perf['attempts'],
                    'success_rate': perf['successes'] / perf['attempts'],
                    'avg_value': perf['avg_value']
                }
        
        return report
    
    def adapt_thresholds(self):
        """Adapt decision thresholds based on historical performance."""
        if self.learning_mode != 'learned':
            return
        
        # Placeholder for threshold adaptation logic
        # Could use reinforcement learning or Bayesian optimization
        
        # Example: Adjust magnitude thresholds based on outcomes
        sudden_successes = []
        for record in list(self.action_history)[-100:]:
            if record['drift_type'] == 'sudden':
                action = record['action']
                success_rate = self._get_success_rate(action)
                sudden_successes.append((record['magnitude'], success_rate))
        
        if len(sudden_successes) > 10:
            # Could adjust thresholds here based on patterns
            pass
        
        logger.debug("Threshold adaptation completed")