"""
Quick test script to verify the system components are working.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import numpy as np
from core.stream_simulator import StreamSimulator
from detection.ensemble_manager import EnsembleManager
from drift.drift_detectors import CompositeDriftDetector
from drift.drift_characterizer import DriftCharacterizer
from evaluation.drift_injector import DriftInjector
from evaluation.metrics_tracker import MetricsTracker

# Initialize
print("Initializing components...")
simulator = StreamSimulator(dataset_name='synthetic', shuffle=False)
ensemble = EnsembleManager(base_detectors=['hoeffding', 'arf', 'lr'])

# Use more sensitive drift detectors
from drift.drift_detectors import ADWINDetector, KSWINDetector, PageHinkleyDetector
error_drift_detector = CompositeDriftDetector(
    detectors=[
        ADWINDetector(delta=0.01),
        KSWINDetector(alpha=0.01, window_size=200),
        PageHinkleyDetector(delta=0.01, threshold=20)
    ],
    agreement_threshold=0.33
)

# Feature-level drift detection
from drift.feature_drift_detector import FeatureDriftDetector
feature_drift_detector = FeatureDriftDetector(window_size=100, threshold=0.3)

characterizer = DriftCharacterizer()
tracker = MetricsTracker()

print(f"Simulator: {simulator.total_samples} samples, {simulator.X.shape[1]} features")
print(f"Ensemble: {len(ensemble.detectors)} detectors")

# INJECT SUDDEN DRIFT
print("\nInjecting sudden drift...")
simulator.X, drift_points = DriftInjector.sudden_drift(simulator.X, 300, 1.5)
tracker.drift_ground_truth = drift_points
print(f"Drift injected at sample(s): {drift_points}")

# Run 500 samples
print("\nProcessing 500 samples...")
drift_count = 0
adaptation_count = 0
warmup = 50

for i, (x, y_true) in enumerate(simulator.stream()):
    if i >= 500:
        break
    
    # Predict
    y_pred = ensemble.predict(x)
    
    # Detect drift (error-based and feature-based)
    error = float(y_pred != y_true)
    error_drift = error_drift_detector.update(error)
    feature_drift_signal = feature_drift_detector.update(x)
    feature_drift = feature_drift_detector.detect_drift()
    
    # Combine both signals
    drift_detected = error_drift or feature_drift
    
    # Characterize
    drift_sig = None
    if i >= warmup:
        drift_sig = characterizer.characterize(drift_detected, error if error_drift else feature_drift_signal, x)
    else:
        characterizer.update(error, x)
    
    if drift_sig:
        adaptation_count += 1
        print(f"  [{i}] Drift detected: {drift_sig.drift_type} (magnitude={drift_sig.magnitude:.3f}, conf={drift_sig.confidence:.2f})")
        # Note: Adaptations would be executed here in real scenario
        # adaptation_log.append(...)
    
    # Learn
    ensemble.learn(x, y_true)
    
    # Track
    tracker.update(i, y_true, y_pred, drift_detected, 
                  drift_sig.drift_type if drift_sig else None)
    
    if i % 100 == 0 and i > 0:
        print(f"Sample {i}: accuracy={tracker.snapshots[-1].accuracy:.3f}, drifts_detected={sum(1 for s in tracker.snapshots[:i] if s.drift_detected)}")

print(f"\nResults after 500 samples:")
print(f"  Final Accuracy: {tracker.snapshots[-1].accuracy:.3f}")
print(f"  Drifts Detected: {sum(1 for s in tracker.snapshots if s.drift_detected)}")
print(f"  Drift Signals Triggered: {len([s for s in tracker.snapshots if s.drift_type])}")
print(f"  Adaptations: {len(tracker.adaptation_history)}")
print(f"  False Alarms: {tracker.compute_false_alarm_rate():.3f}")

summary = tracker.get_summary()
print(f"\nSummary:")
for k, v in summary.items():
    print(f"  {k}: {v}")
