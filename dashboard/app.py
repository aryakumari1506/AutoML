"""
Streamlit Dashboard for Drift-Aware AutoML
Real-time visualization of anomaly detection and drift adaptation.
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from core.stream_simulator import StreamSimulator
from detection.ensemble_manager import EnsembleManager
from drift.drift_detectors import CompositeDriftDetector
from drift.drift_characterizer import DriftCharacterizer
from adaptation.automl_controller import AutoMLController, SystemState
from adaptation.adaptation_strategies import AdaptationStrategies
from evaluation.drift_injector import DriftInjector
from evaluation.metrics_tracker import MetricsTracker


st.set_page_config(
    page_title="Drift-Aware AutoML",
    page_icon="🌊",
    layout="wide"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-box {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
    }
</style>
""", unsafe_allow_html=True)

# Title
st.markdown('<div class="main-header"> Drift-Aware AutoML for IoT Anomaly Detection</div>', 
            unsafe_allow_html=True)

# Initialize session state
if 'running' not in st.session_state:
    st.session_state.running = False
if 'metrics_tracker' not in st.session_state:
    st.session_state.metrics_tracker = None
if 'current_sample' not in st.session_state:
    st.session_state.current_sample = 0

# Sidebar Configuration
with st.sidebar:
    st.header("⚙️ Configuration")
    
    # Dataset selection
    st.subheader("Dataset")
    dataset_name = st.selectbox(
        "Select Dataset",
        ["synthetic", "NSL-KDD", "UNSW-NB15", "Upload Custom"]
    )
    
    if dataset_name == "Upload Custom":
        uploaded_file = st.file_uploader("Upload CSV", type=['csv'])
    
    # Drift injection settings
    st.subheader("Drift Simulation")
    inject_drift = st.checkbox("Enable Drift Injection", value=True)
    
    if inject_drift:
        drift_type = st.selectbox(
            "Drift Type",
            ["sudden", "gradual", "recurring", "noise"]
        )
        
        if drift_type == "sudden":
            drift_point = st.slider("Drift Point", 100, 3000, 1000)
            magnitude = st.slider("Magnitude", 0.1, 2.0, 0.5)
        elif drift_type == "gradual":
            drift_start = st.slider("Start Point", 100, 2000, 800)
            drift_end = st.slider("End Point", drift_start + 100, 3000, drift_start + 500)
            magnitude = st.slider("Magnitude", 0.1, 2.0, 0.5)
        elif drift_type == "recurring":
            period = st.slider("Period", 200, 1500, 500)
            n_cycles = st.slider("Cycles", 2, 5, 3)
            magnitude = st.slider("Magnitude", 0.1, 2.0, 0.6)
        else:  # noise
            n_noise_points = st.slider("Noise Points", 10, 200, 50)
            std_mult = st.slider("Std Multiplier", 1.5, 3.0, 2.0)
    
    # AutoML settings
    st.subheader("AutoML Controller")
    acc_weight = st.slider("Accuracy Weight", 0.0, 1.0, 0.5, 0.1)
    stab_weight = st.slider("Stability Weight", 0.0, 1.0, 0.3, 0.1)
    cost_weight = 1.0 - acc_weight - stab_weight
    
    st.metric("Cost Weight", f"{cost_weight:.1f}")
    
    # Control buttons
    st.markdown("---")
    col1, col2 = st.columns(2)
    with col1:
        start_button = st.button("▶️ Start", type="primary", use_container_width=True)
    with col2:
        stop_button = st.button("⏹️ Stop", use_container_width=True)
    
    reset_button = st.button("🔄 Reset", use_container_width=True)

# Main dashboard layout
col_main, col_status = st.columns([2.5, 1])

with col_main:
    st.subheader("Real-Time Anomaly Detection")
    chart_placeholder = st.empty()
    
    st.subheader("Drift Detection Timeline")
    drift_chart_placeholder = st.empty()

with col_status:
    st.subheader("System Status")
    
    acc_metric = st.empty()
    drift_metric = st.empty()
    adapt_metric = st.empty()
    
    st.subheader("Adaptation Log")
    log_placeholder = st.empty()
    
    st.subheader("Cost Summary")
    cost_placeholder = st.empty()

# Handle button clicks
if reset_button:
    st.session_state.running = False
    st.session_state.metrics_tracker = None
    st.session_state.current_sample = 0
    st.rerun()

if stop_button:
    st.session_state.running = False

if start_button:
    st.session_state.running = True
    
    # Initialize components
    simulator = StreamSimulator(dataset_name=dataset_name, shuffle=False)
    
    # Inject drift if enabled
    if inject_drift:
        if drift_type == "sudden":
            simulator.X, drift_points = DriftInjector.sudden_drift(
                simulator.X, drift_point, magnitude
            )
        elif drift_type == "gradual":
            simulator.X, drift_points = DriftInjector.gradual_drift(
                simulator.X, drift_start, drift_end, magnitude
            )
        elif drift_type == "recurring":
            simulator.X, drift_points = DriftInjector.recurring_drift(
                simulator.X, period, magnitude, n_cycles
            )
        else:
            noise_points = np.random.choice(len(simulator.X), n_noise_points, replace=False)
            simulator.X, drift_points = DriftInjector.noise_drift(
                simulator.X, list(noise_points), std_mult
            )
    else:
        drift_points = []
    
    # Initialize system
    ensemble = EnsembleManager(base_detectors=['hoeffding', 'arf', 'lr'])
    
    # Use more sensitive drift detectors for error-based drift detection
    from drift.drift_detectors import ADWINDetector, KSWINDetector, PageHinkleyDetector
    error_drift_detector = CompositeDriftDetector(
        detectors=[
            ADWINDetector(delta=0.01),  # More sensitive (higher delta)
            KSWINDetector(alpha=0.01, window_size=200),  # More sensitive alpha
            PageHinkleyDetector(delta=0.01, threshold=20)  # Lower threshold
        ],
        agreement_threshold=0.33  # Only need 1 of 3 detectors to agree
    )
    
    # Also use feature-level drift detection
    from drift.feature_drift_detector import FeatureDriftDetector
    feature_drift_detector = FeatureDriftDetector(window_size=100, threshold=0.3)
    
    characterizer = DriftCharacterizer()
    controller = AutoMLController(acc_weight, stab_weight, cost_weight)
    strategies = AdaptationStrategies()
    
    # Metrics tracking
    tracker = MetricsTracker()
    tracker.drift_ground_truth = drift_points
    st.session_state.metrics_tracker = tracker
    
    # Data for visualization
    timestamps = []
    accuracies = []
    predictions = []
    drift_detections = []
    adaptation_log = []
    
    # Warm-up phase (skip first N samples to build statistics)
    warmup_samples = 50
    skip_initial = 0
    
    # Progress tracking
    progress_bar = st.progress(0)
    status_text = st.empty()
    
    # Stream processing
    for i, (x, y_true) in enumerate(simulator.stream()):
        if not st.session_state.running:
            break
        
        # Predict
        y_pred = ensemble.predict(x)
        predictions.append(y_pred)
        
        # Detect drift (error-based and feature-based)
        error = float(y_pred != y_true)
        error_drift = error_drift_detector.update(error)
        feature_drift_signal = feature_drift_detector.update(x)
        feature_drift = feature_drift_detector.detect_drift()
        
        # Combine both signals
        drift_detected = error_drift or feature_drift
        
        # Characterize drift (skip first warmup samples)
        drift_sig = None
        if i >= warmup_samples and drift_detected:
            drift_sig = characterizer.characterize(True, error if error_drift else feature_drift_signal, x)
        elif i >= warmup_samples:
            characterizer.update(error if error_drift else feature_drift_signal, x)
        else:
            characterizer.update(error, x)  # Still update characterizer during warmup
        
        # Adapt if needed
        adaptation_action = None
        if drift_sig:  # Only adapt if we have a valid drift signature
            system_state = SystemState(
                current_accuracy=tracker.snapshots[-1].accuracy if tracker.snapshots else 0.5,
                recent_adaptation_count=len(adaptation_log),
                ensemble_size=len(ensemble.detectors),
                window_size=100,
                computational_budget=0.8,
                memory_usage=50.0,
                samples_since_last_drift=i - characterizer.last_drift_timestamp
            )
            
            action = controller.select_adaptation(drift_sig, system_state)
            strategies.execute_adaptation(action, ensemble, drift_sig)
            
            adaptation_action = action.name
            adaptation_log.append({
                'timestamp': i,
                'drift_type': drift_sig.drift_type,
                'action': action.name,
                'magnitude': drift_sig.magnitude,
                'cost': 0.1  # Default cost
            })
        
        # Learn
        ensemble.learn(x, y_true)
        
        # Track metrics
        tracker.update(i, y_true, y_pred, drift_detected, 
                      drift_sig.drift_type if drift_sig else None,
                      adaptation_action,
                      adaptation_cost=0.1 if drift_sig else 0.0)
        
        # Update visualization every 10 samples
        if i % 10 == 0:
            timestamps.append(i)
            accuracies.append(tracker.snapshots[-1].accuracy if tracker.snapshots else 0.0)
            drift_detections.append(1 if drift_detected else 0)
            
            # Update charts
            fig = make_subplots(
                rows=2, cols=1,
                subplot_titles=('Prediction Accuracy', 'Predictions vs Ground Truth'),
                vertical_spacing=0.15
            )
            
            # Accuracy plot
            fig.add_trace(
                go.Scatter(x=timestamps, y=accuracies, mode='lines', 
                          name='Accuracy', line=dict(color='blue', width=2)),
                row=1, col=1
            )
            
            # Mark drift points
            for dp in drift_points:
                if dp <= i:
                    fig.add_vline(x=dp, line_dash="dash", line_color="red", 
                                 annotation_text="True Drift", row=1, col=1)
            
            # Predictions scatter
            recent_idx = max(0, len(predictions) - 200)
            fig.add_trace(
                go.Scatter(x=list(range(recent_idx, len(predictions))),
                          y=simulator.y[recent_idx:len(predictions)],
                          mode='markers', name='True Label',
                          marker=dict(color='green', size=4)),
                row=2, col=1
            )
            fig.add_trace(
                go.Scatter(x=list(range(recent_idx, len(predictions))),
                          y=predictions[recent_idx:],
                          mode='markers', name='Predicted',
                          marker=dict(color='red', size=4, symbol='x')),
                row=2, col=1
            )
            
            fig.update_layout(height=600, showlegend=True)
            chart_placeholder.plotly_chart(fig, use_container_width=True)
            
            # Drift timeline
            drift_fig = go.Figure()
            drift_fig.add_trace(
                go.Scatter(x=timestamps, y=drift_detections, 
                          mode='lines', fill='tozeroy',
                          name='Drift Detected')
            )
            drift_fig.update_layout(height=200, yaxis_title="Drift Signal")
            drift_chart_placeholder.plotly_chart(drift_fig, use_container_width=True)
            
            # Update metrics
            current_acc = tracker.snapshots[-1].accuracy if tracker.snapshots else 0.0
            acc_delta = current_acc - (accuracies[-2] if len(accuracies) > 1 else current_acc)
            acc_metric.metric("Accuracy", f"{current_acc:.1%}", f"{acc_delta:+.2%}")
            
            # Count actual drift detections from snapshots
            drift_count = sum(1 for s in tracker.snapshots if s.drift_detected)
            drift_metric.metric("Drifts Detected", drift_count)
            adapt_metric.metric("Adaptations", len(adaptation_log))
            
            # Update log
            if adaptation_log:
                log_text = "\n".join([
                    f"[{a['timestamp']}] {a['drift_type']} → {a['action']}"
                    for a in adaptation_log[-10:]
                ])
                log_placeholder.text_area("Recent Actions", log_text, height=200, key=f"log_{i}")
            
            # Update cost summary
            false_alarm = tracker.compute_false_alarm_rate()
            total_cost = sum(a.get('cost', 0) for a in tracker.adaptation_history)
            avg_cost = total_cost / max(1, len(tracker.adaptation_history)) if tracker.adaptation_history else 0
            
            cost_text = f"""Adaptations: {len(tracker.adaptation_history)}
Total Cost: {total_cost:.3f}
Avg Cost/Adapt: {avg_cost:.4f}
False Alarm: {false_alarm:.1%}
Detection Delay: {tracker.compute_detection_delay():.0f}s"""
            cost_placeholder.text(cost_text)
            
            # Progress
            progress_bar.progress(min(i / simulator.total_samples, 1.0))
            status_text.text(f"Sample {i} / {simulator.total_samples}")
        
        st.session_state.current_sample = i
    
    # Final results
    st.success("✅ Stream processing completed!")
    
    final_summary = tracker.get_summary()
    st.subheader("📊 Final Results")
    
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Final Accuracy", f"{final_summary.get('final_accuracy', 0):.1%}")
    with col2:
        st.metric("Drifts Detected", final_summary.get('drifts_detected', 0))
    with col3:
        st.metric("Total Adaptations", final_summary.get('total_adaptations', 0))
    with col4:
        st.metric("False Alarm Rate", f"{final_summary.get('false_alarm_rate', 0):.1%}")
    
    # Export results
    if st.button("💾 Export Results"):
        df = tracker.export_to_dataframe()
        csv = df.to_csv(index=False)
        st.download_button(
            label="Download CSV",
            data=csv,
            file_name="drift_aware_results.csv",
            mime="text/csv"
        )

# Footer
st.markdown("---")
st.markdown("**Drift-Aware AutoML** | Research-Grade Streaming Anomaly Detection System")