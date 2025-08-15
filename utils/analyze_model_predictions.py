#!/usr/bin/env python3
"""
Script to analyze the model's raw predictions before conversion to Clone Hero notes.
"""

import pickle
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import argparse
import torch
import sys

# Add project root to path
sys.path.append(str(Path(__file__).parent.parent))

from src.inference.chart_generator import ChartGenerator


def analyze_raw_predictions(audio_path, model_path, save_predictions=True):
    """
    Generate chart and analyze raw model predictions.
    
    Args:
        audio_path: Path to audio file
        model_path: Path to trained model
        save_predictions: Whether to save raw predictions to file
    """
    print(f"🎸 Analyzing Model Predictions for: {Path(audio_path).name}")
    print("=" * 70)
    
    # Initialize generator
    generator = ChartGenerator(model_path=model_path, use_demucs=True)
    
    # Get audio features
    print("📊 Extracting audio features...")
    if generator.use_demucs:
        import tempfile
        with tempfile.TemporaryDirectory() as temp_dir:
            guitar_stem_path = generator.separator.separate_audio(audio_path, temp_dir)
            audio_features = generator.feature_extractor.extract_all_features(guitar_stem_path)
    else:
        audio_features = generator.feature_extractor.extract_all_features(audio_path)
    
    # Prepare model input
    print("🧠 Preparing model input...")
    model_input = generator._prepare_model_input(audio_features)
    
    # Get raw model predictions
    print("🔮 Getting raw model predictions...")
    with torch.no_grad():
        generator.model.eval()
        raw_predictions = generator.model(model_input.unsqueeze(0), None)  # No target for inference
    
    # Convert to numpy for analysis
    predictions_np = raw_predictions.squeeze(0).cpu().numpy()
    
    print(f"📈 Raw Predictions Shape: {predictions_np.shape}")
    print(f"   Time steps: {predictions_np.shape[0]}")
    print(f"   Features: {predictions_np.shape[1]}")
    print()
    
    # Analyze prediction components
    analyze_prediction_components(predictions_np, audio_features)
    
    # Save predictions if requested
    if save_predictions:
        audio_path_obj = Path(audio_path)
        pred_file = audio_path_obj.parent / f"{audio_path_obj.stem}_raw_predictions.pkl"
        
        prediction_data = {
            'raw_predictions': predictions_np,
            'audio_features': audio_features,
            'model_input': model_input.numpy(),
            'time_steps': np.linspace(0, audio_features['duration'], predictions_np.shape[0])
        }
        
        with open(pred_file, 'wb') as f:
            pickle.dump(prediction_data, f)
        
        print(f"💾 Raw predictions saved to: {pred_file}")
    
    return predictions_np, audio_features


def analyze_prediction_components(predictions, audio_features):
    """Analyze the different components of model predictions."""
    
    # Assuming prediction format: [note_density, fret_dist(6), velocity, complexity, sustained, transitions]
    # Total: 1 + 6 + 1 + 1 + 1 + 1 = 11 features (but we use 12, so there might be padding)
    
    print("🔍 Prediction Component Analysis:")
    print("-" * 50)
    
    # Note density (feature 0)
    note_density = predictions[:, 0]
    print(f"📊 Note Density:")
    print(f"   Range: [{note_density.min():.3f}, {note_density.max():.3f}]")
    print(f"   Mean: {note_density.mean():.3f}")
    print(f"   Std: {note_density.std():.3f}")
    print(f"   Above 0.5: {(note_density > 0.5).sum()}/{len(note_density)} time steps")
    print()
    
    # Fret distribution (features 1-6)
    fret_dist = predictions[:, 1:7]
    print(f"🎸 Fret Distribution (6 frets):")
    for i in range(6):
        fret_vals = fret_dist[:, i]
        fret_name = f"Fret {i}" if i < 5 else "Open (7)"
        print(f"   {fret_name:10s}: mean={fret_vals.mean():.3f}, max={fret_vals.max():.3f}")
    print()
    
    # Other features
    if predictions.shape[1] > 7:
        velocity = predictions[:, 7]
        print(f"🎵 Velocity:")
        print(f"   Range: [{velocity.min():.3f}, {velocity.max():.3f}]")
        print(f"   Mean: {velocity.mean():.3f}")
        print()
    
    if predictions.shape[1] > 8:
        complexity = predictions[:, 8]
        print(f"🎼 Chord Complexity:")
        print(f"   Range: [{complexity.min():.3f}, {complexity.max():.3f}]")
        print(f"   Mean: {complexity.mean():.3f}")
        print(f"   Above 0.5: {(complexity > 0.5).sum()}/{len(complexity)} time steps")
        print()
    
    # Compare with detected onsets
    if 'onsets' in audio_features:
        n_onsets = len(audio_features['onsets'])
        duration = audio_features['duration']
        onset_rate = n_onsets / duration
        
        print(f"🎯 Comparison with Audio Analysis:")
        print(f"   Detected onsets: {n_onsets}")
        print(f"   Onset rate: {onset_rate:.1f}/second")
        print(f"   Predicted active time steps: {(note_density > 0.5).sum()}")
        print(f"   Prediction rate: {(note_density > 0.5).sum() / (predictions.shape[0] / duration):.1f}/second")


def plot_prediction_analysis(predictions, audio_features, output_path=None):
    """Plot detailed analysis of model predictions."""
    
    duration = audio_features['duration']
    time_axis = np.linspace(0, duration, predictions.shape[0])
    
    fig, axes = plt.subplots(3, 2, figsize=(15, 12))
    fig.suptitle('🎸 Model Prediction Analysis', fontsize=16)
    
    # Plot 1: Note Density
    note_density = predictions[:, 0]
    axes[0,0].plot(time_axis, note_density, 'b-', linewidth=1)
    axes[0,0].axhline(y=0.5, color='red', linestyle='--', alpha=0.7, label='Threshold')
    axes[0,0].set_title('Note Density Prediction')
    axes[0,0].set_ylabel('Probability')
    axes[0,0].legend()
    axes[0,0].grid(True, alpha=0.3)
    
    # Plot 2: Fret Distribution
    fret_dist = predictions[:, 1:7]
    colors = ['green', 'red', 'yellow', 'blue', 'orange', 'purple']
    fret_names = ['Green (0)', 'Red (1)', 'Yellow (2)', 'Blue (3)', 'Orange (4)', 'Open (7)']
    
    for i in range(6):
        axes[0,1].plot(time_axis, fret_dist[:, i], color=colors[i], 
                      label=fret_names[i], alpha=0.8, linewidth=1)
    axes[0,1].set_title('Fret Distribution Predictions')
    axes[0,1].set_ylabel('Probability')
    axes[0,1].legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    axes[0,1].grid(True, alpha=0.3)
    
    # Plot 3: Velocity (if available)
    if predictions.shape[1] > 7:
        velocity = predictions[:, 7]
        axes[1,0].plot(time_axis, velocity, 'purple', linewidth=1)
        axes[1,0].set_title('Velocity Prediction')
        axes[1,0].set_ylabel('Velocity')
        axes[1,0].grid(True, alpha=0.3)
    
    # Plot 4: Chord Complexity (if available)
    if predictions.shape[1] > 8:
        complexity = predictions[:, 8]
        axes[1,1].plot(time_axis, complexity, 'orange', linewidth=1)
        axes[1,1].axhline(y=0.5, color='red', linestyle='--', alpha=0.7)
        axes[1,1].set_title('Chord Complexity Prediction')
        axes[1,1].set_ylabel('Complexity')
        axes[1,1].grid(True, alpha=0.3)
    
    # Plot 5: Onset Strength (from audio features)
    if 'onset_strength' in audio_features:
        onset_strength = audio_features['onset_strength']
        onset_time_axis = np.linspace(0, duration, len(onset_strength))
        axes[2,0].plot(onset_time_axis, onset_strength, 'gray', alpha=0.7, label='Onset Strength')
        
        # Overlay note density prediction
        axes[2,0].plot(time_axis, note_density * onset_strength.max(), 'blue', 
                      alpha=0.8, label='Note Density (scaled)')
        
        axes[2,0].set_title('Prediction vs Audio Onsets')
        axes[2,0].set_xlabel('Time (s)')
        axes[2,0].set_ylabel('Strength')
        axes[2,0].legend()
        axes[2,0].grid(True, alpha=0.3)
    
    # Plot 6: Prediction Summary
    # Show where notes would be generated
    note_threshold = 0.5
    predicted_notes = note_density > note_threshold
    
    axes[2,1].fill_between(time_axis, 0, 1, where=predicted_notes, 
                          alpha=0.3, color='green', label='Predicted Notes')
    
    # Mark actual onsets
    if 'onsets' in audio_features:
        onset_times = audio_features['onsets'] / audio_features.get('sample_rate', 22050)
        for onset_time in onset_times:
            if onset_time <= duration:
                axes[2,1].axvline(x=onset_time, color='red', alpha=0.5, linewidth=0.5)
    
    axes[2,1].set_title('Note Generation Overview')
    axes[2,1].set_xlabel('Time (s)')
    axes[2,1].set_ylabel('Note Activity')
    axes[2,1].set_ylim(-0.1, 1.1)
    axes[2,1].legend()
    axes[2,1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        print(f"📊 Prediction analysis plot saved to: {output_path}")
    else:
        plt.show()


def main():
    parser = argparse.ArgumentParser(description="Analyze model's raw predictions")
    parser.add_argument("audio_path", help="Path to audio file")
    parser.add_argument("model_path", help="Path to trained model")
    parser.add_argument("--plot", action="store_true", help="Generate prediction plots")
    parser.add_argument("--save-plot", help="Save plot to file")
    parser.add_argument("--no-save", action="store_true", help="Don't save raw predictions")
    
    args = parser.parse_args()
    
    # Analyze predictions
    predictions, audio_features = analyze_raw_predictions(
        args.audio_path, args.model_path, save_predictions=not args.no_save
    )
    
    # Generate plots if requested
    if args.plot:
        plot_prediction_analysis(predictions, audio_features, args.save_plot)


if __name__ == "__main__":
    main()
