#!/usr/bin/env python3
"""
Analyze raw model predictions from saved audio features.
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

from src.model.chart_model import create_model


def load_model(model_path):
    """Load the trained model."""
    checkpoint = torch.load(model_path, map_location='cpu')
    
    # Get model config from checkpoint
    model_config = checkpoint.get('model_config', {})
    model = create_model(**model_config)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    return model


def prepare_model_input(audio_features, audio_feature_dim=512):
    """Convert audio features to model input format using native resolution (no interpolation)."""
    from src.audio_processing.feature_extractor import AudioFeatureExtractor
    
    # Use the feature extractor's approach for consistency
    extractor = AudioFeatureExtractor()
    feature_matrix = extractor.get_feature_matrix_for_model(audio_features)
    
    if feature_matrix is None or feature_matrix.size == 0:
        duration = audio_features.get('duration', 60.0)
        # Use a reasonable default sequence length based on timing features
        default_length = int(duration * 44100 / 512)  # Approximate frames at sr=44100, hop=512
        time_axis = np.linspace(0, duration, default_length)
        return torch.zeros(default_length, audio_feature_dim), time_axis
    
    # Create time axis based on actual feature length (native resolution)
    duration = audio_features.get('duration', 60.0)
    time_axis = np.linspace(0, duration, feature_matrix.shape[0])
    
    # Pad or truncate to target dimension if needed
    current_dim = feature_matrix.shape[1]
    if current_dim < audio_feature_dim:
        # Pad with zeros
        padding = np.zeros((feature_matrix.shape[0], audio_feature_dim - current_dim))
        feature_matrix = np.concatenate([feature_matrix, padding], axis=1)
    elif current_dim > audio_feature_dim:
        # Truncate
        feature_matrix = feature_matrix[:, :audio_feature_dim]
    
    return torch.tensor(feature_matrix, dtype=torch.float32), time_axis


def analyze_model_predictions(features_path, model_path):
    """Analyze raw model predictions."""
    
    print(f"🎸 Analyzing Raw Model Predictions")
    print("=" * 60)
    
    # Load audio features
    print(f"📊 Loading features from: {features_path}")
    with open(features_path, 'rb') as f:
        audio_features = pickle.load(f)
    
    # Load model
    print(f"🧠 Loading model from: {model_path}")
    model = load_model(model_path)
    
    # Prepare model input
    print(f"⚙️ Preparing model input...")
    model_input, time_axis = prepare_model_input(audio_features)
    
    print(f"   Input shape: {model_input.shape}")
    print(f"   Time steps: {len(time_axis)}")
    print(f"   Duration: {audio_features['duration']:.2f} seconds")
    
    # Get raw predictions
    print(f"🔮 Getting raw model predictions...")
    with torch.no_grad():
        model_input_batch = model_input.unsqueeze(0)  # Add batch dimension
        raw_predictions = model(model_input_batch, None)  # No target for inference
    
    # Convert to numpy
    predictions_np = raw_predictions.squeeze(0).cpu().numpy()
    
    print(f"📈 Raw Predictions Shape: {predictions_np.shape}")
    print()
    
    # Analyze prediction components
    analyze_prediction_components(predictions_np, audio_features, time_axis)
    
    # Save analysis
    save_analysis(predictions_np, audio_features, time_axis, features_path)
    
    return predictions_np, audio_features, time_axis


def analyze_prediction_components(predictions, audio_features, time_axis):
    """Analyze the different components of model predictions."""
    
    print("🔍 Raw Prediction Analysis:")
    print("-" * 50)
    
    # Note density (feature 0)
    note_density = predictions[:, 0]
    print(f"📊 Note Density (Column 0):")
    print(f"   Range: [{note_density.min():.4f}, {note_density.max():.4f}]")
    print(f"   Mean: {note_density.mean():.4f}")
    print(f"   Std: {note_density.std():.4f}")
    print(f"   Above 0.1: {(note_density > 0.1).sum()}/{len(note_density)} time steps")
    print(f"   Above 0.5: {(note_density > 0.5).sum()}/{len(note_density)} time steps")
    print(f"   Above 0.9: {(note_density > 0.9).sum()}/{len(note_density)} time steps")
    print()
    
    # Fret distribution (features 1-6)
    if predictions.shape[1] >= 7:
        fret_dist = predictions[:, 1:7]
        print(f"🎸 Fret Distribution (Columns 1-6):")
        fret_names = ['Green (0)', 'Red (1)', 'Yellow (2)', 'Blue (3)', 'Orange (4)', 'Open (7)']
        for i in range(6):
            fret_vals = fret_dist[:, i]
            print(f"   {fret_names[i]:12s}: mean={fret_vals.mean():.4f}, max={fret_vals.max():.4f}, active>{(fret_vals > 0.5).sum()}")
        print()
    
    # Other features
    if predictions.shape[1] > 7:
        print(f"🎵 Other Features:")
        feature_names = ['Velocity', 'Complexity', 'Sustained', 'Transitions']
        for i, name in enumerate(feature_names):
            if predictions.shape[1] > 7 + i:
                feat = predictions[:, 7 + i]
                print(f"   {name:12s}: mean={feat.mean():.4f}, max={feat.max():.4f}, active>{(feat > 0.5).sum()}")
        print()
    
    # Compare with audio analysis
    if 'onsets' in audio_features:
        n_onsets = len(audio_features['onsets'])
        duration = audio_features['duration']
        onset_rate = n_onsets / duration
        
        predicted_notes = (note_density > 0.1).sum()
        pred_rate = predicted_notes / len(time_axis) * len(time_axis) / duration
        
        print(f"🎯 Comparison with Audio Analysis:")
        print(f"   Detected onsets: {n_onsets} ({onset_rate:.1f}/sec)")
        print(f"   Predicted active (>0.1): {predicted_notes} ({pred_rate:.1f}/sec)")
        print(f"   Prediction efficiency: {predicted_notes/n_onsets:.1%}")


def save_analysis(predictions, audio_features, time_axis, features_path):
    """Save detailed analysis data."""
    
    analysis_data = {
        'raw_predictions': predictions,
        'time_axis': time_axis,
        'audio_features': audio_features,
        'analysis_timestamp': np.datetime64('now')
    }
    
    # Save analysis file
    features_path_obj = Path(features_path)
    analysis_file = features_path_obj.parent / f"{features_path_obj.stem.replace('_features', '')}_prediction_analysis.pkl"
    
    with open(analysis_file, 'wb') as f:
        pickle.dump(analysis_data, f)
    
    print(f"💾 Detailed analysis saved to: {analysis_file}")


def plot_prediction_analysis(predictions, audio_features, time_axis, output_path=None):
    """Create detailed plots of the predictions."""
    
    fig, axes = plt.subplots(3, 2, figsize=(16, 12))
    fig.suptitle('🎸 Raw Model Predictions Analysis', fontsize=16)
    
    # Plot 1: Note Density
    note_density = predictions[:, 0]
    axes[0,0].plot(time_axis, note_density, 'b-', linewidth=1.5, label='Note Density')
    axes[0,0].axhline(y=0.5, color='red', linestyle='--', alpha=0.7, label='Typical Threshold')
    axes[0,0].axhline(y=0.1, color='orange', linestyle='--', alpha=0.7, label='Low Threshold')
    axes[0,0].set_title('Note Density Prediction')
    axes[0,0].set_ylabel('Probability')
    axes[0,0].legend()
    axes[0,0].grid(True, alpha=0.3)
    axes[0,0].set_ylim(-0.1, 1.1)
    
    # Plot 2: Fret Distribution (if available)
    if predictions.shape[1] >= 7:
        fret_dist = predictions[:, 1:7]
        colors = ['green', 'red', 'yellow', 'blue', 'orange', 'purple']
        fret_names = ['Green', 'Red', 'Yellow', 'Blue', 'Orange', 'Open']
        
        for i in range(6):
            axes[0,1].plot(time_axis, fret_dist[:, i], color=colors[i], 
                          label=fret_names[i], alpha=0.8, linewidth=1)
        axes[0,1].set_title('Fret Distribution Predictions')
        axes[0,1].set_ylabel('Probability')
        axes[0,1].legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        axes[0,1].grid(True, alpha=0.3)
    
    # Plot 3: Onset Strength Comparison
    if 'onset_strength' in audio_features:
        # Get onset strength at native resolution (no interpolation)
        onset_strength = audio_features['onset_strength']
        original_duration = audio_features['duration']
        original_times = np.linspace(0, original_duration, len(onset_strength))
        
        # Plot both at their native resolutions
        axes[1,0].plot(original_times, onset_strength / onset_strength.max(), 'gray', 
                      alpha=0.7, label='Onset Strength (normalized)', linewidth=1)
        axes[1,0].plot(time_axis, note_density, 'blue', alpha=0.8, label='Note Density Prediction', linewidth=2)
        axes[1,0].set_title('Prediction vs Audio Onsets')
        axes[1,0].set_ylabel('Normalized Strength')
        axes[1,0].legend()
        axes[1,0].grid(True, alpha=0.3)
    
    # Plot 4: Other features (if available)
    if predictions.shape[1] > 7:
        feature_names = ['Velocity', 'Complexity', 'Sustained', 'Transitions']
        colors = ['purple', 'orange', 'brown', 'pink']
        
        for i, (name, color) in enumerate(zip(feature_names, colors)):
            if predictions.shape[1] > 7 + i:
                axes[1,1].plot(time_axis, predictions[:, 7 + i], 
                              color=color, label=name, alpha=0.8, linewidth=1)
        
        axes[1,1].set_title('Other Feature Predictions')
        axes[1,1].set_ylabel('Value')
        axes[1,1].legend()
        axes[1,1].grid(True, alpha=0.3)
    
    # Plot 5: Note Generation Simulation
    note_threshold = 0.1  # Lower threshold to see more activity
    predicted_notes = note_density > note_threshold
    
    axes[2,0].fill_between(time_axis, 0, 1, where=predicted_notes, 
                          alpha=0.3, color='green', label=f'Predicted Notes (>{note_threshold})')
    axes[2,0].plot(time_axis, note_density, 'blue', alpha=0.7, label='Note Density')
    
    axes[2,0].set_title('Note Generation Simulation')
    axes[2,0].set_xlabel('Time (s)')
    axes[2,0].set_ylabel('Activity')
    axes[2,0].legend()
    axes[2,0].grid(True, alpha=0.3)
    
    # Plot 6: Statistical Summary
    axes[2,1].text(0.1, 0.9, 'Prediction Statistics:', fontsize=12, fontweight='bold', 
                  transform=axes[2,1].transAxes)
    
    stats_text = f"""
Note Density:
  Mean: {note_density.mean():.4f}
  Max: {note_density.max():.4f}
  Active (>0.1): {(note_density > 0.1).sum()}/{len(note_density)}
  Active (>0.5): {(note_density > 0.5).sum()}/{len(note_density)}

Time Steps: {len(time_axis)}
Duration: {time_axis[-1]:.1f}s
Prediction Rate: {len(time_axis)/time_axis[-1]:.1f} steps/sec
"""
    
    if 'onsets' in audio_features:
        n_onsets = len(audio_features['onsets'])
        stats_text += f"\nAudio Onsets: {n_onsets}"
        stats_text += f"\nPrediction Efficiency: {(note_density > 0.1).sum()/n_onsets:.1%}"
    
    axes[2,1].text(0.1, 0.8, stats_text, fontsize=10, 
                  transform=axes[2,1].transAxes, verticalalignment='top')
    axes[2,1].set_xlim(0, 1)
    axes[2,1].set_ylim(0, 1)
    axes[2,1].axis('off')
    
    plt.tight_layout()
    
    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        print(f"📊 Prediction analysis plot saved to: {output_path}")
    else:
        plt.show()


def main():
    parser = argparse.ArgumentParser(description="Analyze raw model predictions from features")
    parser.add_argument("features_file", help="Path to audio features pickle file")
    parser.add_argument("model_path", help="Path to trained model")
    parser.add_argument("--plot", action="store_true", help="Generate prediction plots")
    parser.add_argument("--save-plot", help="Save plot to file")
    
    args = parser.parse_args()
    
    # Analyze predictions
    predictions, audio_features, time_axis = analyze_model_predictions(
        args.features_file, args.model_path
    )
    
    # Generate plots if requested
    if args.plot:
        plot_prediction_analysis(predictions, audio_features, time_axis, args.save_plot)


if __name__ == "__main__":
    main()
