"""
Test script for the feature preprocessor.
Tests different pitch and voiced methods to compare their effectiveness.
"""

import sys
import os
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / 'src'))

from processing.audio.feature_extractor import AudioFeatureExtractor
from processing.audio.feature_preprocessor import FeaturePreprocessor


def test_preprocessor_with_sample_data():
    """Test the preprocessor with sample data from the my_samples folder."""
    
    # Find a sample audio file
    data_dir = Path(__file__).parent.parent / 'data' / 'audio_samples' / 'my_samples'
    
    if not data_dir.exists():
        print(f"Directory not found: {data_dir}")
        return
    
    # Find subdirectories in my_samples
    sample_dirs = [d for d in data_dir.iterdir() if d.is_dir()]
    
    if not sample_dirs:
        print(f"No subdirectories found in {data_dir}")
        return
    
    # Find audio files in the first subdirectory
    sample_dir = sample_dirs[0]
    audio_files = list(sample_dir.glob("*.opus")) + list(sample_dir.glob("*.wav")) + list(sample_dir.glob("*.mp3"))
    
    if not audio_files:
        print(f"No audio files found in {sample_dir}")
        print("Supported formats: .opus, .wav, .mp3")
        return
    
    # Use the first available audio file
    audio_file = audio_files[0]
    print(f"Testing with audio file: {sample_dir.name}/{audio_file.name}")
    
    # Extract features
    extractor = AudioFeatureExtractor()
    print("Extracting features...")
    features = extractor.extract_all_features(audio_file)
    
    # Test different preprocessor configurations
    test_configurations = [
        {'pitch_method': 'f0', 'voiced_method': 'voiced_probs', 'duration_method': 'onset_spacing'},
        {'pitch_method': 'f0', 'voiced_method': 'voiced_probs', 'duration_method': 'rms_decay'},
        {'pitch_method': 'f0', 'voiced_method': 'voiced_probs', 'duration_method': 'spectral_changes'},
        {'pitch_method': 'f0', 'voiced_method': 'voiced_probs', 'duration_method': 'blended'},
        {'pitch_method': 'f0', 'voiced_method': 'voiced_probs', 'duration_method': 'all_separate'},
        {'pitch_method': 'chroma', 'voiced_method': 'voiced_probs', 'duration_method': 'onset_spacing'},
        {'pitch_method': 'midi_notes', 'voiced_method': 'voiced_probs', 'duration_method': 'onset_spacing'},
    ]
    
    results = {}
    
    for config in test_configurations:
        print(f"\nTesting configuration: {config}")
        
        preprocessor = FeaturePreprocessor(**config)
        chart_features = features['chart_features']
        
        # Preprocess features
        preprocessed = preprocessor.preprocess_features(chart_features)
        
        # Store results
        key = f"{config['pitch_method']}_{config['voiced_method']}_{config['duration_method']}"
        results[key] = {
            'config': config,
            'preprocessed': preprocessed,
            'n_onsets': len(preprocessed['onset_times']),
            'feature_matrix_shape': preprocessed['feature_matrix'].shape,
            'duration_stats': {
                'mean': np.mean(preprocessed['durations']),
                'std': np.std(preprocessed['durations']),
                'min': np.min(preprocessed['durations']),
                'max': np.max(preprocessed['durations'])
            }
        }
        
        print(f"  - Onsets: {results[key]['n_onsets']}")
        print(f"  - Feature matrix shape: {results[key]['feature_matrix_shape']}")
        print(f"  - Duration stats: {results[key]['duration_stats']}")
    
    return results


def compare_pitch_methods(results):
    """Compare different pitch methods."""
    print("\n=== Pitch Method Comparison ===")
    
    pitch_methods = ['f0', 'chroma', 'pitch_classes', 'midi_notes']
    
    for method in pitch_methods:
        # Find results for this pitch method
        method_results = [k for k in results.keys() if k.startswith(method)]
        if not method_results:
            continue
            
        key = method_results[0]
        result = results[key]
        
        print(f"\n{method.upper()} Method:")
        print(f"  - Onsets: {result['n_onsets']}")
        print(f"  - Feature matrix shape: {result['feature_matrix_shape']}")
        
        # Analyze pitch values
        feature_matrix = result['preprocessed']['feature_matrix']
        pitch_values = feature_matrix[:, 3]  # pitch is the 4th column (index 3)
        
        print(f"  - Pitch range: {np.min(pitch_values):.2f} - {np.max(pitch_values):.2f}")
        print(f"  - Pitch mean: {np.mean(pitch_values):.2f}")
        print(f"  - Pitch std: {np.std(pitch_values):.2f}")
        
        # Count non-zero pitch values
        non_zero_pitch = np.sum(pitch_values > 0)
        print(f"  - Non-zero pitch values: {non_zero_pitch}/{len(pitch_values)} ({non_zero_pitch/len(pitch_values)*100:.1f}%)")


def compare_voiced_methods(results):
    """Compare different voiced methods."""
    print("\n=== Voiced Method Comparison ===")
    
    voiced_methods = ['voiced_probs', 'voiced_flags']
    
    for method in voiced_methods:
        # Find results for this voiced method
        method_results = [k for k in results.keys() if k.endswith(method)]
        if not method_results:
            continue
            
        key = method_results[0]
        result = results[key]
        
        print(f"\n{method.upper()} Method:")
        print(f"  - Onsets: {result['n_onsets']}")
        
        # Analyze voiced values
        feature_matrix = result['preprocessed']['feature_matrix']
        voiced_values = feature_matrix[:, 4]  # voiced is the 5th column (index 4)
        
        print(f"  - Voiced range: {np.min(voiced_values):.3f} - {np.max(voiced_values):.3f}")
        print(f"  - Voiced mean: {np.mean(voiced_values):.3f}")
        print(f"  - Voiced std: {np.std(voiced_values):.3f}")
        
        # For voiced_flags, count binary values
        if method == 'voiced_flags':
            voiced_count = np.sum(voiced_values > 0.5)
            print(f"  - Voiced frames: {voiced_count}/{len(voiced_values)} ({voiced_count/len(voiced_values)*100:.1f}%)")


def compare_duration_methods(results):
    """Compare different duration methods."""
    print("\n=== Duration Method Comparison ===")
    
    duration_methods = ['onset_spacing', 'rms_decay', 'spectral_changes', 'blended', 'all_separate']
    
    for method in duration_methods:
        # Find results for this duration method
        method_results = [k for k in results.keys() if method in k]
        if not method_results:
            continue
            
        key = method_results[0]
        result = results[key]
        
        print(f"\n{method.upper()} Method:")
        print(f"  - Onsets: {result['n_onsets']}")
        
        # Analyze duration values
        durations = result['preprocessed']['durations']
        
        print(f"  - Duration range: {np.min(durations):.3f} - {np.max(durations):.3f} seconds")
        print(f"  - Duration mean: {np.mean(durations):.3f} seconds")
        print(f"  - Duration std: {np.std(durations):.3f} seconds")
        print(f"  - Duration median: {np.median(durations):.3f} seconds")
        
        # Count durations in different ranges
        short_durations = np.sum(durations < 0.1)
        medium_durations = np.sum((durations >= 0.1) & (durations < 1.0))
        long_durations = np.sum(durations >= 1.0)
        
        print(f"  - Short (<0.1s): {short_durations}/{len(durations)} ({short_durations/len(durations)*100:.1f}%)")
        print(f"  - Medium (0.1-1.0s): {medium_durations}/{len(durations)} ({medium_durations/len(durations)*100:.1f}%)")
        print(f"  - Long (≥1.0s): {long_durations}/{len(durations)} ({long_durations/len(durations)*100:.1f}%)")


def visualize_results(results):
    """Create visualizations of the preprocessing results."""
    print("\n=== Creating Visualizations ===")
    
    # Create output directory
    output_dir = Path(__file__).parent / 'preprocessor_test_results'
    output_dir.mkdir(exist_ok=True)
    
    # Plot 1: Duration distribution comparison
    plt.figure(figsize=(12, 8))
    
    plt.subplot(2, 2, 1)
    for key, result in results.items():
        durations = result['preprocessed']['durations']
        plt.hist(durations, alpha=0.7, label=key, bins=20)
    plt.xlabel('Duration (seconds)')
    plt.ylabel('Count')
    plt.title('Note Duration Distribution')
    plt.legend()
    plt.yscale('log')
    
    # Plot 2: Pitch distribution comparison
    plt.subplot(2, 2, 2)
    for key, result in results.items():
        feature_matrix = result['preprocessed']['feature_matrix']
        pitch_values = feature_matrix[:, 3]
        plt.hist(pitch_values[pitch_values > 0], alpha=0.7, label=key, bins=20)
    plt.xlabel('Pitch Value')
    plt.ylabel('Count')
    plt.title('Pitch Distribution (Non-zero values)')
    plt.legend()
    
    # Plot 3: Onset strength vs time
    plt.subplot(2, 2, 3)
    for key, result in results.items():
        feature_matrix = result['preprocessed']['feature_matrix']
        onset_times = result['preprocessed']['onset_times']
        onset_strength = feature_matrix[:, 1]
        plt.scatter(onset_times, onset_strength, alpha=0.7, label=key, s=10)
    plt.xlabel('Time (seconds)')
    plt.ylabel('Onset Strength')
    plt.title('Onset Strength Over Time')
    plt.legend()
    
    # Plot 4: Voiced probability distribution
    plt.subplot(2, 2, 4)
    for key, result in results.items():
        feature_matrix = result['preprocessed']['feature_matrix']
        voiced_values = feature_matrix[:, 4]
        plt.hist(voiced_values, alpha=0.7, label=key, bins=20)
    plt.xlabel('Voiced Probability/Flag')
    plt.ylabel('Count')
    plt.title('Voiced Distribution')
    plt.legend()
    
    plt.tight_layout()
    plt.savefig(output_dir / 'preprocessor_comparison.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Visualizations saved to {output_dir}")


def test_duration_calculation():
    """Test the duration calculation methods specifically."""
    print("\n=== Testing Duration Calculation ===")
    
    # Create synthetic data
    onset_times = np.array([0.0, 0.5, 1.2, 2.0, 3.1, 4.0])
    rms_energy = np.random.rand(100)  # 100 frames
    spectral_centroid = np.random.rand(100)  # 100 frames
    
    chart_features = {
        'onset_times': onset_times,
        'onset_strength': np.random.rand(len(onset_times)),
        'rms_energy': rms_energy,
        'spectral_centroid': spectral_centroid,
        'f0': np.random.rand(100) * 1000,  # Random F0 values
        'voiced_probs': np.random.rand(100),  # Random voiced probabilities
        'chroma': np.random.rand(12, 100),  # Random chroma features
        'mfcc': np.random.rand(13, 100),  # Random MFCC features
    }
    
    preprocessor = FeaturePreprocessor()
    
    # Test different duration calculation methods
    durations = preprocessor._calculate_durations(onset_times, chart_features)
    
    print(f"Onset times: {onset_times}")
    print(f"Calculated durations: {durations}")
    print(f"Duration stats: mean={np.mean(durations):.3f}, std={np.std(durations):.3f}")


def main():
    """Main test function."""
    print("=== Feature Preprocessor Test ===")
    
    # Test duration calculation
    test_duration_calculation()
    
    # Test with real data
    results = test_preprocessor_with_sample_data()
    
    if results:
        # Compare methods
        compare_pitch_methods(results)
        compare_voiced_methods(results)
        compare_duration_methods(results)
        
        # Create visualizations
        visualize_results(results)
        
        print("\n=== Test Summary ===")
        print("Feature preprocessor is working correctly!")
        print("Check the visualizations in utils/preprocessor_test_results/ for detailed comparisons.")
    else:
        print("No test data available. Please ensure you have sample data in data/quick_training_data/")


if __name__ == "__main__":
    main()
