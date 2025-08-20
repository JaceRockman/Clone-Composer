"""
Example script demonstrating how to use the feature preprocessor.

This script shows how to:
1. Extract raw audio features using AudioFeatureExtractor
2. Preprocess them into onset-aligned format using FeaturePreprocessor
3. Compare different preprocessing configurations
"""

import sys
from pathlib import Path
import numpy as np

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / 'src'))

from processing.audio import AudioFeatureExtractor, FeaturePreprocessor


def example_basic_usage():
    """Basic usage example of the feature preprocessor."""
    print("=== Basic Feature Preprocessor Usage ===")
    
    # Find a sample audio file
    data_dir = Path(__file__).parent.parent / 'data' / 'audio_samples' / 'my_samples'
    
    if not data_dir.exists():
        print(f"Directory not found: {data_dir}")
        print("Please ensure you have subdirectories with audio files in data/audio_samples/my_samples/")
        return
    
    # Find subdirectories in my_samples
    sample_dirs = [d for d in data_dir.iterdir() if d.is_dir()]
    
    if not sample_dirs:
        print(f"No subdirectories found in {data_dir}")
        print("Please ensure you have subdirectories with audio files in data/audio_samples/my_samples/")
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
    print(f"Using audio file: {sample_dir.name}/{audio_file.name}")
    
    # Step 1: Extract raw features
    print("\n1. Extracting raw audio features...")
    extractor = AudioFeatureExtractor()
    features = extractor.extract_all_features(audio_file)
    
    chart_features = features['chart_features']
    print(f"   - Found {len(chart_features['onset_times'])} onsets")
    print(f"   - Audio duration: {features['duration']:.2f} seconds")
    
    # Step 2: Preprocess features with default settings
    print("\n2. Preprocessing features with default settings...")
    preprocessor = FeaturePreprocessor()
    preprocessed = preprocessor.preprocess_features(chart_features)
    
    print(f"   - Feature matrix shape: {preprocessed['feature_matrix'].shape}")
    print(f"   - Feature names: {preprocessed['metadata']['feature_names']}")
    print(f"   - Duration range: {np.min(preprocessed['durations']):.3f} - {np.max(preprocessed['durations']):.3f} seconds")
    
    # Step 3: Show feature matrix structure
    print("\n3. Feature matrix structure:")
    feature_matrix = preprocessed['feature_matrix']
    feature_names = preprocessed['metadata']['feature_names']
    
    for i, name in enumerate(feature_names):
        values = feature_matrix[:, i]
        print(f"   - {name}: range [{np.min(values):.3f}, {np.max(values):.3f}], mean {np.mean(values):.3f}")


def example_comparison_methods():
    """Example comparing different preprocessing methods."""
    print("\n=== Comparing Different Preprocessing Methods ===")
    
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
        return
    
    # Use the first available audio file
    audio_file = audio_files[0]
    
    # Extract features once
    extractor = AudioFeatureExtractor()
    features = extractor.extract_all_features(audio_file)
    chart_features = features['chart_features']
    
    # Test different configurations
    configurations = [
        {'pitch_method': 'f0', 'voiced_method': 'voiced_probs', 'name': 'F0 + Voiced Probs'},
        {'pitch_method': 'chroma', 'voiced_method': 'voiced_probs', 'name': 'Chroma + Voiced Probs'},
        {'pitch_method': 'midi_notes', 'voiced_method': 'voiced_flags', 'name': 'MIDI + Voiced Flags'},
    ]
    
    results = {}
    
    for config in configurations:
        print(f"\nTesting: {config['name']}")
        
        # Create preprocessor with specific configuration
        preprocessor = FeaturePreprocessor(
            pitch_method=config['pitch_method'],
            voiced_method=config['voiced_method']
        )
        
        # Preprocess features
        preprocessed = preprocessor.preprocess_features(chart_features)
        
        # Analyze results
        feature_matrix = preprocessed['feature_matrix']
        pitch_values = feature_matrix[:, 3]  # pitch column
        voiced_values = feature_matrix[:, 4]  # voiced column
        
        results[config['name']] = {
            'n_onsets': len(preprocessed['onset_times']),
            'pitch_range': (np.min(pitch_values), np.max(pitch_values)),
            'pitch_nonzero': np.sum(pitch_values > 0),
            'voiced_range': (np.min(voiced_values), np.max(voiced_values)),
            'mean_duration': np.mean(preprocessed['durations'])
        }
        
        print(f"   - Onsets: {results[config['name']]['n_onsets']}")
        print(f"   - Pitch range: {results[config['name']]['pitch_range']}")
        print(f"   - Non-zero pitch values: {results[config['name']]['pitch_nonzero']}")
        print(f"   - Mean duration: {results[config['name']]['mean_duration']:.3f}s")
    
    return results


def example_save_load():
    """Example of saving and loading preprocessed features."""
    print("\n=== Save/Load Example ===")
    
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
        return
    
    # Use the first available audio file
    audio_file = audio_files[0]
    
    # Extract and preprocess features
    extractor = AudioFeatureExtractor()
    features = extractor.extract_all_features(audio_file)
    chart_features = features['chart_features']
    
    preprocessor = FeaturePreprocessor()
    preprocessed = preprocessor.preprocess_features(chart_features)
    
    # Save preprocessed features
    output_path = Path(__file__).parent / 'example_preprocessed_features.pkl'
    preprocessor.save_preprocessed_features(preprocessed, output_path)
    print(f"Saved preprocessed features to: {output_path}")
    
    # Load preprocessed features
    loaded_features = preprocessor.load_preprocessed_features(output_path)
    print(f"Loaded features with {len(loaded_features['onset_times'])} onsets")
    
    # Verify they're the same
    original_shape = preprocessed['feature_matrix'].shape
    loaded_shape = loaded_features['feature_matrix'].shape
    print(f"Original shape: {original_shape}, Loaded shape: {loaded_shape}")
    print(f"Features match: {np.array_equal(preprocessed['feature_matrix'], loaded_features['feature_matrix'])}")


def main():
    """Main example function."""
    print("Feature Preprocessor Examples")
    print("=" * 50)
    
    # Run examples
    example_basic_usage()
    example_comparison_methods()
    example_save_load()
    
    print("\n" + "=" * 50)
    print("Examples completed!")
    print("\nKey points:")
    print("- The preprocessor converts raw audio features into onset-aligned format")
    print("- You can choose different pitch methods: f0, chroma, pitch_classes, midi_notes")
    print("- You can choose different voiced methods: voiced_probs, voiced_flags")
    print("- The feature matrix includes timing, pitch, voiced, MFCC, and RMS features")
    print("- Duration is calculated using multiple methods and blended together")


if __name__ == "__main__":
    main()
