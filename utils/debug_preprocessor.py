#!/usr/bin/env python3
"""
Debug script for the audio feature preprocessor.
"""

import sys
import numpy as np
from pathlib import Path

# Add src to path for imports
sys.path.append(str(Path(__file__).parent.parent))

from src.processing.audio.audio_feature_extractor import AudioFeatureExtractor
from src.processing.audio.audio_feature_preprocessor import AudioFeaturePreprocessor


def debug_preprocessor():
    """Debug the preprocessor step by step."""
    
    audio_path = "data/audio_samples/my_samples/staccato_full_scale_100/raw.wav"
    
    print("🔍 Step 1: Extract raw features...")
    extractor = AudioFeatureExtractor()
    raw_features = extractor.extract_all_features(audio_path)
    chart_features = raw_features['chart_features']
    
    print(f"✓ Raw features extracted")
    print(f"  - Chroma shape: {chart_features['chroma'].shape}")
    print(f"  - MFCC shape: {chart_features['mfcc'].shape}")
    print(f"  - F0 shape: {chart_features['f0'].shape}")
    print(f"  - Onset frames: {len(chart_features['onset_frames'])}")
    
    print("\n⚙️  Step 2: Test preprocessor...")
    preprocessor = AudioFeaturePreprocessor(
        pitch_method='f0',
        duration_method='rms_energy',
        use_mfcc='full'
    )
    
    # Test duration calculation
    print("  Testing duration calculation...")
    try:
        durations_in_frames, durations_in_time = preprocessor._calculate_durations(chart_features, 'rms_energy')
        print(f"    ✓ Durations calculated: {len(durations_in_frames)} durations")
        print(f"    ✓ Duration range: {durations_in_time.min():.3f}s - {durations_in_time.max():.3f}s")
    except Exception as e:
        print(f"    ❌ Duration calculation failed: {e}")
        return
    
    # Test pitch feature extraction
    print("  Testing pitch feature extraction...")
    try:
        f0_values, chroma_values = preprocessor._extract_pitch_features(chart_features, durations_in_frames)
        print(f"    ✓ F0 values shape: {f0_values.shape}")
        print(f"    ✓ Chroma values shape: {chroma_values.shape}")
        print(f"    ✓ F0 range: {np.nanmin(f0_values):.1f} - {np.nanmax(f0_values):.1f} Hz")
    except Exception as e:
        print(f"    ❌ Pitch extraction failed: {e}")
        import traceback
        traceback.print_exc()
        return
    
    # Test MFCC feature extraction
    print("  Testing MFCC feature extraction...")
    try:
        mfcc_features = preprocessor._extract_mfcc_features(chart_features, durations_in_frames)
        print(f"    ✓ MFCC features shape: {mfcc_features.shape}")
    except Exception as e:
        print(f"    ❌ MFCC extraction failed: {e}")
        import traceback
        traceback.print_exc()
        return
    
    # Test full preprocessing
    print("  Testing full preprocessing...")
    try:
        preprocessed_features = preprocessor.preprocess_features(chart_features)
        print(f"    ✓ Full preprocessing successful")
        print(f"    ✓ Feature matrix shape: {preprocessed_features['feature_matrix'].shape}")
        print(f"    ✓ Expected features: {len(preprocessed_features['metadata']['feature_names'])}")
        print(f"    ✓ Actual features: {preprocessed_features['feature_matrix'].shape[1]}")
    except Exception as e:
        print(f"    ❌ Full preprocessing failed: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    debug_preprocessor()
