#!/usr/bin/env python3
"""
View the preprocessed feature matrix from the audio pipeline.
Usage: python utils/view_matrix.py <pkl_file_path>
"""

import sys
import pickle
import numpy as np
from pathlib import Path

def view_matrix(pkl_path):
    """Display the preprocessed feature matrix."""
    
    with open(pkl_path, 'rb') as f:
        data = pickle.load(f)
    
    matrix = data['feature_matrix']
    metadata = data['metadata']
    feature_names = metadata['feature_names']
    
    print(f"Preprocessed Feature Matrix")
    print("=" * 60)
    print(f"Shape: {matrix.shape}")
    print(f"Number of onsets: {metadata['n_onsets']}")
    print(f"Feature names: {feature_names}")
    print()
    
    # Display all rows with all features
    print("COMPLETE MATRIX (all 28 features):")
    print("-" * 120)
    print("Row | Onset_Time | F0_Hz | Duration | Chroma_0-11 | MFCC_0-12")
    print("-" * 120)
    
    for i in range(len(matrix)):
        row = matrix[i]
        onset_time = row[0]
        f0 = row[1]
        duration = row[2]
        chroma = row[3:15]
        mfcc = row[15:28]
        
        # Format F0 (handle NaN)
        f0_str = f"{f0:.1f}" if not np.isnan(f0) else "nan"
        
        # Format chroma (show dominant note)
        dominant_chroma = np.argmax(chroma)
        chroma_note = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B'][dominant_chroma]
        chroma_str = f"{chroma_note}({chroma[dominant_chroma]:.2f})"
        
        # Format MFCC (show energy)
        mfcc_energy = mfcc[0]
        mfcc_str = f"E={mfcc_energy:.0f}"
        
        print(f"{i+1:2d}  | {onset_time:8.3f}s | {f0_str:>6}Hz | {duration:8.3f}s | {chroma_str:>10} | {mfcc_str}")
    
    print()
    print("FEATURE BREAKDOWN:")
    print("-" * 40)
    print("Columns 0-2:   Timing features")
    print("  - 0: onset_time (seconds)")
    print("  - 1: f0 (Hz)")
    print("  - 2: duration (seconds)")
    print()
    print("Columns 3-14:  Chroma features (pitch classes)")
    print("  - 3: C, 4: C#, 5: D, 6: D#, 7: E, 8: F")
    print("  - 9: F#, 10: G, 11: G#, 12: A, 13: A#, 14: B")
    print()
    print("Columns 15-27: MFCC features (spectral coefficients)")
    print("  - 15: energy, 16-27: spectral shape coefficients")

if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python utils/view_matrix.py <pkl_file_path>")
        print("Example: python utils/view_matrix.py utils/output/audio_pipeline/raw_preprocessed_features.pkl")
        sys.exit(1)
    
    pkl_file = sys.argv[1]
    view_matrix(pkl_file)
