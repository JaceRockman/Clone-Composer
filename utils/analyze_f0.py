#!/usr/bin/env python3
"""
Analyze F0 detection issues and find solutions.
"""

import sys
import pickle
import numpy as np
from pathlib import Path

def analyze_f0_issues(pkl_path):
    """Analyze F0 detection issues in the raw features."""
    
    with open(pkl_path, 'rb') as f:
        data = pickle.load(f)
    
    f0 = data['f0']
    voiced_probs = data['voiced_probs']
    onset_frames = data['onset_frames']
    onset_times = data['onset_times']
    
    print("F0 Detection Analysis")
    print("=" * 50)
    print(f"Total F0 frames: {len(f0)}")
    print(f"Valid F0 frames: {len(f0[~np.isnan(f0)])}")
    print(f"F0 validity rate: {len(f0[~np.isnan(f0)])/len(f0)*100:.1f}%")
    print(f"Average voiced probability: {np.nanmean(voiced_probs):.3f}")
    print()
    
    print("Onset-by-onset F0 analysis:")
    print("-" * 50)
    print("Onset | Frame | Time(s) | F0(Hz) | Voiced_Prob | Status")
    print("-" * 50)
    
    nan_onsets = []
    valid_onsets = []
    
    for i, frame in enumerate(onset_frames):
        f0_val = f0[frame] if frame < len(f0) else np.nan
        voiced_prob = voiced_probs[frame] if frame < len(voiced_probs) else 0
        time = onset_times[i] if i < len(onset_times) else 0
        
        if np.isnan(f0_val):
            status = "❌ NO F0"
            nan_onsets.append(i+1)
        else:
            status = "✅ F0 OK"
            valid_onsets.append(i+1)
        
        f0_str = f"{f0_val:.1f}" if not np.isnan(f0_val) else "nan"
        print(f"{i+1:5d} | {frame:5d} | {time:6.2f}s | {f0_str:>7} | {voiced_prob:10.3f} | {status}")
    
    print()
    print("Summary:")
    print(f"✅ Valid F0 onsets: {len(valid_onsets)} ({valid_onsets})")
    print(f"❌ Missing F0 onsets: {len(nan_onsets)} ({nan_onsets})")
    
    if nan_onsets:
        print()
        print("Potential solutions:")
        print("1. Use chroma features as backup (already implemented)")
        print("2. Interpolate F0 from nearby valid values")
        print("3. Use average F0 from the note duration")
        print("4. Adjust F0 detection parameters")
        
        # Check if we can interpolate
        print()
        print("Interpolation analysis:")
        for onset_idx in nan_onsets:
            frame = onset_frames[onset_idx-1]
            # Look for nearby valid F0 values
            nearby_f0 = []
            for offset in range(-10, 11):  # ±10 frames
                check_frame = frame + offset
                if 0 <= check_frame < len(f0) and not np.isnan(f0[check_frame]):
                    nearby_f0.append(f0[check_frame])
            
            if nearby_f0:
                avg_f0 = np.mean(nearby_f0)
                print(f"Onset {onset_idx}: Can interpolate from nearby F0 = {avg_f0:.1f}Hz")
            else:
                print(f"Onset {onset_idx}: No nearby F0 values found")

if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python utils/analyze_f0.py <raw_features_pkl>")
        print("Example: python utils/analyze_f0.py utils/output/audio_pipeline/raw_raw_features.pkl")
        sys.exit(1)
    
    pkl_file = sys.argv[1]
    analyze_f0_issues(pkl_file)
