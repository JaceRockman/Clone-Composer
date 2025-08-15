#!/usr/bin/env python3
"""
Script to analyze audio features from pickle files.
"""

import pickle
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import argparse


def load_features(pkl_path):
    """Load features from pickle file."""
    with open(pkl_path, 'rb') as f:
        return pickle.load(f)


def analyze_features(features):
    """Print detailed analysis of audio features."""
    print("🎸 Audio Features Analysis")
    print("=" * 60)
    
    # Basic info
    duration = features.get('duration', 0)
    sample_rate = features.get('sample_rate', 0)
    n_frames = features.get('n_frames', 0)
    tempo = features.get('tempo', [0])[0] if 'tempo' in features else 0
    
    print(f"📊 Basic Info:")
    print(f"   Duration: {duration:.2f} seconds")
    print(f"   Sample Rate: {sample_rate} Hz")
    print(f"   Frames: {n_frames}")
    print(f"   Tempo: {tempo:.1f} BPM")
    print()
    
    # Onset and beat info
    if 'onsets' in features:
        onsets = features['onsets']
        print(f"🎵 Timing Info:")
        print(f"   Detected Onsets: {len(onsets)}")
        print(f"   Onset Rate: {len(onsets)/duration:.1f} onsets/second")
    
    if 'beats' in features:
        beats = features['beats']
        print(f"   Detected Beats: {len(beats)}")
        print(f"   Beat Rate: {len(beats)/duration:.1f} beats/second")
    print()
    
    # Feature arrays
    print(f"📈 Feature Arrays:")
    for key, value in features.items():
        if isinstance(value, np.ndarray) and key not in ['tempo', 'beats', 'onsets']:
            print(f"   {key:20s}: {str(value.shape):15s} range:[{value.min():.3f}, {value.max():.3f}]")
    print()
    
    # Musical features
    if 'harmonic_ratio' in features:
        print(f"🎼 Musical Analysis:")
        print(f"   Harmonic Ratio: {features['harmonic_ratio']:.3f}")
        if 'percussive_ratio' in features:
            print(f"   Percussive Ratio: {features['percussive_ratio']:.3f}")
        print()


def plot_key_features(features, output_path=None):
    """Plot key features over time."""
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle('🎸 Guitar Stem Audio Features Analysis', fontsize=16)
    
    # Time axis
    duration = features.get('duration', 0)
    if 'spectral_centroid' in features:
        n_frames = len(features['spectral_centroid'])
        time_axis = np.linspace(0, duration, n_frames)
    else:
        time_axis = np.arange(n_frames) if 'n_frames' in features else []
    
    # Plot 1: Spectral Centroid
    if 'spectral_centroid' in features and len(time_axis) > 0:
        axes[0,0].plot(time_axis, features['spectral_centroid'])
        axes[0,0].set_title('Spectral Centroid (Brightness)')
        axes[0,0].set_xlabel('Time (s)')
        axes[0,0].set_ylabel('Hz')
        axes[0,0].grid(True, alpha=0.3)
    
    # Plot 2: Onset Strength
    if 'onset_strength' in features and len(time_axis) > 0:
        axes[0,1].plot(time_axis, features['onset_strength'])
        axes[0,1].set_title('Onset Strength (Note Events)')
        axes[0,1].set_xlabel('Time (s)')
        axes[0,1].set_ylabel('Strength')
        axes[0,1].grid(True, alpha=0.3)
        
        # Mark detected onsets
        if 'onsets' in features:
            onset_times = features['onsets'] / features.get('sample_rate', 22050)
            for onset_time in onset_times:
                if onset_time <= duration:
                    axes[0,1].axvline(x=onset_time, color='red', alpha=0.6, linewidth=0.5)
    
    # Plot 3: Chroma (first few components)
    if 'chroma' in features:
        chroma = features['chroma']
        for i in range(min(3, chroma.shape[0])):
            axes[1,0].plot(time_axis, chroma[i], label=f'Chroma {i}', alpha=0.7)
        axes[1,0].set_title('Chroma Features (Pitch Content)')
        axes[1,0].set_xlabel('Time (s)')
        axes[1,0].set_ylabel('Strength')
        axes[1,0].legend()
        axes[1,0].grid(True, alpha=0.3)
    
    # Plot 4: Zero Crossing Rate
    if 'zero_crossing_rate' in features and len(time_axis) > 0:
        axes[1,1].plot(time_axis, features['zero_crossing_rate'])
        axes[1,1].set_title('Zero Crossing Rate (Noise/Harmony)')
        axes[1,1].set_xlabel('Time (s)')
        axes[1,1].set_ylabel('Rate')
        axes[1,1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        print(f"📊 Plot saved to: {output_path}")
    else:
        plt.show()


def main():
    parser = argparse.ArgumentParser(description="Analyze audio features from pickle file")
    parser.add_argument("pickle_file", help="Path to pickle file containing audio features")
    parser.add_argument("--plot", action="store_true", help="Generate plots of key features")
    parser.add_argument("--save-plot", help="Save plot to file instead of displaying")
    
    args = parser.parse_args()
    
    pkl_path = Path(args.pickle_file)
    if not pkl_path.exists():
        print(f"Error: File {pkl_path} not found!")
        return
    
    print(f"Loading features from: {pkl_path}")
    features = load_features(pkl_path)
    
    analyze_features(features)
    
    if args.plot:
        plot_key_features(features, args.save_plot)


if __name__ == "__main__":
    main()
