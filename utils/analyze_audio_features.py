#!/usr/bin/env python3
"""
Analysis script for the audio feature extractor.

This script analyzes the audio feature extraction pipeline on audio files
from the quick training data to extract onset times, pitch, and other audio features.
Useful for debugging and validating the audio processing pipeline with real data.
"""

import sys
from pathlib import Path
import numpy as np

# Add src to path for imports
sys.path.append(str(Path(__file__).parent.parent))

from src.processing.audio.audio_feature_extractor import AudioFeatureExtractor


def analyze_audio_features():
    """Analyze the audio feature extractor on audio files from quick training data."""
    
    # Initialize the audio feature extractor
    audio_extractor = AudioFeatureExtractor()
    
    # Path to quick training data
    quick_training_path = Path("data/quick_training_data")
    
    if not quick_training_path.exists():
        print(f"Quick training data directory not found: {quick_training_path}")
        return
    
    # Find all song directories
    song_dirs = [d for d in quick_training_path.iterdir() if d.is_dir()]
    
    if not song_dirs:
        print("No song directories found in quick training data.")
        return
    
    print(f"Found {len(song_dirs)} songs in quick training data:")
    for song_dir in song_dirs:
        print(f"  - {song_dir.name}")
    
    print("\n" + "=" * 60)
    print("ANALYZING AUDIO FEATURE EXTRACTOR")
    print("=" * 60)
    
    # Process first 3 songs (or all if less than 3)
    songs_to_process = song_dirs[:3]
    
    for i, song_dir in enumerate(songs_to_process):
        print(f"\n{i+1}. Processing: {song_dir.name}")
        print("-" * 40)
        
        # Find audio files
        audio_files = []
        for ext in ['*.wav', '*.mp3', '*.ogg']:
            audio_files.extend(list(song_dir.glob(ext)))
        
        if not audio_files:
            print(f"   ❌ No audio files found in {song_dir.name}")
            continue
        
        # Prefer guitar stem files if available
        guitar_files = [f for f in audio_files if 'guitar' in f.name.lower()]
        if guitar_files:
            audio_path = guitar_files[0]
            print(f"   🎸 Using guitar stem: {audio_path.name}")
        else:
            audio_path = audio_files[0]
            print(f"   🎵 Using audio file: {audio_path.name}")
        
        try:
            # Extract audio features
            print("   🔍 Extracting audio features...")
            audio_features = audio_extractor.extract_all_features(audio_path)
            
            print(f"   ✓ Audio features extracted successfully")
            print(f"   ✓ Audio duration: {audio_features['duration']:.2f}s")
            print(f"   ✓ Sample rate: {audio_features['sample_rate']} Hz")
            
            # Display feature information
            print("   📊 Feature summary:")
            print(f"     • Onset times: {len(audio_features['onset_times'])} onsets")
            print(f"     • Onset strength range: {audio_features['onset_strength'].min():.3f} - {audio_features['onset_strength'].max():.3f}")
            print(f"     • F0 range: {audio_features['f0'].min():.1f} - {audio_features['f0'].max():.1f} Hz")
            print(f"     • Chroma shape: {audio_features['chroma'].shape}")
            print(f"     • MFCC shape: {audio_features['mfcc'].shape}")
            print(f"     • RMS energy range: {audio_features['rms_energy'].min():.3f} - {audio_features['rms_energy'].max():.3f}")
            
            # Show first few onsets
            if len(audio_features['onset_times']) > 0:
                print("   🎯 First 10 onsets:")
                for j, (onset_time, strength) in enumerate(zip(audio_features['onset_times'][:10], audio_features['onset_strength'][:10])):
                    # Get F0 at this onset
                    onset_frame = audio_features['onset_frames'][j]
                    f0_idx = min(onset_frame // 512, len(audio_features['f0']) - 1)  # Approximate frame mapping
                    f0_val = audio_features['f0'][f0_idx] if f0_idx < len(audio_features['f0']) else 0
                    
                    print(f"     {j+1:2d}. [{onset_time:6.2f}s] strength={strength:.3f}, f0={f0_val:.1f}Hz")
                
                if len(audio_features['onset_times']) > 10:
                    print(f"     ... and {len(audio_features['onset_times']) - 10} more onsets")
            
            # Save features
            print("   💾 Saving audio features...")
            output_path = Path("utils/output") / f"{song_dir.name}_audio_features.pkl"
            output_path.parent.mkdir(parents=True, exist_ok=True)
            
            import pickle
            with open(output_path, 'wb') as f:
                pickle.dump(audio_features, f)
            print(f"   ✓ Audio features saved to: {output_path}")
            
            # Create text preview file
            print("   📝 Creating audio preview file...")
            txt_output_path = Path("utils/output") / f"{song_dir.name}_audio_preview.txt"
            
            with open(txt_output_path, 'w') as f:
                f.write(f"Audio Features from {song_dir.name}\n")
                f.write("=" * 50 + "\n")
                f.write(f"Audio file: {audio_path.name}\n")
                f.write(f"Duration: {audio_features['duration']:.2f}s\n")
                f.write(f"Sample rate: {audio_features['sample_rate']} Hz\n")
                f.write(f"Total onsets: {len(audio_features['onset_times'])}\n\n")
                
                f.write("Feature Statistics:\n")
                f.write("-" * 30 + "\n")
                f.write(f"Onset strength: {audio_features['onset_strength'].min():.3f} - {audio_features['onset_strength'].max():.3f}\n")
                f.write(f"F0 range: {audio_features['f0'].min():.1f} - {audio_features['f0'].max():.1f} Hz\n")
                f.write(f"RMS energy: {audio_features['rms_energy'].min():.3f} - {audio_features['rms_energy'].max():.3f}\n")
                f.write(f"Chroma shape: {audio_features['chroma'].shape}\n")
                f.write(f"MFCC shape: {audio_features['mfcc'].shape}\n\n")
                
                f.write("First 20 Onsets:\n")
                f.write("-" * 30 + "\n")
                f.write("Format: [onset_time] strength, f0(Hz)\n")
                
                for j in range(min(20, len(audio_features['onset_times']))):
                    onset_time = audio_features['onset_times'][j]
                    strength = audio_features['onset_strength'][j]
                    onset_frame = audio_features['onset_frames'][j]
                    f0_idx = min(onset_frame // 512, len(audio_features['f0']) - 1)
                    f0_val = audio_features['f0'][f0_idx] if f0_idx < len(audio_features['f0']) else 0
                    
                    f.write(f"{j+1:2d}. [{onset_time:6.2f}s] strength={strength:.3f}, f0={f0_val:.1f}Hz\n")
                
                if len(audio_features['onset_times']) > 20:
                    f.write(f"\n... and {len(audio_features['onset_times']) - 20} more onsets\n")
            
            print(f"   ✓ Audio preview saved to: {txt_output_path}")
            
            print(f"   ✅ Successfully processed {song_dir.name}")
            
        except Exception as e:
            print(f"   ❌ Error processing {song_dir.name}: {e}")
            import traceback
            traceback.print_exc()
    
    print("\n" + "=" * 60)
    print("AUDIO FEATURE ANALYSIS COMPLETED")
    print("=" * 60)
    print(f"Processed {len(songs_to_process)} songs from quick training data")
    print("Check utils/output/ for audio feature files")


if __name__ == "__main__":
    analyze_audio_features()
