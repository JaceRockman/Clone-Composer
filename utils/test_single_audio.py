#!/usr/bin/env python3
"""
Simple test script for audio feature extractor on a single file.
Usage: python utils/test_single_audio.py <audio_file_path>
"""

import sys
import numpy as np
from pathlib import Path

# Add src to path for imports
sys.path.append(str(Path(__file__).parent.parent))

from src.processing.audio.audio_feature_extractor import AudioFeatureExtractor


def test_single_audio(audio_path: str):
    """Test audio feature extractor on a single audio file."""
    
    audio_path = Path(audio_path)
    
    if not audio_path.exists():
        print(f"❌ Audio file not found: {audio_path}")
        return
    
    print(f"Testing audio feature extractor on: {audio_path}")
    print("=" * 60)
    
    try:
        # Initialize extractor
        extractor = AudioFeatureExtractor()
        
        # Extract features
        print("🔍 Extracting audio features...")
        features = extractor.extract_all_features(audio_path)
        
        print(f"✓ Audio features extracted successfully")
        print(f"✓ Audio duration: {features['duration']:.2f}s")
        print(f"✓ Sample rate: {features['sample_rate']} Hz")
        print(f"✓ Total onsets: {len(features['onset_times'])}")
        
        # Debug: show available keys
        print(f"✓ Available keys: {list(features.keys())}")
        
        # Display feature information
        print("\n📊 Feature summary:")
        if 'onset_strengths_at_onsets' in features:
            print(f"  • Onset strength range: {features['onset_strengths_at_onsets'].min():.3f} - {features['onset_strengths_at_onsets'].max():.3f}")
        print(f"  • F0 range: {features['f0'].min():.1f} - {features['f0'].max():.1f} Hz")
        print(f"  • Chroma shape: {features['chroma'].shape}")
        print(f"  • MFCC shape: {features['mfcc'].shape}")
        print(f"  • RMS energy range: {features['rms_energy'].min():.3f} - {features['rms_energy'].max():.3f}")
        
        # Show first few onsets
        if len(features['onset_times']) > 0:
            print("\n🎯 First 10 onsets:")
            for j, onset_time in enumerate(features['onset_times'][:10]):
                # Get onset strength if available
                if 'onset_strengths_at_onsets' in features and j < len(features['onset_strengths_at_onsets']):
                    strength = features['onset_strengths_at_onsets'][j]
                else:
                    strength = 0.0
                
                # Get F0 at this onset (now using same hop_length for consistent mapping)
                onset_frame = features['onset_frames'][j]
                f0_idx = min(onset_frame, len(features['f0']) - 1)  # Direct frame mapping
                f0_val = features['f0'][f0_idx] if f0_idx < len(features['f0']) and not np.isnan(features['f0'][f0_idx]) else 0
                
                print(f"  {j+1:2d}. [{onset_time:6.2f}s] strength={strength:.3f}, f0={f0_val:.1f}Hz")
            
            if len(features['onset_times']) > 10:
                print(f"  ... and {len(features['onset_times']) - 10} more onsets")
        
        # Show detailed chart features summary
        print("\n" + "=" * 60)
        extractor.print_chart_features_summary(features)
        
        # Save detailed features to text file
        print("\n💾 Saving detailed features to text file...")
        output_dir = Path("utils/output/single_audio_tests")
        output_dir.mkdir(parents=True, exist_ok=True)
        
        txt_output_path = output_dir / f"{audio_path.stem}_detailed_features.txt"
        
        with open(txt_output_path, 'w') as f:
            f.write(f"Detailed Audio Features from {audio_path.name}\n")
            f.write("=" * 60 + "\n")
            f.write(f"Audio file: {audio_path}\n")
            f.write(f"Duration: {features['duration']:.2f}s\n")
            f.write(f"Sample rate: {features['sample_rate']} Hz\n")
            f.write(f"Total frames: {features['n_frames']}\n\n")
            
            # Timing Features
            f.write("TIMING FEATURES\n")
            f.write("-" * 30 + "\n")
            f.write(f"Total onsets: {len(features['onset_times'])}\n")
            tempo = float(features['tempo'][0]) if hasattr(features['tempo'], '__len__') else float(features['tempo'])
            f.write(f"Estimated tempo: {tempo:.1f} BPM\n")
            onset_strengths = np.array(features['onset_strengths']) if isinstance(features['onset_strengths'], list) else features['onset_strengths']
            f.write(f"Onset strength range: {float(onset_strengths.min()):.3f} - {float(onset_strengths.max()):.3f}\n")
            f.write(f"Onset times: {list(features['onset_times'])}\n")
            f.write(f"Onset frames: {list(features['onset_frames'])}\n")
            if 'onset_strengths_at_onsets' in features:
                f.write(f"Onset strengths at onsets: {list(features['onset_strengths_at_onsets'])}\n")
            f.write(f"Beat times: {list(features['beat_times'])}\n\n")
            
            # Pitch Features
            f.write("PITCH FEATURES\n")
            f.write("-" * 30 + "\n")
            valid_f0 = features['f0'][~np.isnan(features['f0'])]
            f.write(f"F0 frames: {len(valid_f0)} / {len(features['f0'])} ({len(valid_f0)/len(features['f0'])*100:.1f}% valid)\n")
            if len(valid_f0) > 0:
                f.write(f"F0 range: {valid_f0.min():.1f} - {valid_f0.max():.1f} Hz\n")
                f.write(f"Average F0: {valid_f0.mean():.1f} Hz\n")
            f.write(f"Voiced probability range: {float(features['voiced_probs'].min()):.3f} - {float(features['voiced_probs'].max()):.3f}\n")
            f.write(f"Average voiced probability: {float(np.nanmean(features['voiced_probs'])):.3f}\n")
            f.write(f"MIDI notes range: {float(np.nanmin(features['midi_notes'])):.1f} - {float(np.nanmax(features['midi_notes'])):.1f}\n")
            f.write(f"Chroma shape: {features['chroma'].shape}\n\n")
            
            # Duration/Timbre Features
            f.write("DURATION/TIMBRE FEATURES\n")
            f.write("-" * 30 + "\n")
            f.write(f"RMS energy range: {float(features['rms_energy'].min()):.3f} - {float(features['rms_energy'].max()):.3f}\n")
            f.write(f"Spectral centroid range: {float(features['spectral_centroid'].min()):.1f} - {float(features['spectral_centroid'].max()):.1f} Hz\n")
            f.write(f"Spectral rolloff range: {float(features['spectral_rolloff'].min()):.1f} - {float(features['spectral_rolloff'].max()):.1f} Hz\n")
            f.write(f"Zero crossing rate range: {float(features['zero_crossing_rate'].min()):.3f} - {float(features['zero_crossing_rate'].max()):.3f}\n")
            f.write(f"Spectral bandwidth range: {float(features['spectral_bandwidth'].min()):.1f} - {float(features['spectral_bandwidth'].max()):.1f} Hz\n\n")
            
            # Structure Features
            f.write("STRUCTURE FEATURES\n")
            f.write("-" * 30 + "\n")
            f.write(f"MFCC shape: {features['mfcc'].shape}\n")
            f.write(f"Spectral contrast shape: {features['spectral_contrast'].shape}\n")
            f.write(f"Harmonic energy range: {float(features['harmonic_energy'].min()):.3f} - {float(features['harmonic_energy'].max()):.3f}\n\n")
            
            # Detailed Onset Analysis
            f.write("DETAILED ONSET ANALYSIS\n")
            f.write("-" * 30 + "\n")
            f.write("Format: [onset_time] frame, strength, f0(Hz), voiced_prob, rms_energy\n")
            for j, onset_time in enumerate(features['onset_times']):
                onset_frame = features['onset_frames'][j]
                
                # Get onset strength
                if 'onset_strengths_at_onsets' in features and j < len(features['onset_strengths_at_onsets']):
                    strength = features['onset_strengths_at_onsets'][j]
                else:
                    strength = features['onset_strengths'][onset_frame] if onset_frame < len(features['onset_strengths']) else 0.0
                
                # Get F0 at this onset
                f0_idx = min(onset_frame, len(features['f0']) - 1)
                f0_val = features['f0'][f0_idx] if f0_idx < len(features['f0']) and not np.isnan(features['f0'][f0_idx]) else 0
                
                # Get voiced probability
                voiced_prob = features['voiced_probs'][f0_idx] if f0_idx < len(features['voiced_probs']) else 0
                
                # Get RMS energy
                rms_idx = min(onset_frame, len(features['rms_energy']) - 1)
                rms_val = features['rms_energy'][rms_idx] if rms_idx < len(features['rms_energy']) else 0
                
                f.write(f"{j+1:2d}. [{onset_time:6.2f}s] frame={onset_frame:4d}, strength={strength:.3f}, f0={f0_val:.1f}Hz, voiced={voiced_prob:.3f}, rms={rms_val:.3f}\n")
            
            # Sample F0 Data (first 50 frames)
            f.write(f"\nSAMPLE F0 DATA (first 50 frames)\n")
            f.write("-" * 30 + "\n")
            f.write("Format: frame, f0(Hz), voiced_prob, midi_note\n")
            for i in range(min(50, len(features['f0']))):
                f0_val = features['f0'][i] if not np.isnan(features['f0'][i]) else 0
                voiced_prob = features['voiced_probs'][i]
                midi_note = features['midi_notes'][i] if not np.isnan(features['midi_notes'][i]) else 0
                f.write(f"{i:3d}. f0={f0_val:6.1f}Hz, voiced={voiced_prob:.3f}, midi={midi_note:5.1f}\n")
        
        print(f"✓ Detailed features saved to: {txt_output_path}")
        
        print(f"\n✅ Successfully processed {audio_path.name}")
        
    except Exception as e:
        print(f"❌ Error processing {audio_path.name}: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python utils/test_single_audio.py <audio_file_path>")
        print("Example: python utils/test_single_audio.py data/audio_samples/my_samples/staccato_full_scale_100/raw.wav")
        sys.exit(1)
    
    audio_file = sys.argv[1]
    test_single_audio(audio_file)
