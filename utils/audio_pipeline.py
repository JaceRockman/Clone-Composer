#!/usr/bin/env python3
"""
Audio feature extraction and preprocessing pipeline.
Runs both the AudioFeatureExtractor and AudioFeaturePreprocessor in sequence.
Usage: python utils/audio_pipeline.py <audio_file_path>
"""

import sys
import numpy as np
from pathlib import Path

# Add src to path for imports
sys.path.append(str(Path(__file__).parent.parent))

from src.processing.audio.audio_feature_extractor import AudioFeatureExtractor
from src.processing.audio.audio_feature_preprocessor import AudioFeaturePreprocessor


def run_audio_pipeline(audio_path: str):
    """Run the complete audio feature extraction and preprocessing pipeline."""
    
    audio_path = Path(audio_path)
    
    if not audio_path.exists():
        print(f"❌ Audio file not found: {audio_path}")
        return
    
    print(f"🎵 Running Audio Pipeline on: {audio_path}")
    print("=" * 60)
    
    try:
        # Step 1: Extract raw audio features
        print("🔍 Step 1: Extracting audio features...")
        extractor = AudioFeatureExtractor()
        raw_features = extractor.extract_all_features(audio_path)
        
        print(f"✓ Audio features extracted successfully")
        print(f"✓ Audio duration: {raw_features['duration']:.2f}s")
        print(f"✓ Sample rate: {raw_features['sample_rate']} Hz")
        print(f"✓ Total onsets: {len(raw_features['onset_times'])}")
        
        # Step 2: Preprocess features
        print("\n⚙️  Step 2: Preprocessing features...")
        preprocessor = AudioFeaturePreprocessor(
            pitch_method='f0',
            duration_method='rms_energy',
            use_mfcc='full'
        )
        
        # Get chart features for preprocessing
        chart_features = raw_features.get('chart_features', {})
        if not chart_features:
            print("❌ No chart features found in extracted features")
            return
        
        preprocessed_features = preprocessor.preprocess_features(chart_features)
        
        print(f"✓ Features preprocessed successfully")
        print(f"✓ Feature matrix shape: {preprocessed_features['feature_matrix'].shape}")
        print(f"✓ Number of onsets: {preprocessed_features['metadata']['n_onsets']}")
        
        # Step 3: Save results
        print("\n💾 Step 3: Saving results...")
        output_dir = Path("utils/output/audio_pipeline")
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Save raw features
        raw_output_path = output_dir / f"{audio_path.stem}_raw_features.pkl"
        extractor.save_raw_features(raw_features, raw_output_path)
        print(f"✓ Raw features saved to: {raw_output_path}")
        
        # Save preprocessed features
        preprocessed_output_path = output_dir / f"{audio_path.stem}_preprocessed_features.pkl"
        with open(preprocessed_output_path, 'wb') as f:
            import pickle
            pickle.dump(preprocessed_features, f)
        print(f"✓ Preprocessed features saved to: {preprocessed_output_path}")
        
        # Save detailed text report
        txt_output_path = output_dir / f"{audio_path.stem}_pipeline_report.txt"
        with open(txt_output_path, 'w') as f:
            f.write(f"Audio Pipeline Report for {audio_path.name}\n")
            f.write("=" * 60 + "\n\n")
            
            # Raw features summary
            f.write("RAW FEATURES SUMMARY\n")
            f.write("-" * 30 + "\n")
            f.write(f"Audio file: {audio_path}\n")
            f.write(f"Duration: {raw_features['duration']:.2f}s\n")
            f.write(f"Sample rate: {raw_features['sample_rate']} Hz\n")
            f.write(f"Total onsets: {len(raw_features['onset_times'])}\n")
            f.write(f"Estimated tempo: {float(raw_features['tempo']):.1f} BPM\n\n")
            
            # Preprocessed features summary
            f.write("PREPROCESSED FEATURES SUMMARY\n")
            f.write("-" * 30 + "\n")
            feature_matrix = preprocessed_features['feature_matrix']
            metadata = preprocessed_features['metadata']
            f.write(f"Feature matrix shape: {feature_matrix.shape}\n")
            f.write(f"Number of onsets: {metadata['n_onsets']}\n")
            f.write(f"Duration method: {metadata['duration_method']}\n")
            f.write(f"Pitch method: {metadata['pitch_method']}\n")
            f.write(f"MFCC usage: {metadata['use_mfcc']}\n")
            f.write(f"Feature names: {metadata['feature_names']}\n\n")
            
            # Sample of preprocessed features
            f.write("SAMPLE PREPROCESSED FEATURES (first 5 onsets)\n")
            f.write("-" * 50 + "\n")
            f.write("Format: [onset_time] f0, duration, chroma_peak, mfcc_summary\n")
            for i in range(min(5, len(feature_matrix))):
                onset_time = feature_matrix[i, 0] if feature_matrix.shape[1] > 0 else 0
                f0 = feature_matrix[i, 1] if feature_matrix.shape[1] > 1 else 0
                duration = feature_matrix[i, 2] if feature_matrix.shape[1] > 2 else 0
                
                # Find dominant chroma (pitch class)
                chroma_values = feature_matrix[i, 3:15] if feature_matrix.shape[1] >= 15 else []
                if len(chroma_values) > 0:
                    dominant_chroma = np.argmax(chroma_values)
                    chroma_strength = chroma_values[dominant_chroma]
                    chroma_note = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B'][dominant_chroma]
                    chroma_info = f"{chroma_note}({chroma_strength:.2f})"
                else:
                    chroma_info = "none"
                
                # MFCC summary (first coefficient is energy-related)
                mfcc_values = feature_matrix[i, 15:28] if feature_matrix.shape[1] >= 28 else []
                if len(mfcc_values) > 0:
                    mfcc_energy = mfcc_values[0]  # First MFCC is energy-related
                    mfcc_info = f"energy={mfcc_energy:.0f}"
                else:
                    mfcc_info = "none"
                
                f.write(f"{i+1:2d}. [{onset_time:6.2f}s] f0={f0:.1f}Hz, dur={duration:.3f}s, chroma={chroma_info}, mfcc={mfcc_info}\n")
            
            # Add feature breakdown
            f.write(f"\nFEATURE BREAKDOWN\n")
            f.write("-" * 30 + "\n")
            f.write("Columns 0-2:   timing (onset_time, f0, duration)\n")
            f.write("Columns 3-14:  chroma features (12 pitch classes)\n")
            f.write("Columns 15-27: MFCC features (13 spectral coefficients)\n")
        
        print(f"✓ Pipeline report saved to: {txt_output_path}")
        
        # Display summary
        print("\n📊 Pipeline Summary:")
        print(f"  • Raw features: {len(raw_features)} feature types")
        print(f"  • Preprocessed matrix: {preprocessed_features['feature_matrix'].shape}")
        print(f"  • Onsets processed: {preprocessed_features['metadata']['n_onsets']}")
        print(f"  • Output files: 3 files saved to {output_dir}")
        
        print(f"\n✅ Pipeline completed successfully for {audio_path.name}")
        
    except Exception as e:
        print(f"❌ Error in pipeline: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python utils/audio_pipeline.py <audio_file_path>")
        print("Example: python utils/audio_pipeline.py data/audio_samples/my_samples/staccato_full_scale_100/raw.wav")
        sys.exit(1)
    
    audio_file = sys.argv[1]
    run_audio_pipeline(audio_file)
