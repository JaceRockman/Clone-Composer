#!/usr/bin/env python3
"""
Prepare training data by processing MP3 files and chart files.

This script will:
1. Extract guitar stems from MP3 files using Demucs
2. Extract audio features from guitar stems using librosa
3. Extract chart features from .chart files
"""

import argparse
import sys
from pathlib import Path

from src.audio_processing.demucs_separator import separate_training_data
from src.audio_processing.feature_extractor import extract_features_for_training_data, create_feature_summary
from src.chart_processing.chart_parser import process_training_charts


def main():
    parser = argparse.ArgumentParser(
        description="Prepare training data for Clone Composer",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python prepare_training_data.py data/quick_training_data
  python prepare_training_data.py data/quick_training_data --skip-separation
  python prepare_training_data.py data/quick_training_data --audio-only
        """
    )
    
    parser.add_argument(
        "data_dir",
        help="Directory containing training data (subdirectories with MP3 and .chart files)"
    )
    
    parser.add_argument(
        "--skip-separation",
        action="store_true",
        help="Skip Demucs audio separation (use if guitar stems already exist)"
    )
    
    parser.add_argument(
        "--skip-audio-features",
        action="store_true",
        help="Skip audio feature extraction"
    )
    
    parser.add_argument(
        "--skip-chart-features",
        action="store_true",
        help="Skip chart feature extraction"
    )
    
    parser.add_argument(
        "--audio-only",
        action="store_true",
        help="Only process audio features (skip chart processing)"
    )
    
    parser.add_argument(
        "--chart-only",
        action="store_true",
        help="Only process chart features (skip audio processing)"
    )
    
    args = parser.parse_args()
    
    data_dir = Path(args.data_dir)
    if not data_dir.exists():
        print(f"Error: Data directory does not exist: {data_dir}")
        sys.exit(1)
    
    print(f"Preparing training data in: {data_dir}")
    print("=" * 50)
    
    try:
        # Step 1: Audio separation
        if not args.skip_separation and not args.chart_only:
            print("\n1. Extracting guitar stems using Demucs...")
            separate_training_data(data_dir)
            print("✓ Guitar stem extraction completed")
        else:
            print("\n1. Skipping guitar stem extraction")
        
        # Step 2: Audio feature extraction
        if not args.skip_audio_features and not args.chart_only:
            print("\n2. Extracting audio features...")
            extract_features_for_training_data(data_dir)
            print("✓ Audio feature extraction completed")
            
            # Create feature summary
            print("\n   Creating audio feature summary...")
            summary_df = create_feature_summary(data_dir)
            if not summary_df.empty:
                summary_path = data_dir / "audio_feature_summary.csv"
                summary_df.to_csv(summary_path, index=False)
                print(f"   ✓ Audio feature summary saved to: {summary_path}")
        else:
            print("\n2. Skipping audio feature extraction")
        
        # Step 3: Chart feature extraction
        if not args.skip_chart_features and not args.audio_only:
            print("\n3. Extracting chart features...")
            process_training_charts(data_dir)
            print("✓ Chart feature extraction completed")
        else:
            print("\n3. Skipping chart feature extraction")
        
        print("\n" + "=" * 50)
        print("✓ Training data preparation completed successfully!")
        
        # Show summary of prepared data
        print("\nSummary of prepared data:")
        
        # Count files
        mp3_files = list(data_dir.rglob("*.mp3"))
        chart_files = list(data_dir.rglob("*.chart"))
        stem_files = list(data_dir.rglob("*_guitar_stem.wav"))
        audio_feature_files = list(data_dir.rglob("*_features.pkl"))
        chart_feature_files = list(data_dir.rglob("*_chart_features.pkl"))
        
        print(f"  MP3 files: {len(mp3_files)}")
        print(f"  Chart files: {len(chart_files)}")
        print(f"  Guitar stems: {len(stem_files)}")
        print(f"  Audio feature files: {len(audio_feature_files)}")
        print(f"  Chart feature files: {len(chart_feature_files)}")
        
        # Check for potential issues
        if len(audio_feature_files) == 0 and not args.audio_only:
            print("\n⚠️  Warning: No audio feature files found!")
        
        if len(chart_feature_files) == 0 and not args.chart_only:
            print("⚠️  Warning: No chart feature files found!")
        
        if len(audio_feature_files) > 0 and len(chart_feature_files) > 0:
            print(f"\n✓ Ready for training with {min(len(audio_feature_files), len(chart_feature_files))} matched pairs")
        
    except KeyboardInterrupt:
        print("\n\nInterrupted by user")
        sys.exit(1)
    except Exception as e:
        print(f"\nError during data preparation: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
