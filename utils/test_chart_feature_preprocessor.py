#!/usr/bin/env python3
"""
Test script for the ChartFeaturePreprocessor.

This script demonstrates how to use the ChartFeaturePreprocessor to convert
chart files into the desired format: [onset_time, note_value_0-7, duration]
"""

import sys
from pathlib import Path
import numpy as np

# Add src to path for imports
sys.path.append(str(Path(__file__).parent.parent))

from src.processing.charts.chart_feature_extractor import ChartFeatureExtractor
from src.processing.charts.chart_feature_preprocessor import ChartFeaturePreprocessor


def test_chart_feature_preprocessor():
    """Test the chart feature preprocessor with a sample chart file."""
    
    # Initialize the extractor and preprocessor
    chart_extractor = ChartFeatureExtractor()
    chart_preprocessor = ChartFeaturePreprocessor(difficulty='expert')
    
    # Find a test chart file
    test_chart_path = None
    possible_paths = [
        "data/quick_training_data",
        "data/training", 
        "tests/test_samples/songs"
    ]
    
    for base_path in possible_paths:
        if Path(base_path).exists():
            chart_files = list(Path(base_path).rglob("*.chart"))
            if chart_files:
                test_chart_path = chart_files[0]
                break
    
    if not test_chart_path:
        print("No test chart file found. Please ensure you have .chart files in your data directories.")
        return
    
    print(f"Testing with chart file: {test_chart_path}")
    print("=" * 50)
    
    try:
        # Step 1: Extract chart features
        print("1. Extracting chart features...")
        chart_file = chart_extractor.extract_all_features(test_chart_path)
        print(f"   ✓ Chart file loaded successfully")
        print(f"   ✓ Song info: {chart_file.song_info.metadata.get('name', 'Unknown')}")
        
        # Step 2: Preprocess chart features
        print("\n2. Preprocessing chart features...")
        preprocessed_features = chart_preprocessor.preprocess_features(chart_file)
        
        feature_matrix = preprocessed_features['feature_matrix']
        metadata = preprocessed_features['metadata']
        
        print(f"   ✓ Feature matrix shape: {feature_matrix.shape}")
        print(f"   ✓ Number of notes: {metadata['n_notes']}")
        print(f"   ✓ Difficulty: {metadata['difficulty']}")
        print(f"   ✓ Feature names: {metadata['feature_names']}")
        
        # Step 3: Display sample data
        print("\n3. Sample feature data:")
        print("   [onset_time, note_0-7, duration_0-7]")
        print("   " + "-" * 60)
        
        if len(feature_matrix) > 0:
            # Show first 5 onsets
            for i, row in enumerate(feature_matrix[:5]):
                onset_time = row[0]
                note_values = row[1:9]  # note_0-7
                duration_values = row[9:17]  # duration_0-7
                
                # Show which notes are present
                present_notes = []
                for j, (note_val, dur_val) in enumerate(zip(note_values, duration_values)):
                    if note_val == 1:
                        note_name = metadata['note_value_mapping'].get(j, f"Unknown({j})")
                        duration_info = f" ({dur_val:.2f}s)" if dur_val > 0 else ""
                        present_notes.append(f"{note_name}{duration_info}")
                
                notes_str = ", ".join(present_notes) if present_notes else "no notes"
                print(f"   {i+1:2d}. [{onset_time:6.2f}s] {notes_str}")
            
            if len(feature_matrix) > 5:
                print(f"   ... and {len(feature_matrix) - 5} more onsets")
        else:
            print("   No notes found in chart file")
        
        # Step 4: Show statistics
        print("\n4. Feature statistics:")
        if len(feature_matrix) > 0:
            onset_times = feature_matrix[:, 0]
            note_values = feature_matrix[:, 1:9]  # note_0-7
            duration_values = feature_matrix[:, 9:17]  # duration_0-7
            
            print(f"   Onset times: {onset_times.min():.2f}s - {onset_times.max():.2f}s")
            print(f"   Total onsets: {len(onset_times)}")
            
            # Show note type distribution
            print(f"\n   Note type distribution:")
            for i in range(8):
                note_name = metadata['note_value_mapping'].get(i, f"Unknown({i})")
                note_count = np.sum(note_values[:, i])
                duration_count = np.sum(duration_values[:, i] > 0)  # Count notes with duration > 0
                avg_duration = np.mean(duration_values[:, i][duration_values[:, i] > 0]) if np.sum(duration_values[:, i] > 0) > 0 else 0
                print(f"     {i} ({note_name:6s}): {note_count:3d} notes ({duration_count:3d} with duration, avg: {avg_duration:.2f}s)")
        
        # Step 5: Test save/load functionality
        print("\n5. Testing save/load functionality...")
        test_output_path = Path("utils/output/test_chart_features.pkl")
        test_output_path.parent.mkdir(parents=True, exist_ok=True)
        
        chart_preprocessor.save_preprocessed_features(preprocessed_features, test_output_path)
        print(f"   ✓ Features saved to: {test_output_path}")
        
        loaded_features = chart_preprocessor.load_preprocessed_features(test_output_path)
        print(f"   ✓ Features loaded successfully")
        print(f"   ✓ Loaded matrix shape: {loaded_features['feature_matrix'].shape}")
        
        # Clean up
        test_output_path.unlink()
        print(f"   ✓ Test file cleaned up")
        
        print("\n" + "=" * 50)
        print("✓ Chart feature preprocessor test completed successfully!")
        
    except Exception as e:
        print(f"\n❌ Error during testing: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    test_chart_feature_preprocessor()
