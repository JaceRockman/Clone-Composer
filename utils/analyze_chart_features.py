#!/usr/bin/env python3
"""
Analysis script for the chart feature extractor.

This script analyzes the chart feature extraction pipeline on chart files
from the quick training data to extract note sequences and timing information.
Useful for debugging and validating the chart processing pipeline with real data.
"""

import sys
from pathlib import Path
import numpy as np

# Add src to path for imports
sys.path.append(str(Path(__file__).parent.parent))

from src.processing.charts.chart_feature_extractor import ChartFeatureExtractor
from src.processing.charts.chart_data_structures import NoteType


def get_note_type_name(note_type: int) -> str:
    """Get the name of a note type from its integer value."""
    note_type_mapping = {
        0: 'Green',
        1: 'Red', 
        2: 'Yellow',
        3: 'Blue',
        4: 'Orange',
        5: 'Forced',
        6: 'Tap',
        7: 'Open',
        8: 'StarPower'
    }
    return note_type_mapping.get(note_type, f'Unknown({note_type})')


def analyze_chart_features():
    """Analyze the chart feature extractor on chart files from quick training data."""
    
    # Initialize the chart feature extractor
    chart_extractor = ChartFeatureExtractor()
    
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
    print("ANALYZING CHART FEATURE EXTRACTOR")
    print("=" * 60)
    
    # Process first 3 songs (or all if less than 3)
    songs_to_process = song_dirs[:3]
    
    for i, song_dir in enumerate(songs_to_process):
        print(f"\n{i+1}. Processing: {song_dir.name}")
        print("-" * 40)
        
        # Find chart file
        chart_files = list(song_dir.glob("*.chart"))
        if not chart_files:
            print(f"   ❌ No .chart file found in {song_dir.name}")
            continue
        
        chart_path = chart_files[0]
        print(f"   📄 Chart file: {chart_path.name}")
        
        try:
            # Extract chart features
            print("   🔍 Extracting chart features...")
            chart_file = chart_extractor.extract_all_features(chart_path)
            
            print(f"   ✓ Chart file loaded successfully")
            print(f"   ✓ Song info: {chart_file.song_info.metadata.get('name', 'Unknown')}")
            
            # Display chart structure information
            print("   📊 Chart structure:")
            print(f"     • SyncTrack: {len(chart_file.sync_track.events)} events")
            print(f"     • ExpertSingle: {len(chart_file.expert_single.get_notes()) if chart_file.expert_single else 0} notes")
            print(f"     • HardSingle: {len(chart_file.hard_single.get_notes()) if chart_file.hard_single else 0} notes")
            print(f"     • MediumSingle: {len(chart_file.medium_single.get_notes()) if chart_file.medium_single else 0} notes")
            print(f"     • EasySingle: {len(chart_file.easy_single.get_notes()) if chart_file.easy_single else 0} notes")
            
            # Get expert notes for detailed analysis
            expert_notes = chart_file.expert_single.get_notes() if chart_file.expert_single else []
            
            if expert_notes:
                print(f"   🎵 Expert difficulty analysis:")
                print(f"     • Total notes: {len(expert_notes)}")
                
                # Analyze note types
                note_types = {}
                for note in expert_notes:
                    note_type = note.type_value
                    if note_type not in note_types:
                        note_types[note_type] = 0
                    note_types[note_type] += 1
                
                print(f"     • Note type distribution:")
                for note_type, count in sorted(note_types.items()):
                    note_name = get_note_type_name(note_type)
                    print(f"       - {note_name} (type {note_type}): {count} notes")
                
                # Analyze timing
                if expert_notes:
                    positions = [note.position for note in expert_notes]
                    lengths = [note.length for note in expert_notes if note.length > 0]
                    
                    # Convert to seconds
                    start_time = chart_extractor.ticks_to_seconds(min(positions), chart_file)
                    end_time = chart_extractor.ticks_to_seconds(max(positions), chart_file)
                    
                    print(f"     • Time range: {start_time:.2f}s - {end_time:.2f}s")
                    print(f"     • Notes with duration: {len(lengths)}")
                    
                    if lengths:
                        avg_duration = np.mean([chart_extractor.ticks_to_seconds(length, chart_file) for length in lengths])
                        max_duration = max([chart_extractor.ticks_to_seconds(length, chart_file) for length in lengths])
                        print(f"     • Average note duration: {avg_duration:.2f}s")
                        print(f"     • Max note duration: {max_duration:.2f}s")
                
                # Show first few notes
                print("   🎯 First 10 expert notes:")
                for j, note in enumerate(expert_notes[:10]):
                    note_time = chart_extractor.ticks_to_seconds(note.position, chart_file)
                    note_name = get_note_type_name(note.type_value)
                    duration = chart_extractor.ticks_to_seconds(note.length, chart_file) if note.length > 0 else 0
                    
                    duration_str = f" (duration: {duration:.2f}s)" if duration > 0 else ""
                    print(f"     {j+1:2d}. [{note_time:6.2f}s] {note_name}{duration_str}")
                
                if len(expert_notes) > 10:
                    print(f"     ... and {len(expert_notes) - 10} more notes")
            
            # Save extracted chart data
            print("   💾 Saving chart features...")
            output_path = Path("utils/output") / f"{song_dir.name}_chart_features.pkl"
            output_path.parent.mkdir(parents=True, exist_ok=True)
            
            import pickle
            with open(output_path, 'wb') as f:
                pickle.dump(chart_file, f)
            print(f"   ✓ Chart features saved to: {output_path}")
            
            # Create text preview file
            print("   📝 Creating chart preview file...")
            txt_output_path = Path("utils/output") / f"{song_dir.name}_chart_preview.txt"
            
            with open(txt_output_path, 'w') as f:
                f.write(f"Chart Features from {song_dir.name}\n")
                f.write("=" * 50 + "\n")
                f.write(f"Chart file: {chart_path.name}\n")
                f.write(f"Song name: {chart_file.song_info.metadata.get('name', 'Unknown')}\n\n")
                
                f.write("Chart Structure:\n")
                f.write("-" * 20 + "\n")
                f.write(f"SyncTrack events: {len(chart_file.sync_track.events)}\n")
                f.write(f"ExpertSingle notes: {len(chart_file.expert_single.get_notes()) if chart_file.expert_single else 0}\n")
                f.write(f"HardSingle notes: {len(chart_file.hard_single.get_notes()) if chart_file.hard_single else 0}\n")
                f.write(f"MediumSingle notes: {len(chart_file.medium_single.get_notes()) if chart_file.medium_single else 0}\n")
                f.write(f"EasySingle notes: {len(chart_file.easy_single.get_notes()) if chart_file.easy_single else 0}\n\n")
                
                if expert_notes:
                    f.write("Expert Difficulty Analysis:\n")
                    f.write("-" * 30 + "\n")
                    f.write(f"Total notes: {len(expert_notes)}\n")
                    
                    # Note type distribution
                    f.write("Note type distribution:\n")
                    for note_type, count in sorted(note_types.items()):
                        note_name = get_note_type_name(note_type)
                        f.write(f"  - {note_name} (type {note_type}): {count} notes\n")
                    
                    # Timing info
                    if expert_notes:
                        positions = [note.position for note in expert_notes]
                        start_time = chart_extractor.ticks_to_seconds(min(positions), chart_file)
                        end_time = chart_extractor.ticks_to_seconds(max(positions), chart_file)
                        f.write(f"\nTime range: {start_time:.2f}s - {end_time:.2f}s\n")
                        
                        lengths = [note.length for note in expert_notes if note.length > 0]
                        if lengths:
                            avg_duration = np.mean([chart_extractor.ticks_to_seconds(length, chart_file) for length in lengths])
                            max_duration = max([chart_extractor.ticks_to_seconds(length, chart_file) for length in lengths])
                            f.write(f"Notes with duration: {len(lengths)}\n")
                            f.write(f"Average note duration: {avg_duration:.2f}s\n")
                            f.write(f"Max note duration: {max_duration:.2f}s\n")
                    
                    f.write("\nFirst 30 Expert Notes:\n")
                    f.write("-" * 30 + "\n")
                    f.write("Format: [time] note_type(duration)\n")
                    
                    for j, note in enumerate(expert_notes[:30]):
                        note_time = chart_extractor.ticks_to_seconds(note.position, chart_file)
                        note_name = get_note_type_name(note.type_value)
                        duration = chart_extractor.ticks_to_seconds(note.length, chart_file) if note.length > 0 else 0
                        
                        duration_str = f"({duration:.2f}s)" if duration > 0 else ""
                        f.write(f"{j+1:2d}. [{note_time:6.2f}s] {note_name}{duration_str}\n")
                    
                    if len(expert_notes) > 30:
                        f.write(f"\n... and {len(expert_notes) - 30} more notes\n")
            
            print(f"   ✓ Chart preview saved to: {txt_output_path}")
            
            print(f"   ✅ Successfully processed {song_dir.name}")
            
        except Exception as e:
            print(f"   ❌ Error processing {song_dir.name}: {e}")
            import traceback
            traceback.print_exc()
    
    print("\n" + "=" * 60)
    print("CHART FEATURE ANALYSIS COMPLETED")
    print("=" * 60)
    print(f"Processed {len(songs_to_process)} songs from quick training data")
    print("Check utils/output/ for chart feature files")


if __name__ == "__main__":
    analyze_chart_features()
