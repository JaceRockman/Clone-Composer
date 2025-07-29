"""
Basic Usage Example

This example demonstrates how to use the Clone Hero Chart Generator
to create charts from audio files.
"""

import sys
from pathlib import Path

# Add the src directory to the path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from src.audio_analysis.audio_processor import analyze_song
from src.chart_generator.chart_generator import generate_chart_from_audio, ChartGenerationConfig


def main():
    """Demonstrate basic usage of the Clone Hero Chart Generator."""
    
    print("🎵 Clone Hero Chart Generator - Basic Usage Example")
    print("=" * 50)
    
    # Example 1: Analyze an audio file
    print("\n1. Audio Analysis Example")
    print("-" * 30)
    
    # Note: You would need to provide an actual audio file path
    audio_file = "path/to/your/song.mp3"  # Replace with actual file path
    
    try:
        # Analyze the song
        analysis = analyze_song(audio_file)
        
        print(f"✅ Analysis completed!")
        print(f"   Tempo: {analysis['beat_analysis'].tempo:.1f} BPM")
        print(f"   Duration: {analysis['features'].duration:.1f} seconds")
        print(f"   Key: {analysis['key']} (confidence: {analysis['key_confidence']:.2f})")
        print(f"   Total beats: {len(analysis['beat_analysis'].beat_times)}")
        print(f"   Total onsets: {len(analysis['onset_analysis'].onset_times)}")
        
    except FileNotFoundError:
        print(f"❌ Audio file not found: {audio_file}")
        print("   Please provide a valid audio file path to test this feature.")
    
    # Example 2: Generate a chart
    print("\n2. Chart Generation Example")
    print("-" * 30)
    
    output_dir = "examples/output"
    
    try:
        # Create configuration
        config = ChartGenerationConfig(
            difficulty="expert",
            genre="rock",
            chart_style="technical"
        )
        
        # Generate chart
        chart_data = generate_chart_from_audio(audio_file, output_dir, config)
        
        print(f"✅ Chart generation completed!")
        print(f"   Output directory: {output_dir}")
        print(f"   Total notes generated: {sum(len(notes) for notes in chart_data['notes'].values())}")
        
        # Show note counts by difficulty
        for difficulty, notes in chart_data['notes'].items():
            if notes:
                print(f"   {difficulty}: {len(notes)} notes")
        
    except FileNotFoundError:
        print(f"❌ Audio file not found: {audio_file}")
        print("   Please provide a valid audio file path to test this feature.")
    
    # Example 3: Parse an existing chart
    print("\n3. Chart Parsing Example")
    print("-" * 30)
    
    from src.chart_generator.chart_parser import parse_chart_file
    
    chart_file = "sample_chart.chart"  # Use the sample chart we copied earlier
    
    try:
        # Parse the chart
        data = parse_chart_file(chart_file)
        
        print(f"✅ Chart parsing completed!")
        print(f"   Song: {data['metadata'].name}")
        print(f"   Artist: {data['metadata'].artist}")
        print(f"   Charter: {data['metadata'].charter}")
        print(f"   Genre: {data['metadata'].genre}")
        
        # Show difficulty information
        for difficulty in ["EasySingle", "MediumSingle", "HardSingle", "ExpertSingle"]:
            if difficulty in data['notes'] and data['notes'][difficulty]:
                note_count = len(data['notes'][difficulty])
                print(f"   {difficulty}: {note_count} notes")
        
    except FileNotFoundError:
        print(f"❌ Chart file not found: {chart_file}")
        print("   Please ensure the sample chart file exists.")
    
    print("\n" + "=" * 50)
    print("🎉 Basic usage example completed!")
    print("\nTo use this system with your own files:")
    print("1. Replace 'path/to/your/song.mp3' with an actual audio file path")
    print("2. Run the script to see the analysis and generation in action")
    print("3. Check the 'examples/output' directory for generated charts")


if __name__ == "__main__":
    main()