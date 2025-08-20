#!/usr/bin/env python3
"""
Generate Clone Hero charts from audio files using a trained model.
"""

import argparse
import json
import sys
from pathlib import Path

from src.inference.note_sequence_chart_generator import generate_chart_from_audio, NoteSequenceChartGenerator


def main():
    parser = argparse.ArgumentParser(
        description="Generate Clone Hero charts from audio files",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python generate_chart.py song.mp3 checkpoints/best_model.pt
  python generate_chart.py song.mp3 model.pt --output song.chart --difficulty hard
  python generate_chart.py song.mp3 model.pt --song-name "My Song" --artist "Artist"
  python generate_chart.py song.mp3 model.pt --no-demucs --bpm 140
        """
    )
    
    parser.add_argument(
        "audio_path",
        help="Path to input audio file (MP3, WAV, etc.)"
    )
    
    parser.add_argument(
        "model_path",
        help="Path to trained model checkpoint"
    )
    
    parser.add_argument(
        "--output",
        help="Output chart file path (default: <audio_name>_generated.chart)"
    )
    
    parser.add_argument(
        "--difficulty",
        choices=["easy", "medium", "hard", "expert"],
        default="expert",
        help="Chart difficulty level (default: expert)"
    )
    
    parser.add_argument(
        "--no-demucs",
        action="store_true",
        help="Skip Demucs source separation (use original audio directly, default: False)"
    )
    
    # Song metadata
    parser.add_argument(
        "--song-name",
        help="Song name for chart metadata"
    )
    
    parser.add_argument(
        "--artist",
        help="Artist name for chart metadata"
    )
    
    parser.add_argument(
        "--charter",
        help="Charter name for chart metadata (default: Clone Composer AI)"
    )
    
    parser.add_argument(
        "--bpm",
        type=float,
        help="Song BPM for chart metadata (estimated if not provided)"
    )
    
    parser.add_argument(
        "--genre",
        default="rock",
        help="Song genre for chart metadata (default: rock)"
    )
    
    # Batch processing
    parser.add_argument(
        "--batch",
        action="store_true",
        help="Process multiple files (audio_path should be a directory)"
    )
    
    parser.add_argument(
        "--output-dir",
        help="Output directory for batch processing"
    )
    
    # Advanced options
    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "cuda"],
        default="auto",
        help="Device to use for inference (default: auto)"
    )
    
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable verbose output"
    )
    
    parser.add_argument(
        "--save-intermediates",
        action="store_true",
        help="Save guitar stem and audio features alongside the original audio file"
    )
    
    args = parser.parse_args()
    
    # Check input path
    input_path = Path(args.audio_path)
    if not input_path.exists():
        print(f"Error: Input path does not exist: {input_path}")
        sys.exit(1)
    
    # Check model path
    model_path = Path(args.model_path)
    if not model_path.exists():
        print(f"Error: Model checkpoint does not exist: {model_path}")
        sys.exit(1)
    
    # Prepare song metadata
    song_metadata = {}
    if args.song_name:
        song_metadata['name'] = args.song_name
    if args.artist:
        song_metadata['artist'] = args.artist
    if args.charter:
        song_metadata['charter'] = args.charter
    if args.bpm:
        song_metadata['bpm'] = args.bpm
    if args.genre:
        song_metadata['genre'] = args.genre
    
    try:
        if args.batch:
            # Batch processing
            if not input_path.is_dir():
                print(f"Error: For batch processing, input path must be a directory: {input_path}")
                sys.exit(1)
            
            # Find audio files
            audio_extensions = ['.mp3', '.wav', '.flac', '.m4a', '.ogg']
            audio_files = []
            for ext in audio_extensions:
                audio_files.extend(input_path.rglob(f"*{ext}"))
            
            if not audio_files:
                print(f"Error: No audio files found in directory: {input_path}")
                sys.exit(1)
            
            print(f"Found {len(audio_files)} audio files for batch processing")
            
            # Set output directory
            if args.output_dir:
                output_dir = Path(args.output_dir)
            else:
                output_dir = input_path / "generated_charts"
            
            output_dir.mkdir(parents=True, exist_ok=True)
            
            # Create generator
            generator = NoteSequenceChartGenerator(
                model_path=model_path,
                use_demucs=not args.no_demucs
            )
            
            # Process files
            generated_charts = generator.generate_batch(
                audio_paths=audio_files,
                output_dir=output_dir,
                difficulty=args.difficulty
            )
            
            # Report results
            successful = sum(1 for chart in generated_charts if chart is not None)
            print(f"\nBatch processing completed:")
            print(f"  Successful: {successful}/{len(audio_files)}")
            print(f"  Output directory: {output_dir}")
            
        else:
            # Single file processing
            if input_path.is_dir():
                print(f"Error: Input path is a directory. Use --batch for batch processing.")
                sys.exit(1)
            
            # Auto-detect song name and artist from filename if not provided
            if not args.song_name:
                song_metadata['name'] = input_path.stem
            
            print(f"Generating chart for: {input_path}")
            if song_metadata:
                print("Metadata:")
                for key, value in song_metadata.items():
                    print(f"  {key}: {value}")
            
            chart_path = generate_chart_from_audio(
                audio_path=input_path,
                model_path=model_path,
                output_path=args.output,
                difficulty=args.difficulty,
                use_demucs=not args.no_demucs,
                song_metadata=song_metadata if song_metadata else None,
                save_intermediates=args.save_intermediates
            )
            
            print(f"\n✓ Chart generated successfully: {chart_path}")
            
            # Show chart info
            print(f"\nChart information:")
            print(f"  Difficulty: {args.difficulty}")
            print(f"  Source separation: {'Disabled' if args.no_demucs else 'Enabled (Demucs)'}")
            print(f"  File size: {chart_path.stat().st_size:,} bytes")
            
    except KeyboardInterrupt:
        print("\nGeneration interrupted by user")
        sys.exit(1)
    except Exception as e:
        print(f"Chart generation failed: {e}")
        if args.verbose:
            import traceback
            traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
