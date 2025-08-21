#!/usr/bin/env python3
"""
Note sequence processor for direct note event training.
"""

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
import pickle

from .chart_feature_extractor import ChartFeatureExtractor
from .chart_data_structures import ChartNoteEvent, NoteCode


@dataclass
class NoteEvent:
    """Represents a single note event for training."""
    time: float  # Time in seconds
    fret: int    # Fret number (0-4 for colors, 7 for open)
    duration: float  # Duration in seconds (0 for tap notes)
    tick: int    # Tick position for reference


class NoteSequenceProcessor:
    """Convert Clone Hero charts to note sequences for LLM training."""
    
    def __init__(self, time_resolution: float = 0.1):
        """
        Initialize processor.
        
        Args:
            time_resolution: Time resolution in seconds for sequence steps
        """
        self.time_resolution = time_resolution
        self.chart_parser = ChartFeatureExtractor()
    
    def chart_to_note_sequence(self, chart_path: Path, max_duration: Optional[float] = None) -> List[NoteEvent]:
        """
        Convert Clone Hero chart to note sequence.
        
        Args:
            chart_path: Path to .chart file
            max_duration: Maximum duration to process (None for full song)
            
        Returns:
            List of note events
        """
        # Parse chart
        chart_file = self.chart_parser.parse_chart_file(chart_path)
        
        # Get expert notes (or fall back to other difficulties)
        expert_section = chart_file.expert_single
        if not expert_section or not expert_section.get_notes():
            # Try other difficulties
            for difficulty in ['hard', 'medium', 'easy']:
                try:
                    section = chart_file.get_notes_for_difficulty(difficulty)
                    if section and section.get_notes():
                        expert_section = section
                        break
                except ValueError:
                    continue
        
        if not expert_section or not expert_section.get_notes():
            return []
        
        # Get notes and convert to events
        notes = expert_section.get_notes()
        note_events = []
        
        for note in notes:
            # Convert tick to time using the chart parser's method
            time_sec = self.chart_parser.ticks_to_seconds(note.position, chart_file)
            duration_sec = self.chart_parser.ticks_to_seconds(note.length, chart_file) if note.length > 0 else 0.0
            
            # Skip notes beyond max duration
            if max_duration and time_sec > max_duration:
                continue
            
            note_events.append(NoteEvent(
                time=time_sec,
                fret=note.type_value,  # type_value contains the fret number
                duration=duration_sec,
                tick=note.position
            ))
        
        # Sort by time
        note_events.sort(key=lambda x: x.time)
        return note_events
    
    def note_sequence_to_model_targets(self, note_events: List[NoteEvent], 
                                     audio_duration: float,
                                     sequence_length: int = 100) -> np.ndarray:
        """
        Convert note sequence to model training targets.
        
        Args:
            note_events: List of note events
            audio_duration: Total audio duration in seconds
            sequence_length: Number of time steps for model
            
        Returns:
            Model targets array (sequence_length, target_dim)
        """
        # Create time grid
        time_steps = np.linspace(0, audio_duration, sequence_length)
        dt = audio_duration / sequence_length
        
        # Initialize targets
        # Format: [has_note, fret_0, fret_1, fret_2, fret_3, fret_4, fret_open, duration]
        targets = np.zeros((sequence_length, 8))
        
        for i, time_step in enumerate(time_steps):
            # Find notes in this time window
            window_start = time_step - dt/2
            window_end = time_step + dt/2
            
            window_notes = [n for n in note_events 
                          if window_start <= n.time < window_end]
            
            if window_notes:
                # Mark that there's a note
                targets[i, 0] = 1.0
                
                # For multiple notes, take the first one (or could aggregate)
                note = window_notes[0]
                
                # Set fret (one-hot encoding)
                if 0 <= note.fret <= 4:
                    targets[i, 1 + note.fret] = 1.0
                elif note.fret == 7:  # Open string
                    targets[i, 6] = 1.0
                
                # Set duration (normalized)
                targets[i, 7] = min(note.duration / 2.0, 1.0)  # Cap at 2 seconds
        
        return targets
    
    def model_predictions_to_notes(self, predictions: np.ndarray, 
                                 time_steps: np.ndarray,
                                 bpm: float = 120.0) -> List[Tuple[int, int, int]]:
        """
        Convert model predictions back to note events.
        
        Args:
            predictions: Model output (time_steps, 8)
            time_steps: Time steps in seconds
            bpm: Beats per minute
            
        Returns:
            List of (tick, fret, duration_ticks) tuples
        """
        notes = []
        resolution = 192  # Standard Clone Hero resolution
        
        note_threshold = 0.5  # Threshold for "has note"
        fret_threshold = 0.3  # Threshold for fret selection
        
        for i, time_sec in enumerate(time_steps):
            if i >= len(predictions):
                break
                
            pred = predictions[i]
            
            # Check if there should be a note
            if pred[0] > note_threshold:
                # Find which fret(s) are active
                fret_probs = pred[1:7]  # Frets 0-4 + open
                active_frets = []
                
                for fret_idx, prob in enumerate(fret_probs):
                    if prob > fret_threshold:
                        if fret_idx <= 4:
                            active_frets.append(fret_idx)
                        else:  # fret_idx == 5 (open string)
                            active_frets.append(7)
                
                # If no frets above threshold, take the highest
                if not active_frets:
                    best_fret_idx = np.argmax(fret_probs)
                    if best_fret_idx <= 4:
                        active_frets = [best_fret_idx]
                    else:
                        active_frets = [7]
                
                # Convert time to tick
                tick = int((time_sec * bpm * resolution) / 60)
                
                # Convert duration
                duration_sec = pred[7] * 2.0  # Denormalize
                duration_ticks = int((duration_sec * bpm * resolution) / 60) if duration_sec > 0.1 else 0
                
                # Add notes
                for fret in active_frets:
                    notes.append((tick, fret, duration_ticks))
        
        return notes
    
    def save_note_sequence(self, note_events: List[NoteEvent], output_path: Path):
        """Save note sequence to file."""
        with open(output_path, 'wb') as f:
            pickle.dump(note_events, f)
    
    def load_note_sequence(self, input_path: Path) -> List[NoteEvent]:
        """Load note sequence from file."""
        with open(input_path, 'rb') as f:
            return pickle.load(f)


def process_training_charts_to_sequences(training_dir: Path, output_dir: Path):
    """
    Process all training charts to note sequences.
    
    Args:
        training_dir: Directory containing training data folders
        output_dir: Directory to save processed sequences
    """
    processor = NoteSequenceProcessor()
    output_dir.mkdir(parents=True, exist_ok=True)
    
    processed_count = 0
    
    for song_folder in training_dir.iterdir():
        if not song_folder.is_dir():
            continue
        
        # Find chart file
        chart_files = list(song_folder.glob("*.chart"))
        if not chart_files:
            print(f"No chart file found in {song_folder}")
            continue
        
        chart_path = chart_files[0]
        
        try:
            # Convert to note sequence
            note_events = processor.chart_to_note_sequence(chart_path)
            
            if note_events:
                # Save note sequence
                output_path = output_dir / f"{song_folder.name}_note_sequence.pkl"
                processor.save_note_sequence(note_events, output_path)
                print(f"Processed {song_folder.name}: {len(note_events)} notes")
                processed_count += 1
            else:
                print(f"No notes found in {song_folder.name}")
                
        except Exception as e:
            print(f"Error processing {song_folder.name}: {e}")
    
    print(f"\nProcessed {processed_count} charts to note sequences")


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) != 3:
        print("Usage: python note_sequence_processor.py <training_dir> <output_dir>")
        sys.exit(1)
    
    training_dir = Path(sys.argv[1])
    output_dir = Path(sys.argv[2])
    
    process_training_charts_to_sequences(training_dir, output_dir)
