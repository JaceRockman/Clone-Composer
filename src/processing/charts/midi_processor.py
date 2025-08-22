"""
MIDI file processor for training data.
"""

import mido
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
import pickle

from .chart_feature_extractor import Note


@dataclass
class MidiNote:
    """Represents a note from MIDI file."""
    start_time: float  # Time in seconds
    end_time: float    # End time in seconds
    note: int         # MIDI note number (0-127)
    velocity: int     # Note velocity (0-127)
    channel: int      # MIDI channel
    
    @property
    def duration(self) -> float:
        """Note duration in seconds."""
        return self.end_time - self.start_time


class MidiProcessor:
    """Process MIDI files for training data."""
    
    def __init__(self, ticks_per_beat: int = 480):
        """
        Initialize MIDI processor.
        
        Args:
            ticks_per_beat: MIDI ticks per quarter note (default 480)
        """
        self.ticks_per_beat = ticks_per_beat
    
    def midi_to_notes(self, midi_path: Path) -> List[MidiNote]:
        """
        Convert MIDI file to list of notes.
        
        Args:
            midi_path: Path to MIDI file
            
        Returns:
            List of MidiNote objects
        """
        if not midi_path.exists():
            raise FileNotFoundError(f"MIDI file not found: {midi_path}")
        
        midi_file = mido.MidiFile(midi_path)
        notes = []
        
        # Track timing
        current_time = 0.0
        tempo = 500000  # Default tempo (microseconds per quarter note)
        
        # Track active notes
        active_notes = {}  # note_number -> (start_time, velocity, channel)
        
        for track in midi_file.tracks:
            for msg in track:
                # Update time
                delta_time = msg.time / self.ticks_per_beat
                current_time += delta_time * (tempo / 1000000.0)
                
                if msg.type == 'set_tempo':
                    tempo = msg.tempo
                elif msg.type == 'note_on' and msg.velocity > 0:
                    # Note start
                    active_notes[msg.note] = (current_time, msg.velocity, msg.channel)
                elif msg.type == 'note_off' or (msg.type == 'note_on' and msg.velocity == 0):
                    # Note end
                    if msg.note in active_notes:
                        start_time, velocity, channel = active_notes[msg.note]
                        note = MidiNote(
                            start_time=start_time,
                            end_time=current_time,
                            note=msg.note,
                            velocity=velocity,
                            channel=channel
                        )
                        notes.append(note)
                        del active_notes[msg.note]
        
        # Sort notes by start time
        notes.sort(key=lambda x: x.start_time)
        return notes
    
    def midi_notes_to_chart_notes(self, midi_notes: List[MidiNote], 
                                 resolution: int = 192) -> List[Note]:
        """
        Convert MIDI notes to Clone Hero chart notes.
        
        Args:
            midi_notes: List of MidiNote objects
            resolution: Chart resolution (ticks per quarter note)
            
        Returns:
            List of chart Note objects
        """
        chart_notes = []
        
        for midi_note in midi_notes:
            # Convert time to ticks
            start_tick = int(midi_note.start_time * resolution / 0.25)  # Assuming 120 BPM
            duration_ticks = int(midi_note.duration * resolution / 0.25)
            
            # Convert MIDI note to guitar fret
            fret = self._midi_note_to_fret(midi_note.note)
            
            if fret is not None:
                chart_note = Note(
                    tick=start_tick,
                    fret=fret,
                    duration=duration_ticks
                )
                chart_notes.append(chart_note)
        
        # Sort by tick
        chart_notes.sort(key=lambda x: x.tick)
        return chart_notes
    
    def _midi_note_to_fret(self, midi_note: int) -> Optional[int]:
        """
        Convert MIDI note number to guitar fret.
        
        Args:
            midi_note: MIDI note number (0-127)
            
        Returns:
            Guitar fret (0-4 for colors, 7 for open, None if out of range)
        """
        # Guitar tuning: E2 (40) to E6 (88)
        if 40 <= midi_note <= 88:
            # Map to 5-fret guitar range
            # This is a simplified mapping - you might want to improve this
            relative_note = midi_note - 40
            fret = relative_note % 5
            return fret
        
        return None
    
    def get_song_metadata(self, song_ini_path: Path) -> Dict[str, str]:
        """
        Extract metadata from song.ini file.
        
        Args:
            song_ini_path: Path to song.ini file
            
        Returns:
            Dictionary of metadata
        """
        metadata = {}
        
        if not song_ini_path.exists():
            return metadata
        
        with open(song_ini_path, 'r', encoding='utf-8', errors='ignore') as f:
            for line in f:
                line = line.strip()
                if '=' in line:
                    key, value = line.split('=', 1)
                    key = key.strip()
                    value = value.strip()
                    metadata[key] = value
        
        return metadata


class TrainingDataProcessor:
    """Process training data in the new format."""
    
    def __init__(self):
        """Initialize training data processor."""
        self.midi_processor = MidiProcessor()
        self.feature_extractor = None  # Will be imported when needed
    
    def process_training_song(self, song_dir: Path, use_demucs: bool = False) -> Dict:
        """
        Process a single training song.
        
        Args:
            song_dir: Path to song directory
            use_demucs: Whether to use Demucs for source separation
            
        Returns:
            Dictionary with processed data
        """
        # Find files
        guitar_path = song_dir / "guitar.ogg"
        midi_path = song_dir / "notes.mid"
        song_ini_path = song_dir / "song.ini"
        
        # Check for full song files (for Demucs processing)
        song_path = song_dir / "song.ogg"
        song_mp3 = song_dir / "song.mp3"
        
        # Determine audio source
        if guitar_path.exists():
            # Use existing guitar track
            audio_source_path = guitar_path
            used_demucs = False
        elif use_demucs and (song_path.exists() or song_mp3.exists()):
            # Use Demucs to extract guitar
            if song_path.exists():
                full_song_path = song_path
            else:
                full_song_path = song_mp3
            
            # Lazy import to avoid circular imports
            if not hasattr(self, 'separator'):
                from ..audio_processing.demucs_separator import DemucsGuitarSeparator
                self.separator = DemucsGuitarSeparator()
            
            print(f"  Separating guitar from: {full_song_path.name}")
            audio_source_path = self.separator.separate_audio(full_song_path, song_dir)
            used_demucs = True
        else:
            raise FileNotFoundError(f"No suitable audio file found in {song_dir}")
        
        if not midi_path.exists():
            raise FileNotFoundError(f"MIDI file not found: {midi_path}")
        
        # Extract metadata
        metadata = self.midi_processor.get_song_metadata(song_ini_path)
        
        # Process MIDI notes
        midi_notes = self.midi_processor.midi_to_notes(midi_path)
        chart_notes = self.midi_processor.midi_notes_to_chart_notes(midi_notes)
        
        # Extract audio features (lazy import to avoid circular imports)
        if self.feature_extractor is None:
            from ..audio_processing.feature_extractor import AudioFeatureExtractor
            self.feature_extractor = AudioFeatureExtractor()
        
        audio_features = self.feature_extractor.extract_all_features(audio_source_path)
        
        return {
            'song_name': metadata.get('name', song_dir.name),
            'artist': metadata.get('artist', 'Unknown'),
            'metadata': metadata,
            'midi_notes': midi_notes,
            'chart_notes': chart_notes,
            'audio_features': audio_features,
            'guitar_path': audio_source_path,
            'midi_path': midi_path,
            'used_demucs': used_demucs
        }
    
    def process_training_directory(self, training_dir: Path, 
                                 output_dir: Path,
                                 max_songs: Optional[int] = None,
                                 use_demucs: bool = False) -> List[Dict]:
        """
        Process all songs in training directory.
        
        Args:
            training_dir: Path to training data directory
            output_dir: Path to save processed data
            max_songs: Maximum number of songs to process (None for all)
            use_demucs: Whether to use Demucs for source separation
            
        Returns:
            List of processed song data
        """
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Find all song directories
        song_dirs = [d for d in training_dir.iterdir() if d.is_dir()]
        
        if max_songs:
            song_dirs = song_dirs[:max_songs]
        
        processed_songs = []
        
        for i, song_dir in enumerate(song_dirs):
            try:
                print(f"Processing {i+1}/{len(song_dirs)}: {song_dir.name}")
                
                # Process song
                song_data = self.process_training_song(song_dir, use_demucs=use_demucs)
                
                # Save processed data
                output_path = output_dir / f"{song_dir.name}_processed.pkl"
                with open(output_path, 'wb') as f:
                    pickle.dump(song_data, f)
                
                processed_songs.append(song_data)
                print(f"✓ Processed: {song_dir.name} ({len(song_data['chart_notes'])} notes)")
                if song_data.get('used_demucs', False):
                    print(f"  Used Demucs separation")
                
            except Exception as e:
                print(f"✗ Failed to process {song_dir.name}: {e}")
        
        print(f"\nProcessed {len(processed_songs)} songs successfully")
        return processed_songs


def process_training_data(training_dir: Path, output_dir: Path, max_songs: Optional[int] = None, use_demucs: bool = False):
    """
    Convenience function to process training data.
    
    Args:
        training_dir: Path to training data directory
        output_dir: Path to save processed data
        max_songs: Maximum number of songs to process
        use_demucs: Whether to use Demucs for source separation
    """
    processor = TrainingDataProcessor()
    return processor.process_training_directory(training_dir, output_dir, max_songs, use_demucs)


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) != 3:
        print("Usage: python midi_processor.py <training_dir> <output_dir>")
        sys.exit(1)
    
    training_dir = Path(sys.argv[1])
    output_dir = Path(sys.argv[2])
    
    process_training_data(training_dir, output_dir)
