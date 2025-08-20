"""
Clone Hero chart file parser and processor.
"""

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd


@dataclass
class Note:
    """Represents a single note in a chart."""
    tick: int
    fret: int  # 0=green, 1=red, 2=yellow, 3=blue, 4=orange, 7=open
    duration: int = 0  # 0 for tap notes, >0 for sustained notes
    
    def __post_init__(self):
        """Validate note data."""
        if self.fret < 0 or (self.fret > 4 and self.fret != 7):
            raise ValueError(f"Invalid fret number: {self.fret}")


@dataclass
class ChartMetadata:
    """Metadata from chart file."""
    resolution: int = 192  # Ticks per quarter note
    offset: float = 0.0
    bpm_events: List[Tuple[int, float]] = None  # (tick, bpm)
    time_signature_events: List[Tuple[int, int]] = None  # (tick, numerator)
    
    def __post_init__(self):
        if self.bpm_events is None:
            self.bpm_events = []
        if self.time_signature_events is None:
            self.time_signature_events = []


class ChartParser:
    """Parser for Clone Hero .chart files."""
    
    def __init__(self):
        self.difficulty_sections = {
            'ExpertSingle': 'expert',
            'HardSingle': 'hard', 
            'MediumSingle': 'medium',
            'EasySingle': 'easy'
        }
    
    def parse_chart_file(self, chart_path: Union[str, Path]) -> Tuple[ChartMetadata, Dict[str, List[Note]]]:
        """
        Parse a .chart file.
        
        Args:
            chart_path: Path to .chart file
            
        Returns:
            Tuple of (metadata, notes_by_difficulty)
        """
        chart_path = Path(chart_path)
        if not chart_path.exists():
            raise FileNotFoundError(f"Chart file not found: {chart_path}")
        
        with open(chart_path, 'r', encoding='utf-8', errors='ignore') as f:
            content = f.read()
        
        # Parse metadata
        metadata = self._parse_metadata(content)
        
        # Parse notes for each difficulty
        notes_by_difficulty = {}
        for section_name, difficulty in self.difficulty_sections.items():
            notes = self._parse_notes_section(content, section_name)
            if notes:
                notes_by_difficulty[difficulty] = notes
        
        return metadata, notes_by_difficulty
    
    def _parse_metadata(self, content: str) -> ChartMetadata:
        """Parse metadata from chart content."""
        metadata = ChartMetadata()
        
        # Parse [Song] section
        song_match = re.search(r'\[Song\]\s*\{([^}]+)\}', content, re.DOTALL)
        if song_match:
            song_content = song_match.group(1)
            
            # Resolution
            res_match = re.search(r'Resolution\s*=\s*(\d+)', song_content)
            if res_match:
                metadata.resolution = int(res_match.group(1))
            
            # Offset
            offset_match = re.search(r'Offset\s*=\s*([\d.-]+)', song_content)
            if offset_match:
                metadata.offset = float(offset_match.group(1))
        
        # Parse [SyncTrack] section for BPM and time signature events
        sync_match = re.search(r'\[SyncTrack\]\s*\{([^}]+)\}', content, re.DOTALL)
        if sync_match:
            sync_content = sync_match.group(1)
            
            # BPM events (B events)
            bpm_matches = re.findall(r'(\d+)\s*=\s*B\s*(\d+)', sync_content)
            for tick_str, bpm_str in bpm_matches:
                tick = int(tick_str)
                # BPM is stored as microseconds per quarter note
                bpm = 60000000 / int(bpm_str)
                metadata.bpm_events.append((tick, bpm))
            
            # Time signature events (TS events)
            ts_matches = re.findall(r'(\d+)\s*=\s*TS\s*(\d+)', sync_content)
            for tick_str, numerator_str in ts_matches:
                tick = int(tick_str)
                numerator = int(numerator_str)
                metadata.time_signature_events.append((tick, numerator))
        
        return metadata
    
    def _parse_notes_section(self, content: str, section_name: str) -> List[Note]:
        """Parse notes from a specific difficulty section."""
        section_pattern = rf'\[{section_name}\]\s*\{{([^}}]+)\}}'
        section_match = re.search(section_pattern, content, re.DOTALL)
        
        if not section_match:
            return []
        
        section_content = section_match.group(1)
        notes = []
        
        # Parse note events (N events)
        note_matches = re.findall(r'(\d+)\s*=\s*N\s*(\d+)\s*(\d+)', section_content)
        for tick_str, fret_str, duration_str in note_matches:
            tick = int(tick_str)
            fret = int(fret_str)
            duration = int(duration_str)
            
            # Only include guitar frets (0-4 for colored frets, 7 for open)
            if (0 <= fret <= 4) or fret == 7:
                notes.append(Note(tick=tick, fret=fret, duration=duration))
        
        # Sort notes by tick
        notes.sort(key=lambda n: n.tick)
        return notes
    
    def ticks_to_seconds(self, tick: int, metadata: ChartMetadata) -> float:
        """
        Convert tick position to time in seconds.
        
        Args:
            tick: Tick position
            metadata: Chart metadata with BPM events
            
        Returns:
            Time in seconds
        """
        if not metadata.bpm_events:
            # Default BPM if no events
            default_bpm = 120.0
            return (tick / metadata.resolution) * (60.0 / default_bpm) + metadata.offset
        
        # Find the BPM at this tick
        current_bpm = metadata.bpm_events[0][1]  # Start with first BPM
        time_seconds = metadata.offset
        last_tick = 0
        
        for event_tick, bpm in metadata.bpm_events:
            if event_tick > tick:
                break
            
            # Add time from last event to this event
            if event_tick > last_tick:
                tick_duration = event_tick - last_tick
                time_seconds += (tick_duration / metadata.resolution) * (60.0 / current_bpm)
            
            current_bpm = bpm
            last_tick = event_tick
        
        # Add remaining time from last BPM event to target tick
        if tick > last_tick:
            remaining_ticks = tick - last_tick
            time_seconds += (remaining_ticks / metadata.resolution) * (60.0 / current_bpm)
        
        return time_seconds
    
    def notes_to_dataframe(self, notes: List[Note], metadata: ChartMetadata) -> pd.DataFrame:
        """
        Convert notes to a pandas DataFrame with timing information.
        
        Args:
            notes: List of Note objects
            metadata: Chart metadata
            
        Returns:
            DataFrame with columns: tick, time_seconds, fret, duration, duration_seconds
        """
        if not notes:
            return pd.DataFrame(columns=['tick', 'time_seconds', 'fret', 'duration', 'duration_seconds'])
        
        data = []
        for note in notes:
            time_seconds = self.ticks_to_seconds(note.tick, metadata)
            
            # Calculate duration in seconds
            duration_seconds = 0.0
            if note.duration > 0:
                end_tick = note.tick + note.duration
                end_time = self.ticks_to_seconds(end_tick, metadata)
                duration_seconds = end_time - time_seconds
            
            data.append({
                'tick': note.tick,
                'time_seconds': time_seconds,
                'fret': note.fret,
                'duration': note.duration,
                'duration_seconds': duration_seconds
            })
        
        return pd.DataFrame(data)


class ChartFeatureExtractor:
    """Extract features from chart data for training."""
    
    def __init__(self, time_window: float = 0.1):
        """
        Initialize chart feature extractor.
        
        Args:
            time_window: Time window in seconds for feature extraction
        """
        self.time_window = time_window
        self.parser = ChartParser()
    
    def extract_chart_features(self, chart_path: Union[str, Path], 
                             difficulty: str = 'expert',
                             max_time: Optional[float] = None) -> Dict[str, np.ndarray]:
        """
        Extract features from chart file.
        
        Args:
            chart_path: Path to chart file
            difficulty: Difficulty level to extract
            max_time: Maximum time to extract features for (in seconds)
            
        Returns:
            Dictionary of chart features
        """
        # Parse chart
        metadata, notes_by_difficulty = self.parser.parse_chart_file(chart_path)
        
        if difficulty not in notes_by_difficulty:
            # Try to find any available difficulty
            if notes_by_difficulty:
                difficulty = list(notes_by_difficulty.keys())[0]
                print(f"Requested difficulty '{difficulty}' not found, using '{difficulty}'")
            else:
                raise ValueError(f"No notes found in chart file: {chart_path}")
        
        notes = notes_by_difficulty[difficulty]
        notes_df = self.parser.notes_to_dataframe(notes, metadata)
        
        if notes_df.empty:
            raise ValueError(f"No notes found for difficulty '{difficulty}' in {chart_path}")
        
        # Determine time range
        if max_time is None:
            max_time = notes_df['time_seconds'].max() + 1.0
        
        # Create time grid
        time_steps = np.arange(0, max_time, self.time_window)
        n_steps = len(time_steps)
        
        # Initialize feature arrays
        features = {
            'time_steps': time_steps,
            'note_density': np.zeros(n_steps),
            'fret_distribution': np.zeros((n_steps, 6)),  # 5 colored frets + 1 open (index 5 for fret 7)
            'note_velocity': np.zeros(n_steps),  # Notes per second
            'chord_complexity': np.zeros(n_steps),  # Number of simultaneous notes
            'sustained_notes': np.zeros(n_steps),  # Presence of sustained notes
            'fret_transitions': np.zeros(n_steps),  # Fret change complexity
        }
        
        # Extract features for each time window
        for i, time_start in enumerate(time_steps):
            time_end = time_start + self.time_window
            
            # Get notes in this time window
            window_notes = notes_df[
                (notes_df['time_seconds'] >= time_start) & 
                (notes_df['time_seconds'] < time_end)
            ]
            
            if len(window_notes) > 0:
                # Note density (notes per second in this window)
                features['note_density'][i] = len(window_notes) / self.time_window
                
                # Fret distribution (map fret 7 to index 5)
                for fret in range(5):  # Colored frets 0-4
                    fret_count = len(window_notes[window_notes['fret'] == fret])
                    features['fret_distribution'][i, fret] = fret_count / len(window_notes)
                
                # Open string (fret 7 maps to index 5)
                open_count = len(window_notes[window_notes['fret'] == 7])
                features['fret_distribution'][i, 5] = open_count / len(window_notes)
                
                # Note velocity (same as density for now)
                features['note_velocity'][i] = len(window_notes) / self.time_window
                
                # Chord complexity (max simultaneous notes)
                unique_times = window_notes['time_seconds'].unique()
                max_simultaneous = 0
                for time_point in unique_times:
                    simultaneous_count = len(window_notes[
                        np.abs(window_notes['time_seconds'] - time_point) < 0.01
                    ])
                    max_simultaneous = max(max_simultaneous, simultaneous_count)
                features['chord_complexity'][i] = max_simultaneous
                
                # Sustained notes
                sustained_count = len(window_notes[window_notes['duration_seconds'] > 0.1])
                features['sustained_notes'][i] = sustained_count / len(window_notes)
                
                # Fret transitions (standard deviation of fret positions)
                if len(window_notes) > 1:
                    features['fret_transitions'][i] = window_notes['fret'].std()
        
        return features
    
    def save_chart_features(self, features: Dict[str, np.ndarray], 
                           output_path: Union[str, Path]) -> None:
        """Save chart features to file."""
        import pickle
        
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_path, 'wb') as f:
            pickle.dump(features, f)
    
    def load_chart_features(self, features_path: Union[str, Path]) -> Dict[str, np.ndarray]:
        """Load chart features from file."""
        import pickle
        
        with open(features_path, 'rb') as f:
            return pickle.load(f)


def process_training_charts(data_dir: Union[str, Path]) -> None:
    """
    Process all chart files in training data directory.
    
    Args:
        data_dir: Path to training data directory
    """
    data_dir = Path(data_dir)
    extractor = ChartFeatureExtractor()
    
    # Find all chart files
    chart_files = list(data_dir.rglob("*.chart"))
    
    if not chart_files:
        print(f"No chart files found in {data_dir}")
        return
    
    print(f"Found {len(chart_files)} chart files to process")
    
    for chart_file in chart_files:
        print(f"\nProcessing: {chart_file}")
        
        # Create output path for chart features
        features_path = chart_file.parent / f"{chart_file.stem}_chart_features.pkl"
        
        # Skip if features already exist
        if features_path.exists():
            print(f"Chart features already exist: {features_path}")
            continue
        
        try:
            # Extract chart features
            features = extractor.extract_chart_features(chart_file)
            
            # Save features
            extractor.save_chart_features(features, features_path)
            print(f"Saved chart features: {features_path}")
            
        except Exception as e:
            print(f"Error processing {chart_file}: {e}")


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) != 2:
        print("Usage: python chart_parser.py <data_directory>")
        sys.exit(1)
    
    data_directory = sys.argv[1]
    process_training_charts(data_directory)
