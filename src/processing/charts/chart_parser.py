"""
Clone Hero chart file parser and processor.
"""

import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd

from .chart_data_structures import (
    ChartFile, ChartSongInfo, ChartSyncTrackSection, ChartSyncTrackEvent,
    ChartNotesSection, ChartNoteEvent, NoteCode, SyncTrackCode,
    create_note_event, create_star_power_event
)


class ChartParser:
    """Parser for Clone Hero .chart files using standardized data structures."""
    
    def __init__(self):
        self.difficulty_sections = {
            'ExpertSingle': 'expert',
            'HardSingle': 'hard', 
            'MediumSingle': 'medium',
            'EasySingle': 'easy'
        }
    
    def parse_chart_file(self, chart_path: Union[str, Path]) -> ChartFile:
        """
        Parse a .chart file into a standardized ChartFile structure.
        
        Args:
            chart_path: Path to .chart file
            
        Returns:
            ChartFile object with all parsed data
        """
        chart_path = Path(chart_path)
        if not chart_path.exists():
            raise FileNotFoundError(f"Chart file not found: {chart_path}")
        
        with open(chart_path, 'r', encoding='utf-8', errors='ignore') as f:
            content = f.read()
        
        # Parse song info
        song_info = self._parse_song_info(content)
        
        # Parse sync track
        sync_track = self._parse_sync_track(content)
        
        # Parse notes sections
        expert_single = self._parse_notes_section(content, 'ExpertSingle')
        hard_single = self._parse_notes_section(content, 'HardSingle')
        medium_single = self._parse_notes_section(content, 'MediumSingle')
        easy_single = self._parse_notes_section(content, 'EasySingle')
        
        return ChartFile(
            song_info=song_info,
            sync_track=sync_track,
            expert_single=expert_single,
            hard_single=hard_single,
            medium_single=medium_single,
            easy_single=easy_single
        )
    
    def _parse_song_info(self, content: str) -> ChartSongInfo:
        """Parse [Song] section from chart content."""
        song_match = re.search(r'\[Song\]\s*\{([^}]+)\}', content, re.DOTALL)
        if not song_match:
            return ChartSongInfo()
        
        song_content = song_match.group(1)
        lines = song_content.strip().split('\n')
        
        return ChartSongInfo.from_chart_lines(lines)
    
    def _parse_sync_track(self, content: str) -> ChartSyncTrackSection:
        """Parse [SyncTrack] section from chart content."""
        sync_match = re.search(r'\[SyncTrack\]\s*\{([^}]+)\}', content, re.DOTALL)
        if not sync_match:
            return ChartSyncTrackSection(events=[])
        
        sync_content = sync_match.group(1)
        lines = sync_content.strip().split('\n')
        events = []
        
        for line in lines:
            line = line.strip()
            if not line or line.startswith('[') or line.startswith('{') or line.startswith('}'):
                continue
            
            try:
                event = ChartSyncTrackEvent.from_chart_line(line)
                events.append(event)
            except ValueError:
                continue  # Skip invalid lines
        
        return ChartSyncTrackSection(events=events)
    
    def _parse_notes_section(self, content: str, section_name: str) -> Optional[ChartNotesSection]:
        """Parse notes from a specific difficulty section."""
        section_pattern = '\\[' + section_name + '\\]\\s*\\{([^}]+)\\}'
        section_match = re.search(section_pattern, content, re.DOTALL)
        
        if not section_match:
            return None
        
        section_content = section_match.group(1)
        lines = section_content.strip().split('\n')
        events = []
        
        for line in lines:
            line = line.strip()
            if not line or line.startswith('[') or line.startswith('{') or line.startswith('}'):
                continue
            
            try:
                event = ChartNoteEvent.from_chart_line(line)
                events.append(event)
            except ValueError:
                continue  # Skip invalid lines
        
        return ChartNotesSection(name=section_name, events=events)
    
    def ticks_to_seconds(self, tick: int, chart_file: ChartFile) -> float:
        """
        Convert tick position to time in seconds.
        
        This follows the Clone Hero chart format specification:
        seconds = (60 ÷ (beats / minute) * (Δticks / resolution)) + seconds_bpm
        
        Where:
        - BPM events store BPM with 3 decimal places (e.g., 120000 = 120.000 BPM)
        - Δticks = ticks_target - ticks_bpm
        - Δbeat = Δticks / resolution
        - Δseconds = (seconds / beat) * Δbeat
        - seconds = Δseconds + seconds_bpm
        
        Args:
            tick: Tick position
            chart_file: ChartFile object with sync track data
            
        Returns:
            Time in seconds
        """
        bpm_events = chart_file.sync_track.get_bpm_events()
        resolution = int(chart_file.song_info.metadata.get('resolution', 192))
        offset = float(chart_file.song_info.metadata.get('offset', 0.0))
        
        if not bpm_events:
            # Default BPM if no events
            default_bpm = 120.0
            return (60.0 / default_bpm) * (tick / resolution) + offset
        
        # Start with offset
        time_seconds = offset
        last_tick = 0
        
        # Convert first BPM from BPM*1000 to BPM
        current_bpm = bpm_events[0].value_1 / 1000.0
        
        for event in bpm_events:
            if event.position > tick:
                break
            
            # Add time from last event to this event
            if event.position > last_tick:
                delta_ticks = event.position - last_tick
                # Apply the formula: (60 / BPM) * (Δticks / resolution)
                time_seconds += (60.0 / current_bpm) * (delta_ticks / resolution)
            
            # Update current BPM for next iteration
            current_bpm = event.value_1 / 1000.0
            last_tick = event.position
        
        # Add remaining time from last BPM event to target tick
        if tick > last_tick:
            delta_ticks = tick - last_tick
            time_seconds += (60.0 / current_bpm) * (delta_ticks / resolution)
        
        return time_seconds
    
    def seconds_to_ticks(self, time_seconds: float, chart_file: ChartFile) -> int:
        """
        Convert time in seconds to tick position.
        
        This follows the Clone Hero chart format specification:
        ticks = (Δseconds ÷ (60 ÷ (beats / minute)) * resolution) + ticks_bpm
        
        Where:
        - BPM events store BPM with 3 decimal places (e.g., 120000 = 120.000 BPM)
        - Δseconds = seconds_target - seconds_bpm
        - Δbeat = Δseconds ÷ (seconds / beat)
        - Δticks = Δbeat * resolution
        - ticks = Δticks + ticks_bpm
        
        Args:
            time_seconds: Time in seconds
            chart_file: ChartFile object with sync track data
            
        Returns:
            Tick position
        """
        bpm_events = chart_file.sync_track.get_bpm_events()
        resolution = int(chart_file.song_info.metadata.get('resolution', 192))
        offset = float(chart_file.song_info.metadata.get('offset', 0.0))
        
        if not bpm_events:
            # Default BPM if no events
            default_bpm = 120.0
            delta_seconds = time_seconds - offset
            return int((delta_seconds / (60.0 / default_bpm)) * resolution)
        
        # Start with offset
        current_time = offset
        last_tick = 0
        
        # Convert first BPM from BPM*1000 to BPM
        current_bpm = bpm_events[0].value_1 / 1000.0
        
        for event in bpm_events:
            # Calculate time at this BPM event
            if event.position > last_tick:
                delta_ticks = event.position - last_tick
                delta_time = (60.0 / current_bpm) * (delta_ticks / resolution)
                current_time += delta_time
            
            # Check if target time is before this BPM event
            if current_time >= time_seconds:
                # Target time is in the previous BPM section
                # Calculate how much time we need to go back
                time_to_subtract = current_time - time_seconds
                # Convert time back to ticks
                ticks_to_subtract = int((time_to_subtract / (60.0 / current_bpm)) * resolution)
                return event.position - ticks_to_subtract
            
            # Update current BPM for next iteration
            current_bpm = event.value_1 / 1000.0
            last_tick = event.position
        
        # Target time is after all BPM events
        # Calculate remaining time from last BPM event
        delta_seconds = time_seconds - current_time
        delta_ticks = int((delta_seconds / (60.0 / current_bpm)) * resolution)
        return last_tick + delta_ticks
    
    def notes_to_dataframe(self, notes_section: ChartNotesSection, chart_file: ChartFile) -> pd.DataFrame:
        """
        Convert notes to a pandas DataFrame with timing information.
        
        Args:
            notes_section: ChartNotesSection with note events
            chart_file: ChartFile object with metadata
            
        Returns:
            DataFrame with columns: tick, time_seconds, fret, duration, duration_seconds
        """
        notes = notes_section.get_notes()
        
        if not notes:
            return pd.DataFrame(columns=['tick', 'time_seconds', 'fret', 'duration', 'duration_seconds'])
        
        data = []
        for note in notes:
            time_seconds = self.ticks_to_seconds(note.position, chart_file)
            
            # Calculate duration in seconds
            duration_seconds = 0.0
            if note.length > 0:
                end_tick = note.position + note.length
                end_time = self.ticks_to_seconds(end_tick, chart_file)
                duration_seconds = end_time - time_seconds
            
            data.append({
                'tick': note.position,
                'time_seconds': time_seconds,
                'fret': note.type_value,
                'duration': note.length,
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
        chart_file = self.parser.parse_chart_file(chart_path)
        
        try:
            notes_section = chart_file.get_notes_for_difficulty(difficulty)
        except ValueError:
            # Try to find any available difficulty
            available_difficulties = []
            if chart_file.expert_single:
                available_difficulties.append('expert')
            if chart_file.hard_single:
                available_difficulties.append('hard')
            if chart_file.medium_single:
                available_difficulties.append('medium')
            if chart_file.easy_single:
                available_difficulties.append('easy')
            
            if available_difficulties:
                difficulty = available_difficulties[0]
                print(f"Requested difficulty not found, using '{difficulty}'")
                notes_section = chart_file.get_notes_for_difficulty(difficulty)
            else:
                raise ValueError(f"No notes found in chart file: {chart_path}")
        
        notes_df = self.parser.notes_to_dataframe(notes_section, chart_file)
        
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
