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


class ChartFeatureExtractor:
    """Feature extractor for Clone Hero .chart files using standardized data structures."""
    
    def __init__(self):
        self.difficulty_sections = {
            'ExpertSingle': 'expert',
            'HardSingle': 'hard', 
            'MediumSingle': 'medium',
            'EasySingle': 'easy'
        }
    
    def extract_all_features(self, chart_file: ChartFile) -> Dict[str, np.ndarray]:
        """
        Extract all features from a chart file.
        
        Args:
            chart_file: ChartFile object with all parsed data
            
        Returns:
            ChartFile object with all parsed data
        """
        chart_path = Path(chart_path)
        if not chart_path.exists():
            raise FileNotFoundError(f"Chart file not found: {chart_path}")
        
        with open(chart_path, 'r', encoding='utf-8', errors='ignore') as f:
            content = f.read()
        
        # Parse song info
        song_info = self._extract_song_info(content)
        
        # Parse sync track
        sync_track = self._extract_sync_track(content)
        
        # Parse notes sections
        expert_single = self._extract_notes_section(content, 'ExpertSingle')
        hard_single = self._extract_notes_section(content, 'HardSingle')
        medium_single = self._extract_notes_section(content, 'MediumSingle')
        easy_single = self._extract_notes_section(content, 'EasySingle')
        
        return ChartFile(
            song_info=song_info,
            sync_track=sync_track,
            expert_single=expert_single,
            hard_single=hard_single,
            medium_single=medium_single,
            easy_single=easy_single
        )
    
    def _extract_song_info(self, content: str) -> ChartSongInfo:
        """Parse [Song] section from chart content."""
        song_match = re.search(r'\[Song\]\s*\{([^}]+)\}', content, re.DOTALL)
        if not song_match:
            return ChartSongInfo()
        
        song_content = song_match.group(1)
        lines = song_content.strip().split('\n')
        
        return ChartSongInfo.from_chart_lines(lines)
    
    def _extract_sync_track(self, content: str) -> ChartSyncTrackSection:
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
    
    def _extract_notes_section(self, content: str, section_name: str) -> Optional[ChartNotesSection]:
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