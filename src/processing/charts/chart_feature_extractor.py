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
    
    def extract_all_features(self, chart_path: Union[str, Path]) -> ChartFile:
        """
        Extract all features from a chart file.
        
        Args:
            chart_path: Path to the chart file
            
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