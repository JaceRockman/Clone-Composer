"""
Clone Hero Chart Parser

This module provides functionality to parse and understand Clone Hero chart files.
It can read .chart files and extract note data, timing information, and metadata.
"""

import re
from typing import Dict, List, Tuple, Optional, Any
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Note:
    """Represents a single note in a Clone Hero chart."""
    tick: int
    fret: int
    sustain: int = 0
    
    def __str__(self) -> str:
        return f"{self.tick} = N {self.fret} {self.sustain}"


@dataclass
class ChartSection:
    """Represents a section marker in the chart."""
    tick: int
    name: str
    
    def __str__(self) -> str:
        return f'{self.tick} = E "section {self.name}"'


@dataclass
class TempoChange:
    """Represents a tempo change in the chart."""
    tick: int
    bpm: float
    
    def __str__(self) -> str:
        return f"{self.tick} = B {int(self.bpm)}"


@dataclass
class TimeSignature:
    """Represents a time signature change in the chart."""
    tick: int
    numerator: int
    denominator: int
    
    def __str__(self) -> str:
        return f"{self.tick} = TS {self.denominator}"


@dataclass
class ChartMetadata:
    """Metadata for a Clone Hero chart."""
    name: str
    artist: str
    charter: str
    offset: int = 0
    resolution: int = 192
    player2: str = "bass"
    difficulty: int = 0
    preview_start: int = 0
    preview_end: int = 0
    genre: str = "rock"
    media_type: str = "cd"
    music_stream: str = "guitar.ogg"


class ChartParser:
    """Parser for Clone Hero chart files."""
    
    def __init__(self):
        self.metadata: Optional[ChartMetadata] = None
        self.tempo_changes: List[TempoChange] = []
        self.time_signatures: List[TimeSignature] = []
        self.sections: List[ChartSection] = []
        self.notes: Dict[str, List[Note]] = {}
        
    def parse_file(self, file_path: str) -> Dict[str, Any]:
        """Parse a Clone Hero chart file."""
        with open(file_path, 'r', encoding='utf-8') as f:
            content = f.read()
        
        return self.parse_content(content)
    
    def parse_content(self, content: str) -> Dict[str, Any]:
        """Parse chart content from a string."""
        # Reset state
        self.metadata = None
        self.tempo_changes = []
        self.time_signatures = []
        self.sections = []
        self.notes = {}
        
        # Split content into sections
        sections = self._split_sections(content)
        
        # Parse each section
        for section_name, section_content in sections.items():
            if section_name == "Song":
                self.metadata = self._parse_song_section(section_content)
            elif section_name == "SyncTrack":
                self._parse_sync_track(section_content)
            elif section_name == "Events":
                self._parse_events_section(section_content)
            elif section_name.endswith("Single") or section_name.endswith("Double"):
                self._parse_note_track(section_name, section_content)
        
        return self._get_parsed_data()
    
    def _split_sections(self, content: str) -> Dict[str, str]:
        """Split chart content into sections."""
        sections = {}
        current_section = None
        current_content = []
        
        for line in content.split('\n'):
            line = line.strip()
            if not line:
                continue
                
            # Check for section header
            if line.startswith('[') and line.endswith(']'):
                if current_section:
                    sections[current_section] = '\n'.join(current_content)
                current_section = line[1:-1]  # Remove brackets
                current_content = []
            elif current_section:
                current_content.append(line)
        
        # Add the last section
        if current_section and current_content:
            sections[current_section] = '\n'.join(current_content)
        
        return sections
    
    def _parse_song_section(self, content: str) -> ChartMetadata:
        """Parse the [Song] section."""
        metadata = {}
        
        for line in content.split('\n'):
            if '=' in line:
                key, value = line.split('=', 1)
                key = key.strip()
                value = value.strip().strip('"')
                metadata[key.lower()] = value
        
        return ChartMetadata(
            name=metadata.get('name', 'Unknown'),
            artist=metadata.get('artist', 'Unknown'),
            charter=metadata.get('charter', 'Unknown'),
            offset=int(metadata.get('offset', 0)),
            resolution=int(metadata.get('resolution', 192)),
            player2=metadata.get('player2', 'bass'),
            difficulty=int(metadata.get('difficulty', 0)),
            preview_start=int(metadata.get('previewstart', 0)),
            preview_end=int(metadata.get('previewend', 0)),
            genre=metadata.get('genre', 'rock'),
            media_type=metadata.get('mediatype', 'cd'),
            music_stream=metadata.get('musicstream', 'guitar.ogg')
        )
    
    def _parse_sync_track(self, content: str):
        """Parse the [SyncTrack] section."""
        for line in content.split('\n'):
            if '=' in line:
                parts = line.split('=', 1)
                tick = int(parts[0].strip())
                event = parts[1].strip()
                
                if event.startswith('B '):
                    bpm = float(event[2:])
                    self.tempo_changes.append(TempoChange(tick, bpm))
                elif event.startswith('TS '):
                    denominator = int(event[3:])
                    # Default numerator is 4
                    self.time_signatures.append(TimeSignature(tick, 4, denominator))
    
    def _parse_events_section(self, content: str):
        """Parse the [Events] section."""
        for line in content.split('\n'):
            if '=' in line:
                parts = line.split('=', 1)
                tick = int(parts[0].strip())
                event = parts[1].strip()
                
                # Parse section events
                if event.startswith('E "section '):
                    section_name = event[11:-1]  # Remove 'E "section ' and '"'
                    self.sections.append(ChartSection(tick, section_name))
    
    def _parse_note_track(self, track_name: str, content: str):
        """Parse a note track section (e.g., [ExpertSingle])."""
        notes = []
        
        for line in content.split('\n'):
            if '=' in line:
                parts = line.split('=', 1)
                tick = int(parts[0].strip())
                note_data = parts[1].strip()
                
                if note_data.startswith('N '):
                    # Parse note: "N fret sustain"
                    note_parts = note_data[2:].split()
                    fret = int(note_parts[0])
                    sustain = int(note_parts[1]) if len(note_parts) > 1 else 0
                    notes.append(Note(tick, fret, sustain))
        
        self.notes[track_name] = notes
    
    def _get_parsed_data(self) -> Dict[str, Any]:
        """Get all parsed data as a dictionary."""
        return {
            'metadata': self.metadata,
            'tempo_changes': self.tempo_changes,
            'time_signatures': self.time_signatures,
            'sections': self.sections,
            'notes': self.notes
        }
    
    def get_note_density(self, track_name: str = "ExpertSingle") -> float:
        """Calculate note density (notes per second) for a track."""
        if track_name not in self.notes:
            return 0.0
        
        notes = self.notes[track_name]
        if not notes:
            return 0.0
        
        # Find the last note
        last_tick = max(note.tick for note in notes)
        
        # Convert ticks to seconds (approximate)
        # Assuming 192 ticks per beat and 120 BPM average
        ticks_per_second = 192 * 120 / 60
        duration_seconds = last_tick / ticks_per_second
        
        return len(notes) / duration_seconds if duration_seconds > 0 else 0.0
    
    def get_difficulty_metrics(self, track_name: str = "ExpertSingle") -> Dict[str, float]:
        """Calculate difficulty metrics for a track."""
        if track_name not in self.notes:
            return {}
        
        notes = self.notes[track_name]
        if not notes:
            return {}
        
        # Calculate various metrics
        total_notes = len(notes)
        chord_notes = sum(1 for note in notes if note.sustain > 0)
        open_notes = sum(1 for note in notes if note.fret == 0)
        
        # Calculate average sustain length
        avg_sustain = sum(note.sustain for note in notes) / total_notes if total_notes > 0 else 0
        
        # Calculate note spacing (average ticks between notes)
        if len(notes) > 1:
            sorted_notes = sorted(notes, key=lambda x: x.tick)
            spacings = [sorted_notes[i+1].tick - sorted_notes[i].tick 
                       for i in range(len(sorted_notes)-1)]
            avg_spacing = sum(spacings) / len(spacings)
        else:
            avg_spacing = 0
        
        return {
            'total_notes': total_notes,
            'chord_percentage': chord_notes / total_notes if total_notes > 0 else 0,
            'open_note_percentage': open_notes / total_notes if total_notes > 0 else 0,
            'average_sustain': avg_sustain,
            'average_spacing': avg_spacing,
            'note_density': self.get_note_density(track_name)
        }


def parse_chart_file(file_path: str) -> Dict[str, Any]:
    """Convenience function to parse a chart file."""
    parser = ChartParser()
    return parser.parse_file(file_path)


if __name__ == "__main__":
    # Example usage
    parser = ChartParser()
    data = parser.parse_file("sample_chart.chart")
    
    print("Chart Metadata:")
    print(f"Name: {data['metadata'].name}")
    print(f"Artist: {data['metadata'].artist}")
    print(f"Charter: {data['metadata'].charter}")
    
    print(f"\nDifficulty Metrics:")
    metrics = parser.get_difficulty_metrics("ExpertSingle")
    for key, value in metrics.items():
        print(f"{key}: {value:.2f}")