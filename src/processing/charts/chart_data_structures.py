#!/usr/bin/env python3
"""
Chart Data Structures for Clone Composer

This module defines the standardized data structures for Clone Hero chart data
that will be used throughout the pipeline. These structures ensure consistency
and make the pipeline more robust.
"""

from dataclasses import dataclass, field
from typing import List, Dict, Optional, Union
from enum import Enum


class NoteCode(Enum):
    """Track codes for Clone Hero chart events."""
    NOTE = "N"
    STAR_POWER = "S"
    EVENT = "E"

class SyncTrackCode(Enum):
    """Sync track codes for Clone Hero chart events."""
    BPM = "B"
    TIME_SIGNATURE = "TS"

class NoteType(Enum):
    """Note types for Clone Hero charts."""
    # Regular notes (fret buttons)
    BLUE = 0
    GREEN = 1
    RED = 2
    YELLOW = 3
    ORANGE = 4
    OPEN = 7  # Open string
    
    # Special note types
    FORCED = 5      # Forced note (must be hit)
    TAP = 6         # Tap note (no strum required)
    
    # Star Power
    STAR_POWER = 8  # Star Power activation

@dataclass
class ChartSongInfo:
    """Song info section of a Clone Hero chart file."""
    metadata: Dict[str, str] = field(default_factory=lambda: {
        "name": "",
        "artist": "",
        "charter": "",
        "album": "",
        "year": "",
        "genre": "",
        "resolution": "",
        "difficulty": "",
        "musicStream": ""
    })

    def to_chart_line(self) -> str:
        """Convert to Clone Hero chart file line format."""
        lines = []

        # Add non-empty fields only
        for key, value in self.metadata.items():
            if value:  # Only include non-empty values
                lines.append(f"  {key} = {value}")

        return "\n".join(lines)

    @classmethod
    def from_chart_line(cls, line: str) -> Dict[str, str]:
        """Parse a single chart line and return field name and value."""
        # Parse line like "  Name = The Final Countdown"
        parts = line.strip().split('=')
        if len(parts) != 2:
            raise ValueError(f"Invalid chart line format: {line}")

        key = parts[0].strip()
        value = parts[1].strip()

        return {key: value}
    
    @classmethod
    def from_chart_lines(cls, lines: List[str]) -> 'ChartSongInfo':
        """Create ChartSongInfo from multiple chart file lines."""
        metadata = {}
        
        for line in lines:
            line = line.strip()
            if not line or line.startswith('[') or line.startswith('{') or line.startswith('}'):
                continue
                
            try:
                field_dict = cls.from_chart_line(line)
                metadata.update(field_dict)
            except ValueError:
                continue  # Skip invalid lines
        
        return cls(metadata=metadata)
    
    def update_from_line(self, line: str) -> None:
        """Update metadata from a single chart line."""
        field_dict = self.from_chart_line(line)
        self.metadata.update(field_dict)

@dataclass
class ChartNoteEvent:
    """
    Standardized chart event structure.
    
    This represents any event in a Clone Hero chart file with consistent
    positioning and timing information.
    """
    position: int           # Position in ticks
    track_code: NoteCode   # N (note), S (star power), E (event)
    type_value: int         # Specific type based on track_code
    length: int             # Length in ticks (0 for instant events)
    
    def __post_init__(self):
        """Validate the event data."""
        if self.position < 0:
            raise ValueError(f"Position cannot be negative: {self.position}")
        if self.length < 0:
            raise ValueError(f"Length cannot be negative: {self.length}")
        
        # Validate type_value based on track_code
        if self.track_code == NoteCode.NOTE:
            if self.type_value not in range(128):
                raise ValueError(f"Invalid note type: {self.type_value}")
        elif self.track_code == NoteCode.STAR_POWER:
            if self.type_value != 2:  # Star Power is always type 2
                raise ValueError(f"Star Power must have type 2, got: {self.type_value}")
    
    @property
    def is_note(self) -> bool:
        """Check if this is a note event."""
        return self.track_code == NoteCode.NOTE
    
    @property
    def is_star_power(self) -> bool:
        """Check if this is a star power event."""
        return self.track_code == NoteCode.STAR_POWER
    
    @property
    def is_hold_note(self) -> bool:
        """Check if this is a hold note (note with length > 0)."""
        return self.is_note and self.length > 0
    
    @property
    def is_tap_note(self) -> bool:
        """Check if this is a tap note."""
        return self.is_note and self.type_value == 6
    
    @property
    def is_forced_note(self) -> bool:
        """Check if this is a forced note."""
        return self.is_note and self.type_value == 5
    
    @property
    def fret_color(self) -> Optional[str]:
        """Get the fret color name for note events."""
        if not self.is_note:
            return None
        
        color_map = {
            0: "Green",
            1: "Red", 
            2: "Yellow",
            3: "Blue",
            4: "Orange",
            7: "Open"
        }
        return color_map.get(self.type_value, f"Unknown({self.type_value})")
    
    def to_chart_line(self) -> str:
        """Convert to Clone Hero chart file line format."""
        return f"  {self.position} = {self.track_code.value} {self.type_value} {self.length}"
    
    @classmethod
    def from_chart_line(cls, line: str) -> 'ChartNoteEvent':
        """Create ChartNoteEvent from a chart file line."""
        # Parse line like "  192 = N 1 154"
        parts = line.strip().split('=')
        if len(parts) != 2:
            raise ValueError(f"Invalid chart line format: {line}")
        
        position = int(parts[0].strip())
        event_part = parts[1].strip()
        event_parts = event_part.split()
        
        if len(event_parts) != 3:
            raise ValueError(f"Invalid event format: {event_part}")
        
        track_code_str = event_parts[0]
        type_value = int(event_parts[1])
        length = int(event_parts[2])
        
        # Convert track code string to enum using reverse lookup
        try:
            track_code = NoteCode(track_code_str)
        except ValueError:
            raise ValueError(f"Unknown track code: {track_code_str}")
        
        return cls(
            position=position,
            track_code=track_code,
            type_value=type_value,
            length=length
        )


@dataclass
class ChartNotesSection:
    """A notes section of a Clone Hero chart file."""
    name: str
    events: List[ChartNoteEvent] = field(default_factory=list)
    
    def add_event(self, event: ChartNoteEvent):
        """Add an event to this section."""
        self.events.append(event)
        # Keep events sorted by position
        self.events.sort(key=lambda e: e.position)
    
    def get_notes(self) -> List[ChartNoteEvent]:
        """Get only note events from this section."""
        return [event for event in self.events if event.is_note]
    
    def get_star_power_events(self) -> List[ChartNoteEvent]:
        """Get only star power events from this section."""
        return [event for event in self.events if event.is_star_power]
    
    def to_chart_text(self) -> str:
        """Convert section to chart file text format."""
        lines = [f"[{self.name}]"]
        lines.append("{")
        
        for event in self.events:
            lines.append(event.to_chart_line())
        
        lines.append("}")
        return "\n".join(lines)

@dataclass
class ChartSyncTrackEvent:
    """A sync track event of a Clone Hero chart file."""
    position: int
    track_code: SyncTrackCode
    value_1: int
    value_2: int

    def __post_init__(self):
        """Validate the event data."""
        if self.position < 0:
            raise ValueError(f"Position cannot be negative: {self.position}")
        if self.value_1 < 0:
            raise ValueError(f"Value 1 cannot be negative: {self.value_1}")
        if self.value_2 < 0:
            raise ValueError(f"Value 2 cannot be negative: {self.value_2}")
        
        # Validate type_value based on track_code
        if self.track_code == SyncTrackCode.BPM:
            if not isinstance(self.value_1, int):
                raise ValueError(f"Invalid BPM value: {self.value_1}")
        elif self.track_code == SyncTrackCode.TIME_SIGNATURE:
            if not isinstance(self.value_1, int):
                raise ValueError(f"Invalid time signature value: {self.value_1}")
            if not isinstance(self.value_2, int):
                raise ValueError(f"Invalid time signature value: {self.value_2}")

    @property
    def is_bpm(self) -> bool:
        """Check if this is a BPM event."""
        return self.track_code == SyncTrackCode.BPM
    
    @property
    def is_time_signature(self) -> bool:
        """Check if this is a time signature event."""
        return self.track_code == SyncTrackCode.TIME_SIGNATURE

    def to_chart_line(self) -> str:
        """Convert to Clone Hero chart file line format."""
        return f"  {self.position} = {self.track_code.value} {self.value_1} {self.value_2}"

    @classmethod
    def from_chart_line(cls, line: str) -> 'ChartSyncTrackEvent':
        """Create ChartSyncTrackEvent from a chart file line."""
        # Parse line like "  192 = B 120000" or "  960 = TS 4 4"
        parts = line.strip().split('=')
        if len(parts) != 2:
            raise ValueError(f"Invalid chart line format: {line}")
        
        position = int(parts[0].strip())
        event_part = parts[1].strip()
        event_parts = event_part.split()
        
        if len(event_parts) < 2:
            raise ValueError(f"Invalid event format: {event_part}")
        
        track_code_str = event_parts[0]
        value_1 = int(event_parts[1])
        
        # Handle optional value_2 (default to 0 if not present)
        value_2 = int(event_parts[2]) if len(event_parts) > 2 else 0
        
        # Convert track code string to enum using reverse lookup
        try:
            track_code = SyncTrackCode(track_code_str)
        except ValueError:
            raise ValueError(f"Unknown track code: {track_code_str}")
        
        return cls(
            position=position,
            track_code=track_code,
            value_1=value_1,
            value_2=value_2
        )


@dataclass
class ChartSyncTrackSection:
    """A sync track section of a Clone Hero chart file."""
    events: List[ChartSyncTrackEvent] = field(default_factory=list)
    
    def add_event(self, event: ChartSyncTrackEvent):
        """Add an event to this section."""
        self.events.append(event)
        # Keep events sorted by position
        self.events.sort(key=lambda e: e.position)
    
    def get_bpm_events(self) -> List[ChartSyncTrackEvent]:
        """Get only BPM events from this section."""
        return [event for event in self.events if event.is_bpm]
    
    def get_time_signature_events(self) -> List[ChartSyncTrackEvent]:
        """Get only time signature events from this section."""
        return [event for event in self.events if event.is_time_signature]

    def to_chart_text(self) -> str:
        """Convert section to chart file text format."""
        lines = [f"[SyncTrack]"]
        lines.append("{")
        
        for event in self.events:
            lines.append(event.to_chart_line())
        
        lines.append("}")
        return "\n".join(lines)

@dataclass
class ChartFile:
    """Complete Clone Hero chart file structure."""
    song_info: ChartSongInfo  # [Song] section metadata
    sync_track: ChartSyncTrackSection   # [SyncTrack] section
    expert_single: ChartNotesSection  # [ExpertSingle] section
    hard_single: Optional[ChartNotesSection] = None
    medium_single: Optional[ChartNotesSection] = None
    easy_single: Optional[ChartNotesSection] = None
    
    def get_notes_for_difficulty(self, difficulty: str) -> ChartNotesSection:
        """Get notes for a specific difficulty."""
        difficulty_map = {
            'expert': self.expert_single,
            'hard': self.hard_single,
            'medium': self.medium_single,
            'easy': self.easy_single
        }
        
        section = difficulty_map.get(difficulty.lower())
        if section is None:
            raise ValueError(f"No notes section found for difficulty: {difficulty}")
        
        return section
    
    def to_chart_text(self) -> str:
        """Convert entire chart to file format."""
        lines = []
        
        # Song info
        lines.append("[Song]")
        lines.append("{")
        for key, value in self.song_info.items():
            lines.append(f"  {key} = {value}")
        lines.append("}")
        lines.append("")
        
        # Sync track
        lines.append(self.sync_track.to_chart_text())
        lines.append("")
        
        # Difficulty sections
        for difficulty, section in [
            ('ExpertSingle', self.expert_single),
            ('HardSingle', self.hard_single),
            ('MediumSingle', self.medium_single),
            ('EasySingle', self.easy_single)
        ]:
            if section is not None:
                lines.append(section.to_chart_text())
                lines.append("")
        
        return "\n".join(lines)


# Utility functions for working with chart data
def create_note_event(position: int, fret: int, length: int = 0) -> ChartNoteEvent:
    """Create a note event with the given parameters."""
    return ChartNoteEvent(
        position=position,
        track_code=NoteCode.NOTE,
        type_value=fret,
        length=length
    )


def create_star_power_event(position: int, length: int) -> ChartNoteEvent:
    """Create a star power event."""
    return ChartNoteEvent(
        position=position,
        track_code=NoteCode.STAR_POWER,
        type_value=2,  # Star Power is always type 2
        length=length
    )


def validate_chart_events(events: List[ChartNoteEvent]) -> List[str]:
    """Validate a list of chart events and return any errors."""
    errors = []
    
    for i, event in enumerate(events):
        try:
            # This will raise ValueError if invalid
            event.__post_init__()
        except ValueError as e:
            errors.append(f"Event {i}: {e}")
    
    return errors