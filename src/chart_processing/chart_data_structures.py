#!/usr/bin/env python3
"""
Chart Data Structures for Clone Composer

This module defines the standardized data structures for Clone Hero chart data
that will be used throughout the pipeline. These structures ensure consistency
and make the pipeline more robust.
"""

from dataclasses import dataclass
from typing import List, Dict, Optional, Union
from enum import Enum


class TrackCode(Enum):
    """Track codes for Clone Hero chart events."""
    NOTE = "N"      # Note event
    STAR_POWER = "S"  # Star Power event
    EVENT = "E"     # General event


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
class ChartEvent:
    """
    Standardized chart event structure.
    
    This represents any event in a Clone Hero chart file with consistent
    positioning and timing information.
    """
    position: int           # Position in ticks
    track_code: TrackCode   # N (note), S (star power), E (event)
    type_value: int         # Specific type based on track_code
    length: int             # Length in ticks (0 for instant events)
    
    def __post_init__(self):
        """Validate the event data."""
        if self.position < 0:
            raise ValueError(f"Position cannot be negative: {self.position}")
        if self.length < 0:
            raise ValueError(f"Length cannot be negative: {self.length}")
        
        # Validate type_value based on track_code
        if self.track_code == TrackCode.NOTE:
            if self.type_value not in [0, 1, 2, 3, 4, 5, 6, 7]:
                raise ValueError(f"Invalid note type: {self.type_value}")
        elif self.track_code == TrackCode.STAR_POWER:
            if self.type_value != 2:  # Star Power is always type 2
                raise ValueError(f"Star Power must have type 2, got: {self.type_value}")
    
    @property
    def is_note(self) -> bool:
        """Check if this is a note event."""
        return self.track_code == TrackCode.NOTE
    
    @property
    def is_star_power(self) -> bool:
        """Check if this is a star power event."""
        return self.track_code == TrackCode.STAR_POWER
    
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
            0: "Blue",
            1: "Green", 
            2: "Red",
            3: "Yellow",
            4: "Orange",
            7: "Open"
        }
        return color_map.get(self.type_value, f"Unknown({self.type_value})")
    
    def to_chart_line(self) -> str:
        """Convert to Clone Hero chart file line format."""
        return f"  {self.position} = {self.track_code.value} {self.type_value} {self.length}"
    
    @classmethod
    def from_chart_line(cls, line: str) -> 'ChartEvent':
        """Create ChartEvent from a chart file line."""
        # Parse line like "  192 = N 1 154"
        parts = line.strip().split('=')
        if len(parts) != 2:
            raise ValueError(f"Invalid chart line format: {line}")
        
        position = int(parts[0].strip())
        event_part = parts[1].strip()
        event_parts = event_part.split()
        
        if len(event_parts) < 3:
            raise ValueError(f"Invalid event format: {event_part}")
        
        track_code_str = event_parts[0]
        type_value = int(event_parts[1])
        length = int(event_parts[2])
        
        # Convert track code string to enum
        track_code_map = {
            'N': TrackCode.NOTE,
            'S': TrackCode.STAR_POWER,
            'E': TrackCode.EVENT
        }
        
        if track_code_str not in track_code_map:
            raise ValueError(f"Unknown track code: {track_code_str}")
        
        return cls(
            position=position,
            track_code=track_code_map[track_code_str],
            type_value=type_value,
            length=length
        )


@dataclass
class ChartSection:
    """A section of a Clone Hero chart file."""
    name: str
    events: List[ChartEvent]
    
    def add_event(self, event: ChartEvent):
        """Add an event to this section."""
        self.events.append(event)
        # Keep events sorted by position
        self.events.sort(key=lambda e: e.position)
    
    def get_notes(self) -> List[ChartEvent]:
        """Get only note events from this section."""
        return [event for event in self.events if event.is_note]
    
    def get_star_power_events(self) -> List[ChartEvent]:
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
class ChartFile:
    """Complete Clone Hero chart file structure."""
    song_info: Dict[str, str]  # [Song] section metadata
    sync_track: ChartSection   # [SyncTrack] section
    expert_single: ChartSection  # [ExpertSingle] section
    hard_single: Optional[ChartSection] = None
    medium_single: Optional[ChartSection] = None
    easy_single: Optional[ChartSection] = None
    
    def get_notes_for_difficulty(self, difficulty: str) -> List[ChartEvent]:
        """Get notes for a specific difficulty."""
        difficulty_map = {
            'expert': self.expert_single,
            'hard': self.hard_single,
            'medium': self.medium_single,
            'easy': self.easy_single
        }
        
        section = difficulty_map.get(difficulty.lower())
        if section is None:
            return []
        
        return section.get_notes()
    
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
def create_note_event(position: int, fret: int, length: int = 0) -> ChartEvent:
    """Create a note event with the given parameters."""
    return ChartEvent(
        position=position,
        track_code=TrackCode.NOTE,
        type_value=fret,
        length=length
    )


def create_star_power_event(position: int, length: int) -> ChartEvent:
    """Create a star power event."""
    return ChartEvent(
        position=position,
        track_code=TrackCode.STAR_POWER,
        type_value=2,  # Star Power is always type 2
        length=length
    )


def validate_chart_events(events: List[ChartEvent]) -> List[str]:
    """Validate a list of chart events and return any errors."""
    errors = []
    
    for i, event in enumerate(events):
        try:
            # This will raise ValueError if invalid
            event.__post_init__()
        except ValueError as e:
            errors.append(f"Event {i}: {e}")
    
    return errors


def demo_chart_structures():
    """Demonstrate the chart data structures."""
    print("🎸 CLONE HERO CHART DATA STRUCTURES DEMO")
    print("=" * 60)
    
    # Create some example note events
    notes = [
        create_note_event(192, 1, 154),   # Green hold note
        create_note_event(384, 2, 0),     # Red tap note
        create_note_event(576, 3, 231),   # Yellow hold note
        create_note_event(768, 0, 0),     # Blue tap note
        create_note_event(960, 4, 308),   # Orange hold note
        create_note_event(1152, 7, 0),    # Open tap note
    ]
    
    # Create star power event
    star_power = create_star_power_event(1920, 384)
    
    print("Example note events:")
    for note in notes:
        print(f"  {note.to_chart_line()}  # {note.fret_color} {'hold' if note.is_hold_note else 'tap'}")
    
    print(f"\nStar power event:")
    print(f"  {star_power.to_chart_line()}")
    
    # Create chart section
    expert_section = ChartSection("ExpertSingle", notes + [star_power])
    
    print(f"\nExpert section has {len(expert_section.get_notes())} notes")
    print(f"Expert section has {len(expert_section.get_star_power_events())} star power events")
    
    # Parse from chart line
    chart_line = "  192 = N 1 154"
    parsed_event = ChartEvent.from_chart_line(chart_line)
    print(f"\nParsed from line '{chart_line}': {parsed_event}")
    print(f"  Is note: {parsed_event.is_note}")
    print(f"  Is hold: {parsed_event.is_hold_note}")
    print(f"  Color: {parsed_event.fret_color}")


if __name__ == "__main__":
    demo_chart_structures()
