"""
Tests for the chart parser module.
"""

import pytest
import tempfile
from pathlib import Path
from src.processing.charts.chart_parser import ChartParser
from src.processing.charts.chart_data_structures import (
    ChartFile, ChartSongInfo, ChartSyncTrackSection, ChartSyncTrackEvent,
    ChartNotesSection, ChartNoteEvent, NoteCode, SyncTrackCode
)


class TestChartParser:
    """Test cases for ChartParser class."""
    
    @pytest.fixture
    def parser(self):
        """Create a ChartParser instance."""
        return ChartParser()
    
    @pytest.fixture
    def example_chart_content(self):
        """Create example chart content with BPM changes."""
        return """[Song]
{
  Name = Test Song
  Artist = Test Artist
  Resolution = 192
  Offset = 0.0
}

[SyncTrack]
{
  0 = B 120000
  192 = B 140000
  576 = B 160000
  960 = TS 4
}

[ExpertSingle]
{
  0 = N 0 0
  192 = N 1 96
  384 = N 2 0
  576 = N 3 192
  768 = N 4 0
  960 = N 0 96
}

[HardSingle]
{
  192 = N 1 96
  576 = N 3 192
}

[MediumSingle]
{
  384 = N 2 0
  768 = N 4 0
}

[EasySingle]
{
  576 = N 3 192
}
"""
    
    @pytest.fixture
    def example_chart_file(self, example_chart_content):
        """Create a temporary chart file for testing."""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.chart', delete=False) as f:
            f.write(example_chart_content)
            chart_path = Path(f.name)
        
        yield chart_path
        
        # Cleanup
        chart_path.unlink()
    
    def test_parse_chart_file(self, parser, example_chart_file):
        """Test parsing a complete chart file."""
        chart_file = parser.parse_chart_file(example_chart_file)
        
        # Test song info
        assert chart_file.song_info.metadata['Name'] == 'Test Song'
        assert chart_file.song_info.metadata['Artist'] == 'Test Artist'
        assert chart_file.song_info.metadata['Resolution'] == '192'
        assert chart_file.song_info.metadata['Offset'] == '0.0'
        
        # Test sync track
        bpm_events = chart_file.sync_track.get_bpm_events()
        assert len(bpm_events) == 3
        
        # Verify BPM events (microseconds per quarter note)
        assert bpm_events[0].position == 0
        assert bpm_events[0].value_1 == 120000  # 120 BPM
        assert bpm_events[1].position == 192
        assert bpm_events[1].value_1 == 140000  # 140 BPM
        assert bpm_events[2].position == 576
        assert bpm_events[2].value_1 == 160000  # 160 BPM
        
        # Test notes sections
        assert chart_file.expert_single is not None
        assert chart_file.hard_single is not None
        assert chart_file.medium_single is not None
        assert chart_file.easy_single is not None
        
        # Test expert notes
        expert_notes = chart_file.expert_single.get_notes()
        assert len(expert_notes) == 6
        
        # Verify first note
        assert expert_notes[0].position == 0
        assert expert_notes[0].type_value == 0  # Green
        assert expert_notes[0].length == 0  # Tap note
    
    def test_ticks_to_seconds_single_bpm(self, parser):
        """Test ticks to seconds conversion with single BPM."""
        # Create a simple chart with single BPM (120 BPM = 120000)
        song_info = ChartSongInfo(metadata={'resolution': '192', 'offset': '0.0'})
        sync_track = ChartSyncTrackSection(events=[
            ChartSyncTrackEvent(0, SyncTrackCode.BPM, 120000, 0)  # 120.000 BPM
        ])
        
        chart_file = ChartFile(
            song_info=song_info,
            sync_track=sync_track,
            expert_single=ChartNotesSection('ExpertSingle')
        )
        
        # Test conversions
        # At 120 BPM: 1 beat = 0.5 seconds, 1 quarter note = 192 ticks
        # So 192 ticks = 0.5 seconds
        
        # Test 192 ticks (1 quarter note)
        time_192 = parser.ticks_to_seconds(192, chart_file)
        assert abs(time_192 - 0.5) < 0.001
        
        # Test 384 ticks (2 quarter notes)
        time_384 = parser.ticks_to_seconds(384, chart_file)
        assert abs(time_384 - 1.0) < 0.001
        
        # Test 96 ticks (0.5 quarter notes)
        time_96 = parser.ticks_to_seconds(96, chart_file)
        assert abs(time_96 - 0.25) < 0.001
    
    def test_ticks_to_seconds_multiple_bpm(self, parser):
        """Test ticks to seconds conversion with multiple BPM changes."""
        # Create chart with BPM changes
        song_info = ChartSongInfo(metadata={'resolution': '192', 'offset': '0.0'})
        sync_track = ChartSyncTrackSection(events=[
            ChartSyncTrackEvent(0, SyncTrackCode.BPM, 120000, 0),    # 120.000 BPM
            ChartSyncTrackEvent(192, SyncTrackCode.BPM, 140000, 0),  # 140.000 BPM
            ChartSyncTrackEvent(576, SyncTrackCode.BPM, 160000, 0),  # 160.000 BPM
        ])
        
        chart_file = ChartFile(
            song_info=song_info,
            sync_track=sync_track,
            expert_single=ChartNotesSection('ExpertSingle')
        )
        
        # Test conversions across BPM changes
        
        # At tick 0: 0 seconds
        time_0 = parser.ticks_to_seconds(0, chart_file)
        assert abs(time_0 - 0.0) < 0.001
        
        # At tick 192: 0.5 seconds (120 BPM for 192 ticks)
        time_192 = parser.ticks_to_seconds(192, chart_file)
        assert abs(time_192 - 0.5) < 0.001
        
        # At tick 384: 0.5 + 0.4286 = 0.9286 seconds
        # (120 BPM for 192 ticks + 140 BPM for 192 ticks)
        time_384 = parser.ticks_to_seconds(384, chart_file)
        expected_384 = 0.5 + (60.0 / 140.0) * (192 / 192)  # 0.5 + 0.4286
        assert abs(time_384 - expected_384) < 0.001
        
        # At tick 576: 0.5 + 0.8571 = 1.3571 seconds
        # (120 BPM for 192 ticks + 140 BPM for 384 ticks)
        time_576 = parser.ticks_to_seconds(576, chart_file)
        expected_576 = 0.5 + (60.0 / 140.0) * (384 / 192)  # 0.5 + 0.8571
        assert abs(time_576 - expected_576) < 0.001
        
        # At tick 768: 1.3571 + 0.375 = 1.7321 seconds
        # (previous + 160 BPM for 192 ticks)
        time_768 = parser.ticks_to_seconds(768, chart_file)
        expected_768 = expected_576 + (60.0 / 160.0) * (192 / 192)  # 1.3571 + 0.375
        assert abs(time_768 - expected_768) < 0.001
    
    def test_seconds_to_ticks_single_bpm(self, parser):
        """Test seconds to ticks conversion with single BPM."""
        song_info = ChartSongInfo(metadata={'resolution': '192', 'offset': '0.0'})
        sync_track = ChartSyncTrackSection(events=[
            ChartSyncTrackEvent(0, SyncTrackCode.BPM, 120000, 0)  # 120.000 BPM
        ])
        
        chart_file = ChartFile(
            song_info=song_info,
            sync_track=sync_track,
            expert_single=ChartNotesSection('ExpertSingle')
        )
        
        # Test conversions
        # At 120 BPM: 0.5 seconds = 192 ticks
        
        # Test 0.5 seconds
        ticks_05 = parser.seconds_to_ticks(0.5, chart_file)
        assert ticks_05 == 192
        
        # Test 1.0 seconds
        ticks_10 = parser.seconds_to_ticks(1.0, chart_file)
        assert ticks_10 == 384
        
        # Test 0.25 seconds
        ticks_025 = parser.seconds_to_ticks(0.25, chart_file)
        assert ticks_025 == 96
    
    def test_seconds_to_ticks_multiple_bpm(self, parser):
        """Test seconds to ticks conversion with multiple BPM changes."""
        song_info = ChartSongInfo(metadata={'resolution': '192', 'offset': '0.0'})
        sync_track = ChartSyncTrackSection(events=[
            ChartSyncTrackEvent(0, SyncTrackCode.BPM, 120000, 0),    # 120.000 BPM
            ChartSyncTrackEvent(192, SyncTrackCode.BPM, 140000, 0),  # 140.000 BPM
            ChartSyncTrackEvent(576, SyncTrackCode.BPM, 160000, 0),  # 160.000 BPM
        ])
        
        chart_file = ChartFile(
            song_info=song_info,
            sync_track=sync_track,
            expert_single=ChartNotesSection('ExpertSingle')
        )
        
        # Test conversions across BPM changes
        
        # Test 0.5 seconds (should be at tick 192)
        ticks_05 = parser.seconds_to_ticks(0.5, chart_file)
        assert ticks_05 == 192
        
        # Test 1.0 seconds (should be in 140 BPM section)
        ticks_10 = parser.seconds_to_ticks(1.0, chart_file)
        # At 1.0 seconds: 0.5 seconds at 120 BPM + 0.5 seconds at 140 BPM
        # 0.5 seconds at 140 BPM = 0.5 / (60/140) * 192 = 224 ticks
        expected_ticks_10 = 192 + 224  # 416 ticks
        assert abs(ticks_10 - expected_ticks_10) <= 1  # Allow small rounding differences
    
    def test_bidirectional_conversion(self, parser):
        """Test that ticks_to_seconds and seconds_to_ticks are inverse operations."""
        song_info = ChartSongInfo(metadata={'resolution': '192', 'offset': '0.0'})
        sync_track = ChartSyncTrackSection(events=[
            ChartSyncTrackEvent(0, SyncTrackCode.BPM, 120000, 0),    # 120.000 BPM
            ChartSyncTrackEvent(192, SyncTrackCode.BPM, 140000, 0),  # 140.000 BPM
            ChartSyncTrackEvent(576, SyncTrackCode.BPM, 160000, 0),  # 160.000 BPM
        ])
        
        chart_file = ChartFile(
            song_info=song_info,
            sync_track=sync_track,
            expert_single=ChartNotesSection('ExpertSingle')
        )
        
        # Test various tick positions
        test_ticks = [0, 96, 192, 384, 576, 768, 960]
        
        for tick in test_ticks:
            # Convert tick to time
            time_seconds = parser.ticks_to_seconds(tick, chart_file)
            
            # Convert time back to tick
            converted_tick = parser.seconds_to_ticks(time_seconds, chart_file)
            
            # Should be very close to original tick
            assert abs(converted_tick - tick) <= 1, f"Tick {tick} -> {time_seconds}s -> {converted_tick}"
        
        # Test various time positions
        test_times = [0.0, 0.25, 0.5, 1.0, 1.5, 2.0]
        
        for time_seconds in test_times:
            # Convert time to tick
            tick = parser.seconds_to_ticks(time_seconds, chart_file)
            
            # Convert tick back to time
            converted_time = parser.ticks_to_seconds(tick, chart_file)
            
            # Should be very close to original time
            assert abs(converted_time - time_seconds) < 0.01, f"Time {time_seconds}s -> {tick} -> {converted_time}s"
    
    def test_no_bpm_events(self, parser):
        """Test conversion when no BPM events are present."""
        song_info = ChartSongInfo(metadata={'resolution': '192', 'offset': '0.0'})
        sync_track = ChartSyncTrackSection()  # No BPM events
        
        chart_file = ChartFile(
            song_info=song_info,
            sync_track=sync_track,
            expert_single=ChartNotesSection('ExpertSingle')
        )
        
        # Should use default 120 BPM
        time_192 = parser.ticks_to_seconds(192, chart_file)
        assert abs(time_192 - 0.5) < 0.001
        
        ticks_05 = parser.seconds_to_ticks(0.5, chart_file)
        assert ticks_05 == 192
    
    def test_with_offset(self, parser):
        """Test conversion with non-zero offset."""
        song_info = ChartSongInfo(metadata={'resolution': '192', 'offset': '1.5'})
        sync_track = ChartSyncTrackSection(events=[
            ChartSyncTrackEvent(0, SyncTrackCode.BPM, 120000, 0)  # 120.000 BPM
        ])
        
        chart_file = ChartFile(
            song_info=song_info,
            sync_track=sync_track,
            expert_single=ChartNotesSection('ExpertSingle')
        )
        
        # Test with offset
        time_0 = parser.ticks_to_seconds(0, chart_file)
        assert abs(time_0 - 1.5) < 0.001  # Should be offset
        
        time_192 = parser.ticks_to_seconds(192, chart_file)
        assert abs(time_192 - 2.0) < 0.001  # 1.5 + 0.5
        
        # Test reverse conversion
        ticks_20 = parser.seconds_to_ticks(2.0, chart_file)
        assert ticks_20 == 192
    
    def test_notes_to_dataframe(self, parser, example_chart_file):
        """Test converting notes to DataFrame."""
        chart_file = parser.parse_chart_file(example_chart_file)
        expert_section = chart_file.get_notes_for_difficulty('expert')
        
        df = parser.notes_to_dataframe(expert_section, chart_file)
        
        # Check DataFrame structure
        expected_columns = ['tick', 'time_seconds', 'fret', 'duration', 'duration_seconds']
        assert list(df.columns) == expected_columns
        
        # Check we have the right number of notes
        assert len(df) == 6
        
        # Check first note
        first_note = df.iloc[0]
        assert first_note['tick'] == 0
        assert first_note['fret'] == 0  # Green
        assert first_note['duration'] == 0  # Tap note
        assert first_note['time_seconds'] == 0.0  # At start
        
        # Check a note with duration
        note_with_duration = df[df['duration'] > 0].iloc[0]
        assert note_with_duration['duration_seconds'] > 0.0
    
    def test_get_notes_for_difficulty(self, parser, example_chart_file):
        """Test getting notes for different difficulties."""
        chart_file = parser.parse_chart_file(example_chart_file)
        
        # Test expert difficulty
        expert_notes = chart_file.get_notes_for_difficulty('expert')
        assert len(expert_notes.get_notes()) == 6
        
        # Test hard difficulty
        hard_notes = chart_file.get_notes_for_difficulty('hard')
        assert len(hard_notes.get_notes()) == 2
        
        # Test medium difficulty
        medium_notes = chart_file.get_notes_for_difficulty('medium')
        assert len(medium_notes.get_notes()) == 2
        
        # Test easy difficulty
        easy_notes = chart_file.get_notes_for_difficulty('easy')
        assert len(easy_notes.get_notes()) == 1
        
        # Test invalid difficulty
        with pytest.raises(ValueError):
            chart_file.get_notes_for_difficulty('invalid')
