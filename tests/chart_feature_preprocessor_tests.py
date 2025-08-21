"""
Tests for the chart feature preprocessor module.
"""

import pytest
import numpy as np
import tempfile
from pathlib import Path

from src.processing.charts.chart_feature_preprocessor import ChartFeaturePreprocessor
from src.processing.charts.chart_feature_extractor import ChartFeatureExtractor
from src.processing.charts.chart_data_structures import (
    ChartFile, ChartSongInfo, ChartSyncTrackSection, ChartSyncTrackEvent,
    ChartNotesSection, ChartNoteEvent, NoteCode, SyncTrackCode
)


class TestChartFeaturePreprocessor:
    """Test cases for ChartFeaturePreprocessor class."""
    
    @pytest.fixture
    def preprocessor(self):
        """Create a ChartFeaturePreprocessor instance."""
        return ChartFeaturePreprocessor(difficulty='expert')
    
    @pytest.fixture
    def extractor(self):
        """Create a ChartFeatureExtractor instance."""
        return ChartFeatureExtractor()
    
    @pytest.fixture
    def example_chart_content(self):
        """Create example chart content with various note types."""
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
}

[ExpertSingle]
{
  0 = N 0 0
  192 = N 1 96
  384 = N 2 0
  576 = N 3 192
  768 = N 4 0
  960 = N 0 96
  1152 = N 5 0
  1344 = N 6 0
  1536 = N 7 0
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
    
    @pytest.fixture
    def chart_file(self, extractor, example_chart_file):
        """Create a ChartFile object from the example chart."""
        return extractor.extract_all_features(example_chart_file)
    
    def test_initialization(self):
        """Test preprocessor initialization."""
        preprocessor = ChartFeaturePreprocessor(difficulty='expert')
        assert preprocessor.difficulty == 'expert'
        assert preprocessor.feature_extractor is not None
    
    def test_initialization_different_difficulty(self):
        """Test preprocessor initialization with different difficulty."""
        preprocessor = ChartFeaturePreprocessor(difficulty='hard')
        assert preprocessor.difficulty == 'hard'
    
    def test_preprocess_features_expert(self, preprocessor, chart_file):
        """Test preprocessing features for expert difficulty."""
        result = preprocessor.preprocess_features(chart_file)
        
        # Check result structure
        assert 'feature_matrix' in result
        assert 'metadata' in result
        
        # Check metadata
        metadata = result['metadata']
        assert metadata['n_onsets'] == 9  # 9 notes in expert section
        assert metadata['difficulty'] == 'expert'
        assert 'feature_names' in metadata
        assert 'note_value_mapping' in metadata
        
        # Check feature matrix
        feature_matrix = result['feature_matrix']
        assert isinstance(feature_matrix, np.ndarray)
        assert feature_matrix.shape[1] == 17  # onset_time + 8 notes + 8 durations
        
        # Check that we have the right number of onsets
        assert feature_matrix.shape[0] == 9
        
        # Check first note (Green note at tick 0)
        first_row = feature_matrix[0]
        assert first_row[0] == 0.0  # onset_time should be 0.0 seconds
        assert first_row[1] == 1.0  # note_0 (Green) should be present
        assert first_row[9] == 0.0  # duration_0 should be 0.0 (tap note)
        
        # Check second note (Red note at tick 192 with duration)
        second_row = feature_matrix[1]
        assert abs(second_row[0] - 0.5) < 0.001  # onset_time should be 0.5 seconds
        assert second_row[2] == 1.0  # note_1 (Red) should be present
        assert second_row[10] > 0.0  # duration_1 should be > 0.0
    
    def test_preprocess_features_hard(self, chart_file):
        """Test preprocessing features for hard difficulty."""
        preprocessor = ChartFeaturePreprocessor(difficulty='hard')
        result = preprocessor.preprocess_features(chart_file)
        
        # Check metadata
        metadata = result['metadata']
        assert metadata['n_onsets'] == 2  # 2 notes in hard section
        assert metadata['difficulty'] == 'hard'
        
        # Check feature matrix
        feature_matrix = result['feature_matrix']
        assert feature_matrix.shape[0] == 2
    
    def test_preprocess_features_medium(self, chart_file):
        """Test preprocessing features for medium difficulty."""
        preprocessor = ChartFeaturePreprocessor(difficulty='medium')
        result = preprocessor.preprocess_features(chart_file)
        
        # Check metadata
        metadata = result['metadata']
        assert metadata['n_onsets'] == 2  # 2 notes in medium section
        assert metadata['difficulty'] == 'medium'
        
        # Check feature matrix
        feature_matrix = result['feature_matrix']
        assert feature_matrix.shape[0] == 2
    
    def test_preprocess_features_easy(self, chart_file):
        """Test preprocessing features for easy difficulty."""
        preprocessor = ChartFeaturePreprocessor(difficulty='easy')
        result = preprocessor.preprocess_features(chart_file)
        
        # Check metadata
        metadata = result['metadata']
        assert metadata['n_onsets'] == 1  # 1 note in easy section
        assert metadata['difficulty'] == 'easy'
        
        # Check feature matrix
        feature_matrix = result['feature_matrix']
        assert feature_matrix.shape[0] == 1
    
    def test_preprocess_features_invalid_difficulty(self, chart_file):
        """Test preprocessing with invalid difficulty (should fall back to available)."""
        preprocessor = ChartFeaturePreprocessor(difficulty='invalid')
        result = preprocessor.preprocess_features(chart_file)
        
        # Should fall back to expert difficulty
        metadata = result['metadata']
        assert metadata['difficulty'] == 'expert'
        assert metadata['n_onsets'] == 9
    
    def test_preprocess_features_empty_chart(self):
        """Test preprocessing with empty chart."""
        # Create empty chart file
        song_info = ChartSongInfo(metadata={'resolution': '192', 'offset': '0.0'})
        sync_track = ChartSyncTrackSection(events=[
            ChartSyncTrackEvent(0, SyncTrackCode.BPM, 120000, 0)
        ])
        
        empty_chart = ChartFile(
            song_info=song_info,
            sync_track=sync_track,
            expert_single=ChartNotesSection('ExpertSingle', events=[])
        )
        
        preprocessor = ChartFeaturePreprocessor(difficulty='expert')
        result = preprocessor.preprocess_features(empty_chart)
        
        # Should return empty result
        assert result['feature_matrix'].shape[0] == 0
        assert result['metadata']['n_onsets'] == 0
    
    def test_note_value_mapping(self, preprocessor, chart_file):
        """Test that note value mapping is correct."""
        result = preprocessor.preprocess_features(chart_file)
        metadata = result['metadata']
        
        note_mapping = metadata['note_value_mapping']
        expected_mapping = {
            0: 'Green', 1: 'Red', 2: 'Yellow', 3: 'Blue', 
            4: 'Orange', 5: 'Forced', 6: 'Tap', 7: 'Open'
        }
        
        assert note_mapping == expected_mapping
    
    def test_feature_names(self, preprocessor, chart_file):
        """Test that feature names are correct."""
        result = preprocessor.preprocess_features(chart_file)
        metadata = result['metadata']
        
        feature_names = metadata['feature_names']
        expected_names = ['onset_time',
                         'note_0', 'note_1', 'note_2', 'note_3', 'note_4', 'note_5', 'note_6', 'note_7', 
                         'duration_0', 'duration_1', 'duration_2', 'duration_3', 'duration_4', 'duration_5', 'duration_6', 'duration_7']
        
        assert feature_names == expected_names
    
    def test_timing_accuracy(self, preprocessor, chart_file):
        """Test that timing conversion is accurate."""
        result = preprocessor.preprocess_features(chart_file)
        feature_matrix = result['feature_matrix']
        
        # At 120 BPM: 1 beat = 0.5 seconds, 1 quarter note = 192 ticks
        # So 192 ticks = 0.5 seconds
        
        # Find the note at tick 192 (should be at 0.5 seconds)
        for row in feature_matrix:
            if abs(row[0] - 0.5) < 0.001:  # onset_time around 0.5 seconds
                # This should be the Red note (note_1)
                assert row[2] == 1.0  # note_1 should be present
                break
        else:
            pytest.fail("Could not find note at 0.5 seconds")
        
        # Find the note at tick 384 (should be at 1.0 seconds)
        for row in feature_matrix:
            if abs(row[0] - 1.0) < 0.001:  # onset_time around 1.0 seconds
                # This should be the Yellow note (note_2)
                assert row[3] == 1.0  # note_2 should be present
                break
        else:
            pytest.fail("Could not find note at 1.0 seconds")
    
    def test_duration_accuracy(self, preprocessor, chart_file):
        """Test that duration conversion is accurate."""
        result = preprocessor.preprocess_features(chart_file)
        feature_matrix = result['feature_matrix']
        
        # Find the Red note with duration (tick 192, length 96)
        # 96 ticks at 120 BPM = 96 / 192 * 0.5 = 0.25 seconds
        for row in feature_matrix:
            if row[2] == 1.0:  # Red note (note_1)
                assert abs(row[10] - 0.25) < 0.001  # duration_1 should be 0.25 seconds
                break
        else:
            pytest.fail("Could not find Red note with duration")
        
        # Find the Blue note with duration (tick 576, length 192)
        # 192 ticks at 120 BPM = 192 / 192 * 0.5 = 0.5 seconds
        for row in feature_matrix:
            if row[4] == 1.0:  # Blue note (note_3)
                assert abs(row[12] - 0.5) < 0.001  # duration_3 should be 0.5 seconds
                break
        else:
            pytest.fail("Could not find Blue note with duration")
    
    def test_multiple_notes_same_onset(self):
        """Test handling of multiple notes at the same onset time."""
        # Create chart with multiple notes at same tick
        song_info = ChartSongInfo(metadata={'resolution': '192', 'offset': '0.0'})
        sync_track = ChartSyncTrackSection(events=[
            ChartSyncTrackEvent(0, SyncTrackCode.BPM, 120000, 0)
        ])
        
        # Create notes at same tick (chord)
        notes = [
            ChartNoteEvent(0, NoteCode.NOTE, 0, 0),  # Green
            ChartNoteEvent(0, NoteCode.NOTE, 1, 0),  # Red
            ChartNoteEvent(0, NoteCode.NOTE, 2, 0),  # Yellow
        ]
        
        expert_section = ChartNotesSection('ExpertSingle', events=notes)
        
        chart_file = ChartFile(
            song_info=song_info,
            sync_track=sync_track,
            expert_single=expert_section
        )
        
        preprocessor = ChartFeaturePreprocessor(difficulty='expert')
        result = preprocessor.preprocess_features(chart_file)
        
        # Should have only one onset
        assert result['metadata']['n_onsets'] == 1
        
        # Check that all three notes are present in the same row
        feature_matrix = result['feature_matrix']
        first_row = feature_matrix[0]
        assert first_row[1] == 1.0  # note_0 (Green)
        assert first_row[2] == 1.0  # note_1 (Red)
        assert first_row[3] == 1.0  # note_2 (Yellow)
