"""
Feature preprocessing for guitar chart generation.
Converts structured chart data into onset-aligned format with note values and durations.
"""

import numpy as np
from typing import Dict, List, Tuple, Union, Optional
from pathlib import Path

from .chart_data_structures import ChartFile, ChartNotesSection, ChartNoteEvent, NoteType
from .chart_feature_extractor import ChartFeatureExtractor


class ChartFeaturePreprocessor:
    """
    Preprocess structured chart data into onset-aligned format for chart generation.
    
    Converts ChartFile objects into a feature matrix where each row represents a note onset
    with format: [onset_time, note_0-7, duration_0-7]
    
         Note values:
     - note_0-7: Binary array indicating which note types are present (0=absent, 1=present)
     - duration_0-7: Array of duration values in seconds (0.0=no duration, >0.0=duration in seconds)
    
    Note type mapping:
    - 0: Green (fret 0)
    - 1: Red (fret 1) 
    - 2: Yellow (fret 2)
    - 3: Blue (fret 3)
    - 4: Orange (fret 4)
    - 5: Forced note
    - 6: Tap note
    - 7: Open string
    """
    
    def __init__(self, difficulty: str = 'expert'):
        """
        Initialize chart feature preprocessor.
        
        Args:
            difficulty: Difficulty level to extract ('expert', 'hard', 'medium', 'easy')
        """
        self.difficulty = difficulty
        self.feature_extractor = ChartFeatureExtractor()
        
    def preprocess_features(self, chart_file: ChartFile) -> Dict[str, np.ndarray]:
        """
        Preprocess chart data into onset-aligned feature matrix.
        
        Args:
            chart_file: ChartFile object with extracted chart data
            
        Returns:
            Dictionary containing:
                         - feature_matrix: Onset-aligned feature matrix with shape (num_onsets, 17)
               Columns: [onset_time, note_0-7, duration_0-7] (duration values in seconds)
            - metadata: Additional preprocessing info
        """
        # Get notes for the specified difficulty
        try:
            notes_section = chart_file.get_notes_for_difficulty(self.difficulty)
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
                self.difficulty = available_difficulties[0]
                print(f"Requested difficulty not found, using '{self.difficulty}'")
                notes_section = chart_file.get_notes_for_difficulty(self.difficulty)
            else:
                raise ValueError(f"No notes found in chart file")
        
        # Get all notes
        notes = notes_section.get_notes()
        
        if not notes:
            return self._empty_result()

        note_groups = self._group_notes_by_onset_time(notes, chart_file)
        
        # Create feature matrix
        feature_matrix = self._create_feature_matrix(note_groups, chart_file)
        
        # Create metadata
        metadata = {
            'n_onsets': len(note_groups),
            'difficulty': self.difficulty,
            'feature_names': ['onset_time',
                             'note_0', 'note_1', 'note_2', 'note_3', 'note_4', 'note_5', 'note_6', 'note_7', 
                             'duration_0', 'duration_1', 'duration_2', 'duration_3', 'duration_4', 'duration_5', 'duration_6', 'duration_7'],
            'note_value_mapping': {
                0: 'Green', 1: 'Red', 2: 'Yellow', 3: 'Blue', 
                4: 'Orange', 5: 'Forced', 6: 'Tap', 7: 'Open'
            }
        }
        
        return {
            'feature_matrix': feature_matrix,
            'metadata': metadata
        }

    def _group_notes_by_onset_time(self, notes: List[ChartNoteEvent], chart_file: ChartFile) -> Dict[float, List[ChartNoteEvent]]:
        """Group notes by onset time."""
        note_groups = {}
        for note in notes:
            onset_time = self.feature_extractor.ticks_to_seconds(note.position, chart_file)
            if onset_time not in note_groups:
                note_groups[onset_time] = []
            note_groups[onset_time].append(note)
        return note_groups
    
    def _create_feature_matrix(self, note_groups: Dict[float, List[ChartNoteEvent]], chart_file: ChartFile) -> np.ndarray:
        """
        Create feature matrix from note events.
        
        Args:
            note_groups: Dictionary mapping onset times to lists of ChartNoteEvent objects
            chart_file: ChartFile object for timing conversion
            
                 Returns:
             Feature matrix with shape (num_onsets, 17)
             Each row is a flat array: [onset_time, note_0, note_1, note_2, note_3, note_4, note_5, note_6, note_7, 
                                      duration_0, duration_1, duration_2, duration_3, duration_4, duration_5, duration_6, duration_7]
             Note: duration values are in seconds
        """
        data = []
        
        for onset_time, note_group in note_groups.items():
            # Create binary note array (8 positions: 0-7)
            note_values = [0] * 8  # Initialize all to 0
            duration_values = [0] * 8  # Initialize all to 0
            
            for note in note_group:
                if 0 <= note.type_value <= 7:  # Valid note type
                    note_values[note.type_value] = 1  # Set to 1 if present
                    
                    # Check if this note has a duration (hold note)
                    if note.length > 0:
                        # Convert duration from ticks to seconds
                        end_tick = note.position + note.length
                        end_time = self.feature_extractor.ticks_to_seconds(end_tick, chart_file)
                        duration_seconds = end_time - onset_time
                        duration_values[note.type_value] = duration_seconds
            
            # Create a flat row with all 17 values: onset_time + 8 note values + 8 duration values
            row = [onset_time] + note_values + duration_values
            data.append(row)
        
        return np.array(data)
    
    def _empty_result(self) -> Dict[str, np.ndarray]:
        """Return empty result when no notes are found."""
        return {
                         'feature_matrix': np.empty((0, 17)),  # 17 features: onset_time, note_0-7, duration_0-7 (seconds)
            'metadata': {
                'n_onsets': 0,
                'difficulty': self.difficulty,
                'feature_names': ['onset_time', 'note_0', 'note_1', 'note_2', 'note_3', 'note_4', 'note_5', 'note_6', 'note_7', 
                                 'duration_0', 'duration_1', 'duration_2', 'duration_3', 'duration_4', 'duration_5', 'duration_6', 'duration_7'],
                'note_value_mapping': {
                    0: 'Green', 1: 'Red', 2: 'Yellow', 3: 'Blue', 
                    4: 'Orange', 5: 'Forced', 6: 'Tap', 7: 'Open'
                }
            }
        }
    
    def save_preprocessed_features(self, preprocessed_features: Dict[str, np.ndarray], 
                                 output_path: Union[str, Path]) -> None:
        import pickle
        
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_path, 'wb') as f:
            pickle.dump(preprocessed_features, f)
    
    def load_preprocessed_features(self, features_path: Union[str, Path]) -> Dict[str, np.ndarray]:
        import pickle
        
        features_path = Path(features_path)
        if not features_path.exists():
            raise FileNotFoundError(f"Features file not found: {features_path}")
        
        with open(features_path, 'rb') as f:
            return pickle.load(f)
    
    def get_feature_names(self) -> List[str]:
        """Get list of feature names in the matrix."""
        return ['onset_time', 'note_0', 'note_1', 'note_2', 'note_3', 'note_4', 'note_5', 'note_6', 'note_7', 
                'duration_0', 'duration_1', 'duration_2', 'duration_3', 'duration_4', 'duration_5', 'duration_6', 'duration_7']
    
    def get_note_value_mapping(self) -> Dict[int, str]:
        """Get mapping of note values to fret names."""
        return {
            0: 'Green',   # Fret 0
            1: 'Red',     # Fret 1
            2: 'Yellow',  # Fret 2
            3: 'Blue',    # Fret 3
            4: 'Orange',  # Fret 4
            5: 'Forced',  # Forced note
            6: 'Tap',     # Tap note
            7: 'Open'     # Open string
        }