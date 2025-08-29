"""
Feature preprocessing for guitar chart generation.
Converts raw audio features into onset-aligned format with calculated durations.
"""

import numpy as np
from typing import Dict, List, Tuple, Union, Optional
from pathlib import Path


class AudioFeatureProcessorBase:
    """
    Base class with shared functionality for audio feature processors.
    """
    
    def _extract_feature_by_duration(self, feature_data: np.ndarray, frame_starts: np.ndarray, frame_durations: np.ndarray) -> List[np.ndarray]:
        """
        Extract features by duration using frame_starts instead of onset_frames.
        
        Handles both 1D arrays (time series) and 2D arrays (features x time).
        
        Args:
            feature_data: Feature array (1D or 2D)
            frame_starts: Array of starting frame indices
            frame_durations: Array of durations in frames
            
        Returns:
            List of feature segments
        """
        
        feature_segments = []
        for i in range(len(frame_starts)):
            start_frame = frame_starts[i]
            end_frame = min(start_frame + frame_durations[i], feature_data.shape[-1])
            
            if feature_data.ndim == 1:
                # 1D array: slice along time dimension
                feature_segment = feature_data[start_frame:end_frame]
            else:
                # 2D array: slice along time dimension (last axis)
                feature_segment = feature_data[:, start_frame:end_frame]
            
            feature_segments.append(feature_segment)
            
        return feature_segments
    
    def _extract_pitch_features(self, chart_features: Dict[str, np.ndarray], frame_starts: np.ndarray, frame_durations: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Extract chroma-based pitch features using frame_starts.
        
        Args:
            chart_features: Dictionary containing feature data
            frame_starts: Array of starting frame indices
            frame_durations: Array of durations in frames
            
        Returns:
            Tuple of (f0_mean_values, chroma_mean_values)
        """
        f0 = chart_features['f0']
        chroma = chart_features['chroma']

        # Extract F0 features (1D array)
        f0_segments = self._extract_feature_by_duration(f0, frame_starts, frame_durations)
        f0_mean_values = np.array([np.nanmean(seg) for seg in f0_segments])
        
        # Extract chroma features (2D array: features x time)
        chroma_segments = self._extract_feature_by_duration(chroma, frame_starts, frame_durations)
        chroma_mean_values = []
        for seg in chroma_segments:
            if seg.ndim == 2:
                chroma_mean_values.append(np.mean(seg, axis=1))
            else:
                chroma_mean_values.append(seg)
        chroma_mean_values = np.array(chroma_mean_values)

        return f0_mean_values, chroma_mean_values
    
    def _extract_mfcc_features(self, chart_features: Dict[str, np.ndarray], frame_starts: np.ndarray, frame_durations: np.ndarray) -> np.ndarray:
        """
        Extract MFCC features using frame_starts.
        
        Args:
            chart_features: Dictionary containing feature data
            frame_starts: Array of starting frame indices
            frame_durations: Array of durations in frames
            
        Returns:
            Array of MFCC mean values
        """
        mfcc = chart_features['mfcc']
        
        mfcc_segments = self._extract_feature_by_duration(mfcc, frame_starts, frame_durations)
        mfcc_mean_values = []
        for seg in mfcc_segments:
            if seg.ndim == 2:
                mfcc_mean_values.append(np.mean(seg, axis=1))
            else:
                mfcc_mean_values.append(seg)
        mfcc_mean_values = np.array(mfcc_mean_values)
        
        return mfcc_mean_values


class AudioFeatureRhythmProcessor(AudioFeatureProcessorBase):
    """
    Process audio features in beat-aligned format.
    """
    
    def __init__(self,
                 pitch_method: str = 'f0'):
        """
        Initialize rhythm processor.
        """
        self.pitch_method = pitch_method

    def preprocess_features(self, chart_features: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        """
        Preprocess raw chart features into beat-aligned format.
        """

        tempo = chart_features['tempo']
        tempo_changes = chart_features.get('tempo_changes', [])  # Default empty if not present
        beat_times = chart_features['beat_times']
        
        # Extract beat_frames from beat_times
        beat_frames = self._extract_beat_frames(beat_times, chart_features)
        
        # Create sub-beat grid (48 sub-beats per beat)
        sub_beat_frames = self._create_sub_beat_grid(beat_frames, chart_features)
        sub_beat_durations = np.diff(sub_beat_frames)
        
        # Extract features at sub-beat-aligned points
        # Use sub_beat_frames[:-1] as frame_starts (all except the last frame which is the end)
        frame_starts = sub_beat_frames[:-1]
        
        # Extract pitch features (F0 and chroma)
        f0_values, chroma_values = self._extract_pitch_features(chart_features, frame_starts, sub_beat_durations)
        
        # Extract MFCC features
        mfcc_values = self._extract_mfcc_features(chart_features, frame_starts, sub_beat_durations)

        # Create feature matrix
        feature_matrix = self._create_feature_matrix(
            sub_beat_frames, f0_values, chroma_values, mfcc_values
        )

        # Create metadata
        metadata = {
            'n_beats': len(beat_frames),
            'n_sub_beats': len(sub_beat_frames),
            'sub_beats_per_beat': 48,
            'pitch_method': self.pitch_method,
            'feature_names': self._get_feature_names()
        }
        
        return {
            'feature_matrix': feature_matrix,
            'metadata': metadata
        }

    def _create_feature_matrix(self, beat_frames: np.ndarray, f0_values: np.ndarray, chroma_values: np.ndarray, mfcc_values: np.ndarray) -> np.ndarray:
        """
        Create the final feature matrix.
        """
        # Ensure all arrays have the same length
        min_length = min(len(beat_frames), len(f0_values), len(chroma_values), len(mfcc_values))
        
        # Truncate arrays to the minimum length
        beat_frames = beat_frames[:min_length]
        f0_values = f0_values[:min_length]
        chroma_values = chroma_values[:min_length]
        mfcc_values = mfcc_values[:min_length]
        
        # Create feature matrix
        features = []
        
        features.append(beat_frames)
        features.append(f0_values)
        
        # Add chroma features
        for i in range(chroma_values.shape[1]):
            features.append(chroma_values[:, i])
        
        # Add MFCC features
        for i in range(mfcc_values.shape[1]):
            features.append(mfcc_values[:, i])
        
        feature_matrix = np.column_stack(features)
        
        return feature_matrix
    
    def _get_feature_names(self) -> List[str]:
        """Get list of feature names in the matrix."""
        names = ['sub_beat_frame']
        
        # Add pitch feature names
        pitch_names = ['f0', 'chroma']
        names.extend(pitch_names)
        
        # Add MFCC feature names
        mfcc_names = [f'mfcc_{i}' for i in range(13)]  # mfcc_0 through mfcc_12
        names.extend(mfcc_names)
        
        return names
    
    def _extract_beat_frames(self, beat_times: np.ndarray, chart_features: Dict[str, np.ndarray]) -> np.ndarray:
        """
        Convert beat_times to beat_frames using sample_rate and hop_length.
        
        Args:
            beat_times: Array of beat timestamps in seconds
            chart_features: Dictionary containing sample_rate and hop_length
            
        Returns:
            Array of beat frame indices
        """
        sample_rate = chart_features.get('sample_rate', 22050)
        hop_length = chart_features.get('hop_length', 256)
        
        if sample_rate is None or hop_length is None:
            raise ValueError("sample_rate and hop_length must be present in chart_features")
        
        # Convert time to frames using the formula: frame = time * sample_rate / hop_length
        beat_frames = np.round(beat_times * sample_rate / hop_length).astype(int)
        
        # Get the last frame of the song
        last_frame = chart_features.get('n_frames', 0) - 1  # Frame indices are 0-based
        
        # Add the last frame if it's not already the last beat frame
        if len(beat_frames) > 0 and beat_frames[-1] != last_frame:
            beat_frames = np.append(beat_frames, last_frame)
        
        return beat_frames
    
    def _create_sub_beat_grid(self, beat_frames: np.ndarray, chart_features: Dict[str, np.ndarray]) -> np.ndarray:
        """
        Create a sub-beat grid with 48 sub-beats per beat.
        
        Args:
            beat_frames: Array of beat frame indices
            chart_features: Dictionary containing sample_rate and hop_length
            
        Returns:
            Array of sub-beat frame indices
        """
        if len(beat_frames) < 2:
            return beat_frames
        
        sub_beat_frames = []
        sub_beats_per_beat = 48
        
        # Create sub-beats for each beat interval
        for i in range(len(beat_frames) - 1):
            start_frame = beat_frames[i]
            end_frame = beat_frames[i + 1]
            
            # Create evenly spaced sub-beats between start and end
            sub_beat_offsets = np.linspace(0, end_frame - start_frame, sub_beats_per_beat + 1)
            sub_beat_frames.extend(start_frame + sub_beat_offsets[:-1])  # Exclude the last one to avoid duplicates
        
        # Add the final beat frame
        sub_beat_frames.append(beat_frames[-1])
        
        return np.array(sub_beat_frames, dtype=int)
        

class AudioFeaturePreprocessor(AudioFeatureProcessorBase):
    """
    Preprocess raw audio features into onset-aligned format for chart generation.
    
    Converts the raw chart_features from AudioFeatureExtractor into a structured
    feature matrix where each row represents an onset with timing, pitch, and
    duration information.
    """
    
    def __init__(self,
                 pitch_method: str = 'f0',
                 duration_method: str = 'rms_energy',
                 use_mfcc: str = 'full'):
        """
        Initialize feature preprocessor.
        
        Args:
            pitch_method: Method for pitch representation
            duration_method: Method for duration representation
            use_mfcc: Whether to use MFCC features
        """
        self.duration_method = duration_method
        self.pitch_method = pitch_method
        self.use_mfcc = use_mfcc
        
        # Validate methods
        valid_duration_methods = ['rms_energy', 'voiced_probabilities']
        valid_pitch_methods = ['f0', 'chroma', 'pitch_classes', 'midi_notes']
        
        if duration_method not in valid_duration_methods:
            raise ValueError(f"duration_method must be one of {valid_duration_methods}")
        if pitch_method not in valid_pitch_methods:
            raise ValueError(f"pitch_method must be one of {valid_pitch_methods}")
    
    def preprocess_features(self, chart_features: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        """
        Preprocess raw chart features into onset-aligned format.
        
        Args:
            chart_features: Raw features from AudioFeatureExtractor
            
        Returns:
            Dictionary containing:
            - feature_matrix: Onset-aligned feature matrix
            - metadata: Additional preprocessing info
        """
        # Extract timing information
        onset_times = chart_features['onset_times']
        onset_frames = chart_features['onset_frames']
        
        if len(onset_frames) == 0:
            return self._empty_result()
        
        # Calculate durations
        durations_in_frames, durations_in_time = self._calculate_durations(chart_features, self.duration_method)
        
        # Extract pitch information based on method
        f0_values, chroma_values = self._extract_pitch_features(chart_features, onset_frames, durations_in_frames)
                
        # Extract additional features
        mfcc_features = self._extract_mfcc_features(chart_features, onset_frames, durations_in_frames)
        
        # Create feature matrix
        feature_matrix = self._create_feature_matrix(
            onset_times, f0_values, chroma_values, durations_in_time, mfcc_features
        )
        
        # Create metadata
        metadata = {
            'n_onsets': len(onset_times),
            'duration_method': self.duration_method,
            'pitch_method': self.pitch_method,
            'use_mfcc': self.use_mfcc,
            'feature_names': self._get_feature_names()
        }
        
        return {
            'feature_matrix': feature_matrix,
            'metadata': metadata
        }

    def _get_feature_segments_by_onset_frames(self, onset_frames: np.ndarray, feature_data: np.ndarray) -> List[np.ndarray]:
        """
        Get the segments of feature data for each onset frame.
        """
        feature_segments = []
        for i in range(len(onset_frames)):
            onset_frame = onset_frames[i]
            if i == len(onset_frames) - 1:
                segment = feature_data[onset_frame:]
            else:
                next_onset_frame = onset_frames[i + 1]
                segment = feature_data[onset_frame:next_onset_frame]
            feature_segments.append(segment)
        return feature_segments

    def _frame_to_time(self, frame: int, hop_length: int, sample_rate: int) -> float:
        """
        Convert a frame index to a time in seconds.
        """
        return frame * hop_length / sample_rate

    def _calculate_durations(self, chart_features: Dict[str, np.ndarray], feature_type: str) -> np.ndarray:
        """
        Calculate durations based on RMS energy dropoff or voiced probabilities.
        
        For each onset_frame, look at feature data from that onset_frame until the next onset_frame,
        and determine the frame where the feature data has the most significant dropoff without 
        coming back up after.
        
        Args:
            onset_frames: Array of onset frame indices
            chart_features: Raw chart features
            
        Returns:
            Array of durations in frames
            Array of durations in time
            
        Raises:
            ValueError: If feature data is not available
        """
        feature_data = chart_features[feature_type]
        if len(feature_data) == 0:
            raise ValueError(f"{feature_type} data not found in chart_features or is empty")
        
        onset_frames = chart_features['onset_frames']
        
        # Get audio parameters for time conversion
        hop_length = chart_features['hop_length']
        sample_rate = chart_features['sample_rate']

        durations_in_frames = []
        durations_in_time = []
        feature_segments = self._get_feature_segments_by_onset_frames(onset_frames, feature_data)
        
        # Process each onset
        for i in range(len(onset_frames)):
                            
            if feature_type == 'rms_energy':
                normalized_feature_segment = feature_segments[i] / np.max(feature_segments[i])
            else:
                # Potentially normalize or log scale?
                normalized_feature_segment = feature_segments[i]

            # Find the most significant dropoff point
            dropoff_frame = self._find_significant_dropoff_frame(normalized_feature_segment, onset_frames[i])
            frame_duration = dropoff_frame - onset_frames[i]
            time_duration = self._frame_to_time(frame_duration, hop_length, sample_rate)
            
            durations_in_frames.append(frame_duration)
            durations_in_time.append(time_duration)
        
        return np.array(durations_in_frames), np.array(durations_in_time)
    
    def _find_significant_dropoff_frame(self, segment: np.ndarray, onset_frame: int) -> int:
        """
        Find where the signal drops to noise level by looking backwards from the end.
        
        Args:
            segment: Values for the segment
            onset_frame: The onset frame (for reference)
            
        Returns:
            The frame index of the dropoff point
        """
        if len(segment) == 0:
            return 1  # Minimum duration fallback (1 frame)
        
        threshold = 0.7  # Increased from 0.5 to be more sensitive to dropoffs

        # Find where the signal drops to noise level
        for i in range(len(segment) - 1, -1, -1):
            if segment[i] > threshold:
                return onset_frame + i
        
        # If no clear dropoff found, use full duration
        return onset_frame + len(segment)
    
    def _create_feature_matrix(self, onset_times: np.ndarray, f0_values: np.ndarray, chroma_values: np.ndarray,
                              durations: np.ndarray, mfcc_features: np.ndarray) -> np.ndarray:
        """
        Create the final feature matrix.
        
        Args:
            onset_times: Onset times
            f0_values: F0 values
            chroma_values: Chroma values
            durations: Note durations
            mfcc_features: MFCC features
            
        Returns:
            Feature matrix with shape (n_onsets, n_features)
        """
        n_onsets = len(onset_times)
        
        # Create feature matrix
        features = []
        
        features.append(onset_times)
        features.append(f0_values)
        features.append(durations)
        
        for i in range(chroma_values.shape[1]):
            features.append(chroma_values[:, i])
        
        for i in range(mfcc_features.shape[1]):
            features.append(mfcc_features[:, i])
        
        feature_matrix = np.column_stack(features)
        
        return feature_matrix
    
    def _get_feature_names(self) -> List[str]:
        """Get list of feature names in the matrix."""
        names = ['onset_time', 'f0', 'duration']
        
        # Add chroma feature names
        chroma_names = [f'chroma_{i}' for i in range(12)]  # chroma_0 through chroma_11
        names.extend(chroma_names)
        
        # Add MFCC feature names
        mfcc_names = [f'mfcc_{i}' for i in range(13)]  # mfcc_0 through mfcc_12
        names.extend(mfcc_names)
        
        return names
    
    def _empty_result(self) -> Dict[str, np.ndarray]:
        """Return empty result when no onsets are found."""
        return {
            'feature_matrix': np.empty((0, 28)),  # 28 features total: timing + pitch + duration + 12 chroma + 13 mfcc
            'onset_times': np.array([]),
            'durations': np.array([]),
            'metadata': {
                'n_onsets': 0,
                'pitch_method': self.pitch_method,
                'duration_method': self.duration_method,
                'feature_names': self._get_feature_names()
            }
        }
    
    def save_matrix(self, feature_matrix: np.ndarray, 
                          output_path: Union[str, Path]) -> None:
        """
        Save preprocessed features to file.
        
        Args:
            preprocessed_features: Preprocessed features
            output_path: Path to save features
        """
        import pickle
        
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_path, 'wb') as f:
            pickle.dump(feature_matrix, f)
    
    def load_matrix(self, features_path: Union[str, Path]) -> Dict[str, np.ndarray]:
        """
        Load preprocessed features from file.
        
        Args:
            features_path: Path to features file
            
        Returns:
            Dictionary of preprocessed features
        """
        import pickle
        
        features_path = Path(features_path)
        if not features_path.exists():
            raise FileNotFoundError(f"Features file not found: {features_path}")
        
        with open(features_path, 'rb') as f:
            return pickle.load(f)
