"""
Feature preprocessing for guitar chart generation.
Converts raw audio features into onset-aligned format with calculated durations.
"""

import numpy as np
from typing import Dict, List, Tuple, Union, Optional
from pathlib import Path


class AudioFeaturePreprocessor:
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
        f0_values, chroma_values = self._extract_pitch_features(chart_features, durations_in_frames)
                
        # Extract additional features
        mfcc_features = self._extract_mfcc_features(chart_features, durations_in_frames)
        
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

    def _extract_feature_by_duration(self, feature_data: np.ndarray, onset_frames: np.ndarray, frame_durations: np.ndarray) -> List[np.ndarray]:
        """
        Extract features by duration.
        
        Handles both 1D arrays (time series) and 2D arrays (features x time).
        
        Args:
            feature_data: Feature array (1D or 2D)
            onset_frames: Array of onset frame indices
            frame_durations: Array of durations in frames
            
        Returns:
            List of feature segments
        """
        
        feature_segments = []
        for i in range(len(onset_frames)):
            start_frame = onset_frames[i]
            end_frame = min(start_frame + frame_durations[i], feature_data.shape[-1])
            
            if feature_data.ndim == 1:
                # 1D array: slice along time dimension
                feature_segment = feature_data[start_frame:end_frame]
            else:
                # 2D array: slice along time dimension (last axis)
                feature_segment = feature_data[:, start_frame:end_frame]
            
            feature_segments.append(feature_segment)
            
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

    def _extract_pitch_features(self, chart_features: Dict[str, np.ndarray], frame_durations: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Extract chroma-based pitch features."""
        f0 = chart_features['f0']
        chroma = chart_features['chroma']
        onset_frames = chart_features['onset_frames']

        # Extract F0 features (1D array)
        f0_segments = self._extract_feature_by_duration(f0, onset_frames, frame_durations)
        f0_mean_values = np.array([np.nanmean(seg) for seg in f0_segments])
        
        # Extract chroma features (2D array: features x time)
        chroma_segments = self._extract_feature_by_duration(chroma, onset_frames, frame_durations)
        chroma_mean_values = []
        for seg in chroma_segments:
            if seg.ndim == 2:
                chroma_mean_values.append(np.mean(seg, axis=1))
            else:
                chroma_mean_values.append(seg)
        chroma_mean_values = np.array(chroma_mean_values)

        return f0_mean_values, chroma_mean_values
    
    def _extract_mfcc_features(self, chart_features: Dict[str, np.ndarray], frame_durations: np.ndarray) -> np.ndarray:
        """Extract MFCC features for harmonics."""
        mfcc = chart_features['mfcc']
        onset_frames = chart_features['onset_frames']
        
        mfcc_segments = self._extract_feature_by_duration(mfcc, onset_frames, frame_durations)
        mfcc_mean_values = []
        for seg in mfcc_segments:
            if seg.ndim == 2:
                mfcc_mean_values.append(np.mean(seg, axis=1))
            else:
                mfcc_mean_values.append(seg)
        mfcc_mean_values = np.array(mfcc_mean_values)
        
        return mfcc_mean_values
        
    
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
