"""
Feature preprocessing for guitar chart generation.
Converts raw audio features into onset-aligned format with calculated durations.
"""

import numpy as np
from typing import Dict, List, Tuple, Union, Optional
from pathlib import Path


class FeaturePreprocessor:
    """
    Preprocess raw audio features into onset-aligned format for chart generation.
    
    Converts the raw chart_features from AudioFeatureExtractor into a structured
    feature matrix where each row represents an onset with timing, pitch, and
    duration information.
    """
    
    def __init__(self,
                 pitch_method: str = 'f0',    # 'f0', 'chroma', 'pitch_classes', or 'midi_notes'
                 voiced_method: str = 'voiced_probs'):  # 'voiced_probs' or 'voiced_flags'
        """
        Initialize feature preprocessor.
        
        Args:
            pitch_method: Method for pitch representation
            voiced_method: Method for voiced/unvoiced detection
        """
        self.pitch_method = pitch_method
        self.voiced_method = voiced_method
        
        # Validate methods
        valid_pitch_methods = ['f0', 'chroma', 'pitch_classes', 'midi_notes']
        valid_voiced_methods = ['voiced_probs', 'voiced_flags']
        
        if pitch_method not in valid_pitch_methods:
            raise ValueError(f"pitch_method must be one of {valid_pitch_methods}")
        if voiced_method not in valid_voiced_methods:
            raise ValueError(f"voiced_method must be one of {valid_voiced_methods}")
    
    def preprocess_features(self, chart_features: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        """
        Preprocess raw chart features into onset-aligned format.
        
        Args:
            chart_features: Raw features from AudioFeatureExtractor
            
        Returns:
            Dictionary containing:
            - feature_matrix: Onset-aligned feature matrix
            - onset_times: Onset times
            - durations: Calculated note durations
            - metadata: Additional preprocessing info
        """
        # Extract timing information
        onset_times = chart_features['onset_times']
        onset_frames = chart_features['onset_frames']
        onset_strength = chart_features['onset_strength']
        
        if len(onset_frames) == 0:
            return self._empty_result()
        
        # Calculate durations
        durations_in_frames, durations_in_time = self._calculate_durations(chart_features)
        
        # Extract pitch information based on method
        pitch_features = self._extract_pitch_features(chart_features, durations_in_frames)
        
        # Extract voiced information
        voiced_features = self._extract_voiced_features(chart_features)
        
        # Extract additional features
        mfcc_features = self._extract_mfcc_features(chart_features)
        rms_features = self._extract_rms_features(chart_features)
        
        # Create feature matrix
        feature_matrix = self._create_feature_matrix(
            onset_times, onset_strength, durations_in_time, pitch_features, 
            voiced_features, mfcc_features, rms_features, onset_frames
        )
        
        # Create metadata
        metadata = {
            'n_onsets': len(onset_times),
            'pitch_method': self.pitch_method,
            'voiced_method': self.voiced_method,
            'feature_names': self._get_feature_names()
        }
        
        return {
            'feature_matrix': feature_matrix,
            'onset_times': onset_times,
            'durations': durations_in_time,
            'metadata': metadata
        }

    def _get_feature_segments_by_onset_frames(self, onset_frames: np.ndarray, feature_data: np.ndarray) -> np.ndarray:
        """
        Get the segments of feature data for each onset frame.
        """
        feature_segments = []
        for i in range(len(onset_frames) - 1):
            onset_frame = onset_frames[i]
            last_onset = i == len(onset_frames) - 1
            if last_onset:
                segment = feature_data[onset_frame:]
            else:
                next_onset_frame = onset_frames[i + 1]
                segment = feature_data[onset_frame:next_onset_frame]
            feature_segments.append(segment)
        return np.array(feature_segments)

    def _extract_feature_by_duration(self, feature_data: np.ndarray, onset_frames: np.ndarray, frame_durations: np.ndarray) -> np.ndarray:
        """
        Extract features by duration.
        """
        
        feature_segments = []
        for i in range(len(onset_frames) - 1):
            feature_segment = feature_data[onset_frames[i]:onset_frames[i] + frame_durations[i]]
            feature_segments.append(feature_segment)
            
        return np.array(feature_segments)

    def _frame_to_time(self, frame: int, hop_length: int, sample_rate: int) -> float:
        """
        Convert a frame index to a time in seconds.
        """
        return frame * hop_length / sample_rate

    def _calculate_durations(self, chart_features: Dict[str, np.ndarray]) -> np.ndarray:
        """
        Calculate durations based on RMS energy dropoff.
        
        For each onset_frame, look at RMS data from that onset_frame until the next onset_frame,
        and determine the frame where the RMS data has the most significant dropoff without 
        coming back up after. Duration = (dropoff_frame - onset_frame) * hop_length / sample_rate.
        
        For the last onset_frame, perform the dropoff calculation between that onset_frame 
        and the end of the song.
        
        Args:
            onset_frames: Array of onset frame indices
            chart_features: Raw chart features
            
        Returns:
            Array of durations
            
        Raises:
            ValueError: If RMS energy data is not available
        """
        rms_data = chart_features.get('rms_energy', [])
        if len(rms_data) == 0:
            raise ValueError("RMS energy data not found in chart_features or is empty")
        
        onset_frames = chart_features['onset_frames']
        
        # Get audio parameters for time conversion
        hop_length = chart_features['n_frames']
        sample_rate = chart_features['sample_rate']

        durations_in_frames = []
        durations_in_time = []
        rms_segments = self._get_feature_segments_by_onset_frames(onset_frames, rms_data)
        
        # Process each onset (except the last one)
        for i in range(len(onset_frames) - 1):
            
            # Find the most significant dropoff point
            dropoff_frame = self._find_significant_dropoff_frame(rms_segments[i])
            frame_duration = dropoff_frame - onset_frames[i]
            time_duration = self._frame_to_time(frame_duration, hop_length, sample_rate)
            
            durations_in_frames.append(frame_duration)
            durations_in_time.append(time_duration)
        
        return np.array(durations_in_frames), np.array(durations_in_time)
    
    def _find_significant_dropoff_frame(self, segment_rms: np.ndarray, onset_frame: int) -> int:
        """
        Find where the signal drops to noise level by looking backwards from the end.
        
        Args:
            segment_rms: RMS values for the segment
            onset_frame: The onset frame (for reference)
            
        Returns:
            The frame index of the dropoff point
        """
        if len(segment_rms) == 0:
            return 1  # Minimum duration fallback (1 frame)
        
        # Find the peak RMS value in the segment
        peak_idx = np.argmax(segment_rms)
        peak_value = segment_rms[peak_idx]
        
        # Calculate adaptive threshold based on peak value
        if peak_value > 0.1:  # Loud sound
            threshold_ratio = 0.3
        elif peak_value > 0.05:  # Medium sound
            threshold_ratio = 0.4
        else:  # Quiet sound
            threshold_ratio = 0.6
        
        threshold = peak_value * threshold_ratio

        # Find where the signal drops to noise level
        for i in range(len(segment_rms) - 1, -1, -1):
            if segment_rms[i] > threshold:
                return onset_frame + i
        
        # If no clear dropoff found, use full duration
        return onset_frame + len(segment_rms)

    def _extract_pitch_features(self, chart_features: Dict[str, np.ndarray], frame_durations: np.ndarray) -> np.ndarray:
        """
        Extract pitch features based on the selected method.
        
        Args:
            chart_features: Raw chart features
            
        Returns:
            Array of pitch features for each onset
        """
        if self.pitch_method == 'f0':
            return self._extract_f0_features(chart_features, frame_durations)
        elif self.pitch_method == 'chroma':
            return self._extract_chroma_features(chart_features, frame_durations)
        elif self.pitch_method == 'pitch_classes':
            return self._extract_pitch_class_features(chart_features, frame_durations)
        elif self.pitch_method == 'midi_notes':
            return self._extract_midi_features(chart_features, frame_durations)
        else:
            raise ValueError(f"Unknown pitch method: {self.pitch_method}")
    
    def _extract_f0_features(self, chart_features: Dict[str, np.ndarray], frame_durations: np.ndarray) -> np.ndarray:
        """Extract F0-based pitch features."""
        f0 = chart_features.get('f0', [])
        onset_frames = chart_features['onset_frames']

        f0_segments = self._extract_feature_by_duration(f0, onset_frames, frame_durations)
        f0_mean_values = np.mean(f0_segments, axis=1)

        return f0_mean_values
    
    def _extract_chroma_features(self, chart_features: Dict[str, np.ndarray], frame_durations: np.ndarray) -> np.ndarray:
        """Extract chroma-based pitch features."""
        chroma = chart_features['chroma']
        onset_frames = chart_features['onset_frames']
        
        chroma_segments = self._extract_feature_by_duration(chroma, onset_frames, frame_durations)
        chroma_mean_values = np.mean(chroma_segments, axis=1)

        return chroma_mean_values
    
    def _extract_pitch_class_features(self, chart_features: Dict[str, np.ndarray], frame_durations: np.ndarray) -> np.ndarray:
        """Extract pitch class features."""
        pitch_classes = chart_features['pitch_classes']
        onset_frames = chart_features['onset_frames']
        
        # Get pitch class duration segments for each onset
        pitch_class_segments = self._extract_feature_by_duration(pitch_classes, onset_frames, frame_durations)
        
        # Condense segments into mean values using np.mean
        condensed_pitch_classes = [np.mean(segment, axis=0) for segment in pitch_class_segments]
        
        return np.array(condensed_pitch_classes)
    
    def _extract_midi_features(self, chart_features: Dict[str, np.ndarray], frame_durations: np.ndarray) -> np.ndarray:
        """Extract MIDI note features."""
        midi_notes = chart_features['midi_notes']
        onset_frames = chart_features['onset_frames']
        
        # Get MIDI note segments for each onset
        midi_segments = self._extract_feature_by_duration(midi_notes, onset_frames, frame_durations)
        midi_mean_values = np.mean(midi_segments, axis=1)
        
        return np.array(midi_mean_values)

    def _extract_voiced_features(self, chart_features: Dict[str, np.ndarray]) -> np.ndarray:
        """
        Extract voiced/unvoiced features based on the selected method.
        
        Args:
            chart_features: Raw chart features
            
        Returns:
            Array of voiced features for each onset
        """
        if self.voiced_method == 'voiced_probs':
            voiced_data = chart_features.get('voiced_probs', [])
        else:  # voiced_flags
            voiced_data = chart_features.get('voiced_flags', [])
        
        onset_frames = chart_features.get('onset_frames', [])
        
        if len(voiced_data) == 0 or len(onset_frames) == 0:
            return np.zeros(len(onset_frames))
        
        # Get voiced values at onset frames
        voiced_at_onsets = []
        for frame_idx in onset_frames:
            if frame_idx < len(voiced_data):
                voiced_at_onsets.append(voiced_data[frame_idx])
            else:
                voiced_at_onsets.append(0.0)  # Fallback for out-of-bounds frames
        
        return np.array(voiced_at_onsets)
    
    def _extract_mfcc_features(self, chart_features: Dict[str, np.ndarray]) -> np.ndarray:
        """Extract MFCC features for harmonics."""
        mfcc = chart_features.get('mfcc', [])
        onset_frames = chart_features.get('onset_frames', [])
        
        if len(mfcc) == 0 or len(onset_frames) == 0:
            return np.zeros((len(onset_frames), 13))  # Default 13 MFCCs
        
        # Get MFCC values at onset frames
        mfcc_at_onsets = []
        for frame_idx in onset_frames:
            if frame_idx < mfcc.shape[1]:
                mfcc_at_onsets.append(mfcc[:, frame_idx])
            else:
                # Fallback for out-of-bounds frames - use zeros
                mfcc_at_onsets.append(np.zeros(mfcc.shape[0]))
        
        return np.array(mfcc_at_onsets)
    
    def _extract_rms_features(self, chart_features: Dict[str, np.ndarray]) -> np.ndarray:
        """Extract RMS energy features."""
        rms_energy = chart_features.get('rms_energy', [])
        onset_frames = chart_features.get('onset_frames', [])
        
        if len(rms_energy) == 0 or len(onset_frames) == 0:
            return np.zeros(len(onset_frames))
        
        # Get RMS values at onset frames
        rms_at_onsets = []
        for frame_idx in onset_frames:
            if frame_idx < len(rms_energy):
                rms_at_onsets.append(rms_energy[frame_idx])
            else:
                rms_at_onsets.append(0.0)  # Fallback for out-of-bounds frames
        
        return np.array(rms_at_onsets)
    
    def _create_feature_matrix(self, onset_times: np.ndarray, onset_strength: np.ndarray,
                              durations: np.ndarray, pitch_features: np.ndarray,
                              voiced_features: np.ndarray, mfcc_features: np.ndarray,
                              rms_features: np.ndarray, onset_frames: np.ndarray) -> np.ndarray:
        """
        Create the final feature matrix.
        
        Args:
            onset_times: Onset times
            onset_strength: Onset strength values
            durations: Note durations
            pitch_features: Pitch features
            voiced_features: Voiced/unvoiced features
            mfcc_features: MFCC features
            rms_features: RMS energy features
            onset_frames: Onset frame indices
            
        Returns:
            Feature matrix with shape (n_onsets, n_features)
        """
        n_onsets = len(onset_times)
        
        # Get onset strength values at onset frames
        onset_strength_at_onsets = []
        for frame_idx in onset_frames:
            if frame_idx < len(onset_strength):
                onset_strength_at_onsets.append(onset_strength[frame_idx])
            else:
                onset_strength_at_onsets.append(0.0)  # Fallback for out-of-bounds frames
        
        onset_strength_at_onsets = np.array(onset_strength_at_onsets)
        
        # Create feature matrix
        features = []
        
        # Timing features
        features.append(onset_times)  # onset_time
        features.append(onset_strength_at_onsets)  # onset_strength
        features.append(durations)  # duration
        
        # Pitch features
        features.append(pitch_features)  # pitch
        
        # Voiced features
        features.append(voiced_features)  # voiced
        
        # MFCC features (flatten if multiple dimensions)
        if mfcc_features.ndim > 1:
            mfcc_flat = mfcc_features.reshape(n_onsets, -1)
        else:
            mfcc_flat = mfcc_features.reshape(n_onsets, 1)
        
        for i in range(mfcc_flat.shape[1]):
            features.append(mfcc_flat[:, i])
        
        # RMS features
        features.append(rms_features)  # rms
        
        # Stack all features
        feature_matrix = np.column_stack(features)
        
        return feature_matrix
    
    def _get_feature_names(self) -> List[str]:
        """Get list of feature names in the matrix."""
        names = ['onset_time', 'onset_strength', 'duration', 'pitch', 'voiced']
        
        # Add MFCC feature names
        mfcc_names = [f'mfcc_{i}' for i in range(13)]  # Assuming 13 MFCCs
        names.extend(mfcc_names)
        
        names.append('rms')
        
        return names
    
    def _empty_result(self) -> Dict[str, np.ndarray]:
        """Return empty result when no onsets are found."""
        return {
            'feature_matrix': np.empty((0, 17)),  # 17 features total
            'onset_times': np.array([]),
            'durations': np.array([]),
            'metadata': {
                'n_onsets': 0,
                'pitch_method': self.pitch_method,
                'voiced_method': self.voiced_method,
                'duration_method': self.duration_method,
                'feature_names': self._get_feature_names()
            }
        }
    
    def save_preprocessed_features(self, preprocessed_features: Dict[str, np.ndarray], 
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
            pickle.dump(preprocessed_features, f)
    
    def load_preprocessed_features(self, features_path: Union[str, Path]) -> Dict[str, np.ndarray]:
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
