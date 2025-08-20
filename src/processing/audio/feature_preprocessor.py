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
        durations = self._calculate_durations(onset_frames, chart_features)
        
        # Extract pitch information based on method
        pitch_features = self._extract_pitch_features(chart_features)
        
        # Extract voiced information
        voiced_features = self._extract_voiced_features(chart_features)
        
        # Extract additional features
        mfcc_features = self._extract_mfcc_features(chart_features)
        rms_features = self._extract_rms_features(chart_features)
        
        # Create feature matrix
        feature_matrix = self._create_feature_matrix(
            onset_times, onset_strength, durations, pitch_features, 
            voiced_features, mfcc_features, rms_features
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
            'durations': durations,
            'metadata': metadata
        }

    def _calculate_durations(self, onset_frames: np.ndarray,
                                    chart_features: Dict[str, np.ndarray]) -> np.ndarray:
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
        
        # Get audio parameters for time conversion
        hop_length = chart_features['n_frames']
        sample_rate = chart_features['sample_rate']

        durations = []
        
        # Process each onset (except the last one)
        for i in range(len(onset_frames) - 1):
            onset_frame = onset_frames[i]
            if i == len(onset_frames) - 1:
                segment_rms = rms_data[onset_frame:]
            else:
                next_onset_frame = onset_frames[i + 1]
                segment_rms = rms_data[onset_frame:next_onset_frame]
            
            # Find the most significant dropoff point
            dropoff_frame = self._find_significant_dropoff_frames(segment_rms, onset_frame)
            time_duration = (dropoff_frame + onset_frame) * hop_length / sample_rate
            durations.append(time_duration)
        
        return np.array(durations)
    
    def _find_significant_dropoff_frames(self, segment_rms: np.ndarray, onset_frame: int) -> int:
        """
        Find where the signal drops to noise level by looking backwards from the end.
        
        Args:
            segment_rms: RMS values for the segment
            onset_frame: The onset frame (for reference)
            
        Returns:
            The dropoff frame offset from onset_frame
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
                return i + 1
        
        # If no clear dropoff found, use minimum duration
        return max(1, len(segment_rms))

    def _extract_pitch_features(self, chart_features: Dict[str, np.ndarray]) -> np.ndarray:
        """
        Extract pitch features based on the selected method.
        
        Args:
            chart_features: Raw chart features
            
        Returns:
            Array of pitch features for each onset
        """
        if self.pitch_method == 'f0':
            return self._extract_f0_features(chart_features)
        elif self.pitch_method == 'chroma':
            return self._extract_chroma_features(chart_features)
        elif self.pitch_method == 'pitch_classes':
            return self._extract_pitch_class_features(chart_features)
        elif self.pitch_method == 'midi_notes':
            return self._extract_midi_features(chart_features)
        else:
            raise ValueError(f"Unknown pitch method: {self.pitch_method}")
    
    def _extract_f0_features(self, chart_features: Dict[str, np.ndarray]) -> np.ndarray:
        """Extract F0-based pitch features."""
        f0 = chart_features.get('f0', [])
        if len(f0) == 0:
            return np.zeros(len(chart_features['onset_times']))
        
        # Interpolate F0 values to onset times
        onset_times = chart_features['onset_times']
        f0_times = np.arange(len(f0)) * 256 / 48000  # Convert frames to time
        
        # Interpolate F0 to onset times
        f0_at_onsets = np.interp(onset_times, f0_times, f0)
        
        # Convert to MIDI note numbers for easier processing
        midi_notes = 12 * np.log2(f0_at_onsets / 440.0) + 69
        midi_notes = np.clip(midi_notes, 0, 127)  # Valid MIDI range
        
        return midi_notes
    
    def _extract_chroma_features(self, chart_features: Dict[str, np.ndarray]) -> np.ndarray:
        """Extract chroma-based pitch features."""
        chroma = chart_features.get('chroma', [])
        if len(chroma) == 0:
            return np.zeros(len(chart_features['onset_times']))
        
        # Interpolate chroma to onset times
        onset_times = chart_features['onset_times']
        chroma_times = np.arange(chroma.shape[1]) * 256 / 48000
        
        # For each onset, get the dominant chroma
        dominant_chroma = []
        for onset_time in onset_times:
            # Find closest frame
            frame_idx = int(onset_time * 48000 / 256)
            frame_idx = np.clip(frame_idx, 0, chroma.shape[1] - 1)
            
            # Get dominant chroma bin
            chroma_frame = chroma[:, frame_idx]
            dominant_idx = np.argmax(chroma_frame)
            dominant_chroma.append(dominant_idx)
        
        return np.array(dominant_chroma)
    
    def _extract_pitch_class_features(self, chart_features: Dict[str, np.ndarray]) -> np.ndarray:
        """Extract pitch class features."""
        pitch_classes = chart_features.get('pitch_classes', [])
        if len(pitch_classes) == 0:
            return np.zeros(len(chart_features['onset_times']))
        
        # Interpolate to onset times
        onset_times = chart_features['onset_times']
        pitch_times = np.arange(len(pitch_classes)) * 256 / 48000
        
        pitch_at_onsets = np.interp(onset_times, pitch_times, pitch_classes)
        return pitch_at_onsets
    
    def _extract_midi_features(self, chart_features: Dict[str, np.ndarray]) -> np.ndarray:
        """Extract MIDI note features."""
        midi_notes = chart_features.get('midi_notes', [])
        if len(midi_notes) == 0:
            return np.zeros(len(chart_features['onset_times']))
        
        # Interpolate to onset times
        onset_times = chart_features['onset_times']
        midi_times = np.arange(len(midi_notes)) * 256 / 48000
        
        midi_at_onsets = np.interp(onset_times, midi_times, midi_notes)
        return np.clip(midi_at_onsets, 0, 127)
    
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
        
        if len(voiced_data) == 0:
            return np.zeros(len(chart_features['onset_times']))
        
        # Interpolate to onset times
        onset_times = chart_features['onset_times']
        voiced_times = np.arange(len(voiced_data)) * 256 / 48000
        
        voiced_at_onsets = np.interp(onset_times, voiced_times, voiced_data)
        return voiced_at_onsets
    
    def _extract_mfcc_features(self, chart_features: Dict[str, np.ndarray]) -> np.ndarray:
        """Extract MFCC features for harmonics."""
        mfcc = chart_features.get('mfcc', [])
        if len(mfcc) == 0:
            return np.zeros((len(chart_features['onset_times']), 13))  # Default 13 MFCCs
        
        # Interpolate MFCC to onset times
        onset_times = chart_features['onset_times']
        mfcc_times = np.arange(mfcc.shape[1]) * 256 / 48000
        
        mfcc_at_onsets = []
        for onset_time in onset_times:
            # Find closest frame
            frame_idx = int(onset_time * 48000 / 256)
            frame_idx = np.clip(frame_idx, 0, mfcc.shape[1] - 1)
            
            mfcc_at_onsets.append(mfcc[:, frame_idx])
        
        return np.array(mfcc_at_onsets)
    
    def _extract_rms_features(self, chart_features: Dict[str, np.ndarray]) -> np.ndarray:
        """Extract RMS energy features."""
        rms_energy = chart_features.get('rms_energy', [])
        if len(rms_energy) == 0:
            return np.zeros(len(chart_features['onset_times']))
        
        # Interpolate to onset times
        onset_times = chart_features['onset_times']
        rms_times = np.arange(len(rms_energy)) * 256 / 48000
        
        rms_at_onsets = np.interp(onset_times, rms_times, rms_energy)
        return rms_at_onsets
    
    def _create_feature_matrix(self, onset_times: np.ndarray, onset_strength: np.ndarray,
                             durations: np.ndarray, pitch_features: np.ndarray,
                             voiced_features: np.ndarray, mfcc_features: np.ndarray,
                             rms_features: np.ndarray) -> np.ndarray:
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
            
        Returns:
            Feature matrix with shape (n_onsets, n_features)
        """
        n_onsets = len(onset_times)
        
        # Interpolate onset strength to onset times
        onset_strength_times = np.arange(len(onset_strength)) * 256 / 48000
        onset_strength_at_onsets = np.interp(onset_times, onset_strength_times, onset_strength)
        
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
