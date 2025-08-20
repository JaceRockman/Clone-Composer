"""
Optimized audio feature extraction for guitar chart generation.
Focuses on features most relevant to Clone Hero chart creation.
"""

import pickle
from pathlib import Path
from typing import Dict, List, Tuple, Union, Optional

import librosa
import soundfile as sf
import numpy as np


class AudioFeatureExtractor:
    """Extract chart-relevant features: timing, pitch, and duration for guitar chart generation."""
    
    def __init__(self, 
                 sample_rate: int = 48000,  # Higher sample rate for better pitch detection
                 hop_length: int = 256):    # Smaller hop for better temporal resolution
        """
        Initialize chart-optimized feature extractor.
        
        Args:
            sample_rate: Target sample rate for audio
            hop_length: Number of samples between successive frames
        """
        self.sample_rate = sample_rate
        self.hop_length = hop_length
    
    def load_audio(self, audio_path: Union[str, Path]) -> Tuple[np.ndarray, int]:
        """
        Load audio file.
        
        Args:
            audio_path: Path to audio file
            
        Returns:
            Tuple of (audio_data, sample_rate)
        """
        audio_path = Path(audio_path)
        if not audio_path.exists():
            raise FileNotFoundError(f"Audio file not found: {audio_path}")
        
        # Load audio at original sample rate first
        y, sample_rate_original = librosa.load(str(audio_path), sr=None, mono=True)
        
        # Resample to target sample rate if different
        if sample_rate_original != self.sample_rate:
            y = librosa.resample(y, orig_sr=sample_rate_original, target_sr=self.sample_rate)
        
        return y, self.sample_rate
    
    def extract_timing_features(self, y: np.ndarray) -> Dict[str, np.ndarray]:
        """
        Extract timing features critical for chart generation.
        
        Args:
            y: Audio time series
            
        Returns:
            Dictionary with timing information
        """
        features = {}
        
        # 1. Onset detection (CRITICAL for note timing)
        onset_strength = librosa.onset.onset_strength(
            y=y, sr=self.sample_rate, hop_length=self.hop_length,
            aggregate=np.median, fmax=8000, n_mels=256
        )
        
        # Detect onsets with backtracking for better precision
        onset_frames = librosa.onset.onset_detect(
            onset_envelope=onset_strength, sr=self.sample_rate, 
            hop_length=self.hop_length, backtrack=True, pre_max=20, post_max=20,
            pre_avg=100, post_avg=100, delta=0.2, wait=0
        )
        
        onset_times = librosa.frames_to_time(onset_frames, sr=self.sample_rate, hop_length=self.hop_length)
        
        # 2. Beat tracking (IMPORTANT for BPM and rhythm)
        tempo, beats = librosa.beat.beat_track(
            onset_envelope=onset_strength, sr=self.sample_rate, 
            hop_length=self.hop_length, start_bpm=120.0
        )
        
        beat_times = librosa.frames_to_time(beats, sr=self.sample_rate, hop_length=self.hop_length)
        
        # 3. Tempo changes (HELPFUL for variable BPM songs)
        tempo_changes = librosa.feature.rhythm.tempo(
            onset_envelope=onset_strength, sr=self.sample_rate, 
            hop_length=self.hop_length, aggregate=None
        )
        
        features.update({
            'onset_strength': onset_strength,
            'onset_frames': onset_frames,
            'onset_times': onset_times,
            'tempo': tempo,
            'beat_times': beat_times,
            'tempo_changes': tempo_changes
        })
        
        return features
    
    def extract_pitch_features(self, y: np.ndarray) -> Dict[str, np.ndarray]:
        """
        Extract pitch features essential for fret selection.
        
        Args:
            y: Audio time series
            
        Returns:
            Dictionary with pitch information
        """
        features = {}
        
        # 1. pYIN pitch detection (CRITICAL for fret mapping)
        # Use lower resolution parameters for better confidence on clean guitar audio
        f0, voiced_flags, voiced_probs = librosa.pyin(
            y, 
            fmin=librosa.note_to_hz('E2'),  # 82 Hz - lowest guitar string
            fmax=librosa.note_to_hz('E6'),  # 1319 Hz - highest practical guitar
            sr=self.sample_rate,
            hop_length=512,  # Larger hop for better confidence
            frame_length=4096,  # Larger frame for better frequency resolution
            pad_mode='constant'
        )
        
        # 2. Chroma features (ESSENTIAL for pitch class mapping)
        chroma = librosa.feature.chroma_cqt(
            y=y, sr=self.sample_rate, hop_length=self.hop_length,
            n_chroma=12, n_octaves=7, bins_per_octave=36
        )
        
        # 3. MIDI note conversion
        midi_notes = librosa.hz_to_midi(f0)
        
        # 4. Pitch class features (simplified chroma)
        pitch_classes = np.zeros((len(f0), 12))
        for i, freq in enumerate(f0):
            if not np.isnan(freq) and voiced_probs[i] > 0.5:
                # Convert frequency to pitch class (0-11)
                midi_note = librosa.hz_to_midi(freq)
                if not np.isnan(midi_note):
                    pitch_class = int(round(midi_note)) % 12
                    pitch_classes[i, pitch_class] = voiced_probs[i]
        
        features.update({
            'f0': f0,
            'voiced_flags': voiced_flags,
            'voiced_probs': voiced_probs,
            'midi_notes': midi_notes,
            'chroma': chroma,
            'pitch_classes': pitch_classes
        })
        
        return features
    
    def extract_duration_features(self, y: np.ndarray) -> Dict[str, np.ndarray]:
        """
        Extract duration and timbre features for note length determination.
        
        Args:
            y: Audio time series
            
        Returns:
            Dictionary with duration/timbre information
        """
        features = {}
        
        # 1. Spectral centroid (IMPORTANT for timbre/brightness)
        spectral_centroid = librosa.feature.spectral_centroid(
            y=y, sr=self.sample_rate, hop_length=self.hop_length
        )[0]
        
        # 2. RMS energy (IMPORTANT for note intensity)
        rms_energy = librosa.feature.rms(
            y=y, hop_length=self.hop_length, frame_length=2048
        )[0]
        
        # 3. Spectral rolloff (HELPFUL for frequency distribution)
        spectral_rolloff = librosa.feature.spectral_rolloff(
            y=y, sr=self.sample_rate, hop_length=self.hop_length
        )[0]
        
        # 4. Zero crossing rate (HELPFUL for noise vs. pitched content)
        zero_crossing_rate = librosa.feature.zero_crossing_rate(
            y, hop_length=self.hop_length, frame_length=2048
        )[0]
        
        # 5. Spectral bandwidth (HELPFUL for frequency spread)
        spectral_bandwidth = librosa.feature.spectral_bandwidth(
            y=y, sr=self.sample_rate, hop_length=self.hop_length
        )[0]
        
        features.update({
            'spectral_centroid': spectral_centroid,
            'rms_energy': rms_energy,
            'spectral_rolloff': spectral_rolloff,
            'zero_crossing_rate': zero_crossing_rate,
            'spectral_bandwidth': spectral_bandwidth
        })
        
        return features
    
    def extract_structure_features(self, y: np.ndarray) -> Dict[str, np.ndarray]:
        """
        Extract structure features for song section detection.
        
        Args:
            y: Audio time series
            
        Returns:
            Dictionary with structure information
        """
        features = {}
        
        # 1. MFCC features (GOOD for timbre changes and structure)
        mfcc = librosa.feature.mfcc(
            y=y, sr=self.sample_rate, hop_length=self.hop_length,
            n_mfcc=13, n_mels=128
        )
        
        # 2. Spectral contrast (HELPFUL for section boundaries)
        spectral_contrast = librosa.feature.spectral_contrast(
            y=y, sr=self.sample_rate, hop_length=self.hop_length
        )
        
        # 3. Harmonic features (HELPFUL for harmonic complexity)
        harmonic, percussive = librosa.effects.hpss(y)
        harmonic_energy = librosa.feature.rms(
            y=harmonic, hop_length=self.hop_length, frame_length=2048
        )[0]
        
        features.update({
            'mfcc': mfcc,
            'spectral_contrast': spectral_contrast,
            'harmonic_energy': harmonic_energy
        })
        
        return features
    
    def _create_chart_relevant_features(self, y: np.ndarray, 
                                      timing_features: dict, 
                                      pitch_features: dict,
                                      duration_features: dict,
                                      structure_features: dict) -> dict:
        """
        Create chart-relevant feature summary.
        
        Args:
            y: Audio time series
            timing_features: Timing detection results
            pitch_features: Pitch detection results
            duration_features: Duration/timbre results
            structure_features: Structure detection results
            
        Returns:
            Dictionary with chart-relevant features
        """
        # Extract key arrays
        onset_times = timing_features.get('onset_times', [])
        onset_frames = timing_features.get('onset_frames', [])
        f0 = pitch_features.get('f0', [])
        voiced_probs = pitch_features.get('voiced_probs', [])
        voiced_flags = pitch_features.get('voiced_flags', [])
        midi_notes = pitch_features.get('midi_notes', [])
        chroma = pitch_features.get('chroma', [])
        tempo = timing_features.get('tempo', 120.0)
        
        print(f"   Chart-relevant features extracted:")
        print(f"   - Onset times: {len(onset_times)}")
        print(f"   - Onset frames: {len(onset_frames)}")
        print(f"   - F0 frames: {len(f0)}")
        print(f"   - Voiced flags: {len(voiced_flags)}")
        print(f"   - Voiced probs: {len(voiced_probs)}")
        print(f"   - MIDI notes: {len(midi_notes)}")
        print(f"   - Chroma features: {chroma.shape if len(chroma) > 0 else 'None'}")
        print(f"   - Estimated tempo: {float(tempo):.1f} BPM")
        
        # Return chart-relevant features
        return {
            'chart_features': {
                # Timing (CRITICAL)
                'onset_times': onset_times,
                'onset_frames': onset_frames,
                'onset_strength': timing_features.get('onset_strength', []),
                'tempo': tempo,
                'beat_times': timing_features.get('beat_times', []),
                
                # Pitch (CRITICAL)
                'f0': f0,
                'voiced_probs': voiced_probs,
                'voiced_flags': voiced_flags,
                'midi_notes': midi_notes,
                'chroma': chroma,
                'pitch_classes': pitch_features.get('pitch_classes', []),
                
                # Duration/Timbre (IMPORTANT)
                'spectral_centroid': duration_features.get('spectral_centroid', []),
                'rms_energy': duration_features.get('rms_energy', []),
                'spectral_rolloff': duration_features.get('spectral_rolloff', []),
                
                # Structure (HELPFUL)
                'mfcc': structure_features.get('mfcc', []),
                'harmonic_energy': structure_features.get('harmonic_energy', [])
            }
        }
    
    def extract_all_features(self, audio_path: Union[str, Path]) -> Dict[str, np.ndarray]:
        """
        Extract all chart-relevant features for guitar chart generation.
        
        Args:
            audio_path: Path to audio file
            
        Returns:
            Dictionary containing chart-relevant features
        """
        # Load audio
        y, sr = self.load_audio(audio_path)
        
        # Extract all feature types
        timing_features = self.extract_timing_features(y)
        pitch_features = self.extract_pitch_features(y)
        duration_features = self.extract_duration_features(y)
        structure_features = self.extract_structure_features(y)
        
        # Combine all features
        all_features = {}
        all_features.update(timing_features)
        all_features.update(pitch_features)
        all_features.update(duration_features)
        all_features.update(structure_features)
        
        # Add chart-relevant summary
        all_features.update(self._create_chart_relevant_features(
            y, timing_features, pitch_features, duration_features, structure_features
        ))
        
        # Add metadata
        all_features['duration'] = len(y) / sr
        all_features['sample_rate'] = sr
        all_features['n_frames'] = len(y) // self.hop_length
        
        return all_features
    
    def save_features(self, features: Dict[str, np.ndarray], output_path: Union[str, Path]) -> None:
        """
        Save features to file.
        
        Args:
            features: Dictionary of features
            output_path: Path to save features
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_path, 'wb') as f:
            pickle.dump(features, f)
    
    def load_features(self, features_path: Union[str, Path]) -> Dict[str, np.ndarray]:
        """
        Load features from file.
        
        Args:
            features_path: Path to features file
            
        Returns:
            Dictionary of features
        """
        with open(features_path, 'rb') as f:
            return pickle.load(f)
    
    def print_chart_features_summary(self, features: Dict[str, np.ndarray]) -> None:
        """Print a summary of chart-relevant features."""
        chart_features = features.get('chart_features', {})
        
        print(f"\n=== Chart-Relevant Features Summary ===")
        print(f"Audio duration: {features.get('duration', 0):.2f} seconds")
        print(f"Sample rate: {features.get('sample_rate', 0)} Hz")
        print(f"Total frames: {features.get('n_frames', 0)}")
        
        if chart_features:
            print(f"\nTiming Features (CRITICAL for note placement):")
            onset_times = chart_features.get('onset_times', [])
            print(f"- Onset times: {len(onset_times)} onsets")
            if len(onset_times) > 0:
                print(f"  - Time range: {onset_times[0]:.2f}s - {onset_times[-1]:.2f}s")
            
            tempo = chart_features.get('tempo', 0)
            print(f"- Estimated tempo: {float(tempo):.1f} BPM")
            
            print(f"\nPitch Features (CRITICAL for fret selection):")
            f0 = chart_features.get('f0', [])
            voiced_probs = chart_features.get('voiced_probs', [])
            if len(f0) > 0:
                valid_f0 = f0[~np.isnan(f0)]
                if len(valid_f0) > 0:
                    print(f"- F0 frames: {len(valid_f0)} / {len(f0)} ({len(valid_f0)/len(f0)*100:.1f}% valid)")
                    print(f"- Frequency range: {valid_f0.min():.1f} - {valid_f0.max():.1f} Hz")
                    print(f"- Average frequency: {valid_f0.mean():.1f} Hz")
            
            if len(voiced_probs) > 0:
                avg_confidence = np.nanmean(voiced_probs)
                print(f"- Average pitch confidence: {avg_confidence:.3f}")
            
            print(f"\nDuration/Timbre Features (IMPORTANT for note length):")
            rms_energy = chart_features.get('rms_energy', [])
            if len(rms_energy) > 0:
                print(f"- RMS energy range: {rms_energy.min():.3f} - {rms_energy.max():.3f}")
            
            print(f"\nStructure Features (HELPFUL for sections):")
            mfcc = chart_features.get('mfcc', [])
            if len(mfcc) > 0:
                print(f"- MFCC features: {mfcc.shape}")
    
    def get_feature_matrix_for_model(self, features: Dict[str, np.ndarray], 
                                   sequence_length: int = 100) -> np.ndarray:
        """
        Create a feature matrix optimized for seq2seq model training.
        Preserves timing precision by using native feature resolution.
        
        Args:
            features: Dictionary of extracted features
            sequence_length: Number of time steps for the model (only used for non-timing features)
            
        Returns:
            Feature matrix with timing features at native resolution
        """
        chart_features = features.get('chart_features', {})
        duration = features.get('duration', 60.0)
        
        # Get timing-critical features at native resolution
        onset_strength = chart_features.get('onset_strength', [])
        onset_times = chart_features.get('onset_times', [])
        f0 = chart_features.get('f0', [])
        voiced_probs = chart_features.get('voiced_probs', [])
        chroma = chart_features.get('chroma', [])
        rms_energy = chart_features.get('rms_energy', [])
        spectral_centroid = chart_features.get('spectral_centroid', [])
        
        # Use onset strength length as the base temporal resolution (timing-critical)
        timing_length = len(onset_strength) if len(onset_strength) > 0 else sequence_length
        
        # Initialize feature matrix (6 features) at timing resolution
        feature_matrix = np.zeros((timing_length, 6))
        
        # 1. Onset strength (feature 0) - CRITICAL for note timing - NO INTERPOLATION
        if len(onset_strength) > 0:
            feature_matrix[:, 0] = onset_strength
        
        # 2. F0 (feature 1) - CRITICAL for pitch detection - NO INTERPOLATION
        if len(f0) > 0:
            f0_clean = np.nan_to_num(f0, nan=0.0)
            # Pad or truncate to match timing resolution
            if len(f0) >= timing_length:
                feature_matrix[:, 1] = f0_clean[:timing_length]
            else:
                feature_matrix[:len(f0), 1] = f0_clean
                feature_matrix[len(f0):, 1] = 0.0  # Pad with zeros
        
        # 3. Voiced probability (feature 2) - CRITICAL for pitch confidence - NO INTERPOLATION
        if len(voiced_probs) > 0:
            voiced_clean = np.nan_to_num(voiced_probs, nan=0.0)
            if len(voiced_probs) >= timing_length:
                feature_matrix[:, 2] = voiced_clean[:timing_length]
            else:
                feature_matrix[:len(voiced_probs), 2] = voiced_clean
                feature_matrix[len(voiced_probs):, 2] = 0.0
        
        # 4. Dominant pitch class (feature 3) - SIMPLIFIED from 12 chroma dimensions
        if len(chroma) > 0 and chroma.shape[0] == 12:
            dominant_pitch_class = np.argmax(chroma, axis=0)  # Shape: (time_steps,)
            if len(dominant_pitch_class) >= timing_length:
                feature_matrix[:, 3] = dominant_pitch_class[:timing_length]
            else:
                feature_matrix[:len(dominant_pitch_class), 3] = dominant_pitch_class
                feature_matrix[len(dominant_pitch_class):, 3] = 0.0
        
        # 5. RMS energy (feature 4) - IMPORTANT for note intensity - NO INTERPOLATION
        if len(rms_energy) > 0:
            if len(rms_energy) >= timing_length:
                feature_matrix[:, 4] = rms_energy[:timing_length]
            else:
                feature_matrix[:len(rms_energy), 4] = rms_energy
                feature_matrix[len(rms_energy):, 4] = 0.0
        
        # 6. Spectral centroid (feature 5) - IMPORTANT for timbre/brightness - NO INTERPOLATION
        if len(spectral_centroid) > 0:
            if len(spectral_centroid) >= timing_length:
                feature_matrix[:, 5] = spectral_centroid[:timing_length]
            else:
                feature_matrix[:len(spectral_centroid), 5] = spectral_centroid
                feature_matrix[len(spectral_centroid):, 5] = 0.0
        
        return feature_matrix

    def get_native_resolution_features(self, features: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        """
        Get features at their native temporal resolution without interpolation.
        This preserves temporal precision critical for accurate chart generation.
        
        Args:
            features: Dictionary of extracted features
            
        Returns:
            Dictionary with features at native resolution and timing information
        """
        chart_features = features.get('chart_features', {})
        duration = features.get('duration', 60.0)
        
        # Extract features at their original resolution
        onset_strength = chart_features.get('onset_strength', [])
        f0 = chart_features.get('f0', [])
        voiced_probs = chart_features.get('voiced_probs', [])
        chroma = chart_features.get('chroma', [])
        rms_energy = chart_features.get('rms_energy', [])
        spectral_centroid = chart_features.get('spectral_centroid', [])
        
        # Create timing arrays for each feature
        timing_info = {}
        
        if len(onset_strength) > 0:
            timing_info['onset_times'] = np.linspace(0, duration, len(onset_strength))
        
        if len(f0) > 0:
            timing_info['f0_times'] = np.linspace(0, duration, len(f0))
        
        if len(voiced_probs) > 0:
            timing_info['voiced_times'] = np.linspace(0, duration, len(voiced_probs))
        
        if len(chroma) > 0 and chroma.shape[0] == 12:
            timing_info['chroma_times'] = np.linspace(0, duration, chroma.shape[1])
            # Extract dominant pitch class at native resolution
            dominant_pitch_class = np.argmax(chroma, axis=0)
        
        if len(rms_energy) > 0:
            timing_info['rms_times'] = np.linspace(0, duration, len(rms_energy))
        
        if len(spectral_centroid) > 0:
            timing_info['centroid_times'] = np.linspace(0, duration, len(spectral_centroid))
        
        # Return features with their native timing information
        native_features = {
            'onset_strength': onset_strength,
            'f0': np.nan_to_num(f0, nan=0.0) if len(f0) > 0 else [],
            'voiced_probs': np.nan_to_num(voiced_probs, nan=0.0) if len(voiced_probs) > 0 else [],
            'dominant_pitch_class': dominant_pitch_class if 'dominant_pitch_class' in locals() else [],
            'rms_energy': rms_energy,
            'spectral_centroid': spectral_centroid,
            'timing_info': timing_info,
            'duration': duration,
            'feature_lengths': {
                'onset_strength': len(onset_strength),
                'f0': len(f0),
                'voiced_probs': len(voiced_probs),
                'chroma': chroma.shape[1] if len(chroma) > 0 else 0,
                'rms_energy': len(rms_energy),
                'spectral_centroid': len(spectral_centroid)
            }
        }
        
        return native_features





