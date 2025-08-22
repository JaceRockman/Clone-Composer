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
                 sample_rate: Optional[int] = 48000,  # If None, use source sample rate
                 hop_length: Optional[int] = 256,      # If None, derived from hop_seconds
                 hop_seconds: float = 256 / 48000):    # Time resolution (~5.33 ms default)
        """
        Initialize chart-optimized feature extractor.
        
        Args:
            sample_rate: Target sample rate for audio. If None, keep source rate.
            hop_length: Number of samples between successive frames. If None, 
                        it will be computed from hop_seconds and the (effective) sample rate.
            hop_seconds: Desired hop duration in seconds; used when hop_length is None.
        """
        self.sample_rate: Optional[int] = sample_rate
        self.hop_length: Optional[int] = hop_length
        self.hop_seconds: float = hop_seconds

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
        
        # Decide effective sample rate: resample if a target is specified and different
        if self.sample_rate is not None and sample_rate_original != self.sample_rate:
            y = librosa.resample(y, orig_sr=sample_rate_original, target_sr=self.sample_rate)
            effective_sr = self.sample_rate
        else:
            # Keep original sample rate and remember it
            effective_sr = sample_rate_original
            self.sample_rate = effective_sr
        
        # Decide effective hop_length if not explicitly provided: derive from hop_seconds
        if self.hop_length is None:
            # Ensure at least 1 sample hop
            computed_hop = max(1, int(round(effective_sr * self.hop_seconds)))
            self.hop_length = computed_hop
        
        return y, effective_sr
    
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
        # Improved parameters for guitar audio
        onset_strength = librosa.onset.onset_strength(
            y=y, sr=self.sample_rate, hop_length=self.hop_length,
            aggregate=np.mean, fmax=8000, n_mels=256,
            lag=1, max_size=1
        )
        
        # Less sensitive onset detection to reduce false positives
        onset_frames = librosa.onset.onset_detect(
            onset_envelope=onset_strength, sr=self.sample_rate, 
            hop_length=self.hop_length, backtrack=True, 
            pre_max=20, post_max=20,    # Reduced from 30
            pre_avg=100, post_avg=100,  # Increased from 50 for less sensitivity
            delta=0.3, wait=0           # Increased delta from 0.1 for less sensitivity
        )
        
        onset_times = librosa.frames_to_time(onset_frames, sr=self.sample_rate, hop_length=self.hop_length)
        
        # Get onset strengths at detected onset frames
        onset_strengths = []
        for frame in onset_frames:
            if frame < len(onset_strength):
                onset_strengths.append(onset_strength[frame])
            else:
                onset_strengths.append(0.0)
        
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
            'onset_strengths': onset_strengths,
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
        # Use same hop_length as onset detection for consistent frame mapping
        f0, voiced_flags, voiced_probs = librosa.pyin(
            y, 
            fmin=librosa.note_to_hz('A2'),  # Increased minimum frequency
            fmax=librosa.note_to_hz('E8'),
            sr=self.sample_rate,
            hop_length=self.hop_length,  # Use same hop_length as onset detection
            frame_length=4096,           # Back to original for stability
            pad_mode='constant'
        )
        
        # 2. Chroma features (ESSENTIAL for pitch class mapping)
        chroma = librosa.feature.chroma_cqt(
            y=y, sr=self.sample_rate, hop_length=self.hop_length,
            n_chroma=12, n_octaves=7, bins_per_octave=36
        )
        
        # # 3. MIDI note conversion
        # midi_notes = librosa.hz_to_midi(f0)
        
        # # 4. Pitch class features (simplified chroma)
        # pitch_classes = np.zeros((len(f0), 12))
        # for i, freq in enumerate(f0):
        #     if not np.isnan(freq) and voiced_probs[i] > 0.5:
        #         # Convert frequency to pitch class (0-11)
        #         midi_note = librosa.hz_to_midi(freq)
        #         if not np.isnan(midi_note):
        #             pitch_class = int(round(midi_note)) % 12
        #             pitch_classes[i, pitch_class] = voiced_probs[i]
        
        features.update({
            'f0': f0,
            'voiced_flags': voiced_flags,
            'voiced_probs': voiced_probs,
            'chroma': chroma,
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
                # Audio parameters (REQUIRED for preprocessing)
                'hop_length': self.hop_length,
                'sample_rate': self.sample_rate,
                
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
                'chroma': chroma,
                
                # Duration/Timbre (IMPORTANT)
                'spectral_centroid': duration_features.get('spectral_centroid', []),
                'rms_energy': duration_features.get('rms_energy', []),
                'spectral_rolloff': duration_features.get('spectral_rolloff', []),
                
                # Structure (HELPFUL)
                'mfcc': structure_features.get('mfcc', []),
                'harmonic_energy': structure_features.get('harmonic_energy', [])
            }
        }
    
    def save_raw_features(self, features: Dict[str, np.ndarray], output_path: Union[str, Path]) -> None:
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
    
    def load_raw_features(self, features_path: Union[str, Path]) -> Dict[str, np.ndarray]:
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