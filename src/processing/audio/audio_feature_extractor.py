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

class BaseAudioFeatureExtractor:
    """
    Base class for audio feature extraction.
    """

    def __init__(self, folder_path: Union[str, Path], file_name: str,
                 sample_rate: Optional[int] = 48000,
                 hop_length: Optional[int] = 256,
                 hop_seconds: float = 256 / 48000):
        """
        Initialize base audio feature extractor.
        """
        self.features = {}
        self.folder_path = folder_path
        self.file_name = file_name
        self.sample_rate = sample_rate
        self.hop_length = hop_length
        self.hop_seconds = hop_seconds

    def load_audio(self) -> Tuple[np.ndarray, int]:
        """
        Load audio file.
        
        Args:
            audio_path: Path to audio file
            
        Returns:
            Tuple of (audio_data, sample_rate)
        """
        file_path = Path(self.folder_path) / self.file_name
        if not file_path.exists():
            raise FileNotFoundError(f"Audio file not found: {file_path}")
        
        # Load audio at original sample rate first
        y, sample_rate_original = librosa.load(str(file_path), sr=None, mono=True)
        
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

    def save_raw_features(self, features: Dict[str, np.ndarray]) -> None:
        """
        Save features to file.
        
        Args:
            features: Dictionary of features
            output_path: Path to save features
        """
        output_path = Path(self.folder_path) / f"{self.file_name}.pkl"
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_path, 'wb') as f:
            pickle.dump(features, f)
    
    def load_raw_features(self) -> Dict[str, np.ndarray]:
        """
        Load features from file.
        
        Args:
            features_path: Path to features file
            
        Returns:
            Dictionary of features
        """
        features_path = Path(self.folder_path) / f"{self.file_name}.pkl"
        with open(features_path, 'rb') as f:
            return pickle.load(f)



class RhythmicFeatureExtractor(BaseAudioFeatureExtractor):
    """
    Process audio features in beat-aligned format.
    """

    def __init__(self, folder_path: Union[str, Path], file_name: str,
                 sample_rate: Optional[int] = 48000,
                 hop_length: Optional[int] = 256,
                 hop_seconds: float = 256 / 48000):
        """
        Initialize rhythm extractor.
        """
        super().__init__(folder_path, file_name, sample_rate, hop_length, hop_seconds)

    def extract_features(self) -> Dict[str, np.ndarray]:
        """
        Preprocess raw chart features into beat-aligned format.
        """
        y, sr = self.load_audio()
        
        onset_strengths = librosa.onset.onset_strength(
            y=y, sr=sr, hop_length=self.hop_length,
            aggregate=np.mean, fmax=8000, n_mels=256,
            lag=1, max_size=1
        )
        
        onset_frames = librosa.onset.onset_detect(
            onset_envelope=onset_strengths, sr=sr, 
            hop_length=self.hop_length, backtrack=True
        )
        
        onset_times = librosa.frames_to_time(onset_frames, sr=sr, hop_length=self.hop_length)
        
        tempo, beat_frames = librosa.beat.beat_track(
            onset_envelope=onset_strengths, sr=sr, 
            hop_length=self.hop_length, start_bpm=120.0
        )
        
        beat_times = librosa.frames_to_time(beat_frames, sr=sr, hop_length=self.hop_length)
        
        tempo_changes = librosa.feature.rhythm.tempo(
            onset_envelope=onset_strengths, sr=sr,
            hop_length=self.hop_length, aggregate=None
        )

        self.features.update({
            'onset_strengths': onset_strengths,
            'onset_frames': onset_frames,
            'onset_times': onset_times,
            'tempo': tempo,
            'beat_times': beat_times,
            'tempo_changes': tempo_changes
        })

        return self.features



class HarmonicFeatureExtractor(BaseAudioFeatureExtractor):
    """Extract chart-relevant features: timing, pitch, and duration for guitar chart generation."""
    
    def __init__(self, folder_path: Union[str, Path], file_name: str,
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
        super().__init__(folder_path, file_name, sample_rate, hop_length, hop_seconds)

    def extract_all_features(self) -> Dict[str, np.ndarray]:
        """
        Extract all chart-relevant features for guitar chart generation.
        
        Args:
            audio_path: Path to audio file
            
        Returns:
            Dictionary containing chart-relevant features
        """
        # Load audio
        y, sr = self.load_audio()
        
        # Extract all feature types
        pitch_features = self.extract_pitch_features(y)
        tonal_features = self.extract_tonal_features(y)
        
        # Combine all features
        self.features.update(pitch_features)
        self.features.update(tonal_features)
                
        # Add metadata
        self.features['duration'] = len(y) / sr
        self.features['sample_rate'] = sr
        self.features['n_frames'] = len(y) // self.hop_length
        
        return self.features
    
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

        # spectral_rolloff = librosa.feature.spectral_rolloff(
        #     y=y, sr=self.sample_rate, hop_length=self.hop_length
        # )[0]

        # zero_crossing_rate = librosa.feature.zero_crossing_rate(
        #     y=y, hop_length=self.hop_length, frame_length=2048
        # )[0]

        # spectral_bandwidth = librosa.feature.spectral_bandwidth(
        #     y=y, sr=self.sample_rate, hop_length=self.hop_length
        # )[0]

        # harmonic, percussive = librosa.effects.hpss(y)
        # harmonic_energy = librosa.feature.rms(
        #     y=harmonic, hop_length=self.hop_length, frame_length=2048
        # )[0]
        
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
        
        rms_energy = librosa.feature.rms(
            y=y, hop_length=self.hop_length, frame_length=2048
        )[0]
        
        
        self.features.update({
            'rms_energy': rms_energy
        })
        
        return self.features
    
    def extract_tonal_features(self, y: np.ndarray) -> Dict[str, np.ndarray]:
        """
        Extract structure features for song section detection.
        
        Args:
            y: Audio time series
            
        Returns:
            Dictionary with structure information
        """

        spectral_centroid = librosa.feature.spectral_centroid(
            y=y, sr=self.sample_rate, hop_length=self.hop_length
        )[0]

        spectral_contrast = librosa.feature.spectral_contrast(
            y=y, sr=self.sample_rate, hop_length=self.hop_length
        )
        
        mfcc = librosa.feature.mfcc(
            y=y, sr=self.sample_rate, hop_length=self.hop_length,
            n_mfcc=13, n_mels=128
        )
        
        self.features.update({
            'spectral_centroid': spectral_centroid,
            'spectral_contrast': spectral_contrast,
            'mfcc': mfcc
        })
        
        return self.features
    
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


class AudioFeatureExtractor:
    """
    Convenience class that combines rhythmic and harmonic feature extraction.
    This maintains compatibility with existing code that expects a single AudioFeatureExtractor class.
    """
    
    def __init__(self, 
                 sample_rate: Optional[int] = 48000,
                 hop_length: Optional[int] = 256,
                 hop_seconds: float = 256 / 48000):
        """
        Initialize the combined feature extractor.
        """
        self.sample_rate = sample_rate
        self.hop_length = hop_length
        self.hop_seconds = hop_seconds

    def extract_all_features(self, audio_path: Union[str, Path]) -> Dict[str, np.ndarray]:
        """
        Extract all features using both rhythmic and harmonic extractors.
        
        Args:
            audio_path: Path to audio file
            
        Returns:
            Dictionary containing all extracted features
        """
        audio_path = Path(audio_path)
        
        # Create extractors
        rhythmic_extractor = RhythmicFeatureExtractor(
            folder_path=audio_path.parent,
            file_name=audio_path.name,
            sample_rate=self.sample_rate,
            hop_length=self.hop_length,
            hop_seconds=self.hop_seconds
        )
        
        harmonic_extractor = HarmonicFeatureExtractor(
            folder_path=audio_path.parent,
            file_name=audio_path.name,
            sample_rate=self.sample_rate,
            hop_length=self.hop_length,
            hop_seconds=self.hop_seconds
        )
        
        # Extract features
        rhythmic_features = rhythmic_extractor.extract_features()
        harmonic_features = harmonic_extractor.extract_all_features()
        
        # Combine features
        all_features = {}
        all_features.update(rhythmic_features)
        all_features.update(harmonic_features)
        
        return all_features