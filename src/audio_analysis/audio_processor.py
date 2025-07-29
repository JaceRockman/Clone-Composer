"""
Audio Processing Module

This module provides comprehensive audio analysis capabilities for extracting
musical features from songs to aid in Clone Hero chart generation.
"""

import librosa
import numpy as np
from typing import Dict, List, Tuple, Optional, Any
from dataclasses import dataclass
from pathlib import Path
import soundfile as sf
from scipy.signal import find_peaks
import matplotlib.pyplot as plt


@dataclass
class AudioFeatures:
    """Container for extracted audio features."""
    tempo: float
    beats: np.ndarray
    onset_frames: np.ndarray
    onset_times: np.ndarray
    chromagram: np.ndarray
    mfcc: np.ndarray
    spectral_centroid: np.ndarray
    spectral_rolloff: np.ndarray
    zero_crossing_rate: np.ndarray
    duration: float
    sample_rate: int
    y: np.ndarray  # Raw audio data


@dataclass
class BeatAnalysis:
    """Detailed beat analysis results."""
    tempo: float
    beat_times: np.ndarray
    beat_frames: np.ndarray
    confidence: float
    tempo_changes: List[Tuple[float, float]]  # (time, bpm)


@dataclass
class OnsetAnalysis:
    """Onset detection results."""
    onset_times: np.ndarray
    onset_frames: np.ndarray
    onset_strength: np.ndarray
    onset_peaks: np.ndarray


class AudioProcessor:
    """Main audio processing class for Clone Hero chart generation."""
    
    def __init__(self, sample_rate: int = 22050):
        self.sample_rate = sample_rate
        self.hop_length = 512
        self.frame_length = 2048
        
    def load_audio(self, file_path: str) -> Tuple[np.ndarray, int]:
        """Load audio file and resample to target sample rate."""
        try:
            # Load audio file
            y, sr = librosa.load(file_path, sr=self.sample_rate)
            return y, sr
        except Exception as e:
            raise ValueError(f"Failed to load audio file {file_path}: {e}")
    
    def extract_features(self, file_path: str) -> AudioFeatures:
        """Extract comprehensive audio features from a song."""
        # Load audio
        y, sr = self.load_audio(file_path)
        
        # Extract tempo and beats
        tempo, beats = librosa.beat.beat_track(y=y, sr=sr, hop_length=self.hop_length)
        
        # Extract onset information
        onset_frames = librosa.onset.onset_detect(y=y, sr=sr, hop_length=self.hop_length)
        onset_times = librosa.frames_to_time(onset_frames, sr=sr, hop_length=self.hop_length)
        
        # Extract chromagram (pitch content)
        chromagram = librosa.feature.chroma_cqt(y=y, sr=sr, hop_length=self.hop_length)
        
        # Extract MFCC features
        mfcc = librosa.feature.mfcc(y=y, sr=sr, hop_length=self.hop_length, n_mfcc=13)
        
        # Extract spectral features
        spectral_centroid = librosa.feature.spectral_centroid(y=y, sr=sr, hop_length=self.hop_length)[0]
        spectral_rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr, hop_length=self.hop_length)[0]
        zero_crossing_rate = librosa.feature.zero_crossing_rate(y, hop_length=self.hop_length)[0]
        
        return AudioFeatures(
            tempo=tempo,
            beats=beats,
            onset_frames=onset_frames,
            onset_times=onset_times,
            chromagram=chromagram,
            mfcc=mfcc,
            spectral_centroid=spectral_centroid,
            spectral_rolloff=spectral_rolloff,
            zero_crossing_rate=zero_crossing_rate,
            duration=librosa.get_duration(y=y, sr=sr),
            sample_rate=sr,
            y=y
        )
    
    def analyze_beats(self, file_path: str) -> BeatAnalysis:
        """Perform detailed beat analysis."""
        y, sr = self.load_audio(file_path)
        
        # Get tempo and beat frames
        tempo, beat_frames = librosa.beat.beat_track(
            y=y, sr=sr, hop_length=self.hop_length, units='frames'
        )
        
        # Convert frames to times
        beat_times = librosa.frames_to_time(beat_frames, sr=sr, hop_length=self.hop_length)
        
        # Calculate tempo confidence (using dynamic programming)
        tempo_confidence = self._calculate_tempo_confidence(y, sr, tempo)
        
        # Detect tempo changes
        tempo_changes = self._detect_tempo_changes(y, sr)
        
        return BeatAnalysis(
            tempo=tempo,
            beat_times=beat_times,
            beat_frames=beat_frames,
            confidence=tempo_confidence,
            tempo_changes=tempo_changes
        )
    
    def analyze_onsets(self, file_path: str) -> OnsetAnalysis:
        """Perform detailed onset analysis."""
        y, sr = self.load_audio(file_path)
        
        # Calculate onset strength
        onset_strength = librosa.onset.onset_strength(y=y, sr=sr, hop_length=self.hop_length)
        
        # Detect onset frames
        onset_frames = librosa.onset.onset_detect(
            onset_strength=onset_strength, sr=sr, hop_length=self.hop_length
        )
        
        # Convert to times
        onset_times = librosa.frames_to_time(onset_frames, sr=sr, hop_length=self.hop_length)
        
        # Find onset peaks
        onset_peaks = librosa.util.peak_pick(
            onset_strength, pre_max=3, post_max=3, pre_avg=3, post_avg=5, delta=0.5, wait=10
        )
        
        return OnsetAnalysis(
            onset_times=onset_times,
            onset_frames=onset_frames,
            onset_strength=onset_strength,
            onset_peaks=onset_peaks
        )
    
    def detect_chords(self, file_path: str) -> List[Tuple[float, str]]:
        """Detect chord progressions in the song."""
        y, sr = self.load_audio(file_path)
        
        # Extract chromagram
        chromagram = librosa.feature.chroma_cqt(y=y, sr=sr, hop_length=self.hop_length)
        
        # Simple chord detection based on chromagram peaks
        chords = []
        chord_names = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']
        
        for i in range(chromagram.shape[1]):
            # Find the strongest note at each time frame
            strongest_note_idx = np.argmax(chromagram[:, i])
            chord_name = chord_names[strongest_note_idx]
            
            # Convert frame to time
            time = librosa.frames_to_time(i, sr=sr, hop_length=self.hop_length)
            chords.append((time, chord_name))
        
        return chords
    
    def detect_key(self, file_path: str) -> Tuple[str, float]:
        """Detect the musical key of the song."""
        y, sr = self.load_audio(file_path)
        
        # Extract chromagram
        chromagram = librosa.feature.chroma_cqt(y=y, sr=sr, hop_length=self.hop_length)
        
        # Average chromagram over time
        avg_chroma = np.mean(chromagram, axis=1)
        
        # Key profiles for major and minor keys
        major_profile = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
        minor_profile = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])
        
        # Normalize profiles
        major_profile = major_profile / np.sum(major_profile)
        minor_profile = minor_profile / np.sum(minor_profile)
        
        # Calculate correlations for all 12 possible keys
        key_names = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']
        correlations = []
        
        for i in range(12):
            # Rotate chromagram to test each key
            rotated_chroma = np.roll(avg_chroma, i)
            
            # Calculate correlations
            major_corr = np.corrcoef(rotated_chroma, major_profile)[0, 1]
            minor_corr = np.corrcoef(rotated_chroma, minor_profile)[0, 1]
            
            correlations.append((key_names[i] + ' major', major_corr))
            correlations.append((key_names[i] + ' minor', minor_corr))
        
        # Find the best match
        best_key, best_correlation = max(correlations, key=lambda x: x[1])
        
        return best_key, best_correlation
    
    def get_intensity_profile(self, file_path: str) -> np.ndarray:
        """Get the intensity/energy profile of the song."""
        y, sr = self.load_audio(file_path)
        
        # Calculate RMS energy
        rms = librosa.feature.rms(y=y, hop_length=self.hop_length)[0]
        
        # Convert to times
        times = librosa.frames_to_time(np.arange(len(rms)), sr=sr, hop_length=self.hop_length)
        
        return rms
    
    def _calculate_tempo_confidence(self, y: np.ndarray, sr: int, tempo: float) -> float:
        """Calculate confidence in the detected tempo."""
        # Use autocorrelation to measure tempo consistency
        onset_strength = librosa.onset.onset_strength(y=y, sr=sr, hop_length=self.hop_length)
        
        # Calculate autocorrelation
        ac = np.correlate(onset_strength, onset_strength, mode='full')
        ac = ac[len(onset_strength)-1:]
        
        # Find peaks in autocorrelation
        peaks, _ = find_peaks(ac, height=np.max(ac) * 0.1)
        
        if len(peaks) == 0:
            return 0.0
        
        # Calculate expected peak position for detected tempo
        expected_peak = int(sr * 60 / tempo / self.hop_length)
        
        # Find closest peak to expected position
        closest_peak = peaks[np.argmin(np.abs(peaks - expected_peak))]
        
        # Calculate confidence based on how close the peak is
        confidence = 1.0 - min(abs(closest_peak - expected_peak) / expected_peak, 1.0)
        
        return confidence
    
    def _detect_tempo_changes(self, y: np.ndarray, sr: int) -> List[Tuple[float, float]]:
        """Detect tempo changes throughout the song."""
        # Use dynamic programming beat tracker
        tempo_changes = []
        
        # Analyze in segments
        segment_length = 10  # seconds
        hop_length = int(segment_length * sr)
        
        for i in range(0, len(y) - hop_length, hop_length):
            segment = y[i:i + hop_length]
            if len(segment) < hop_length:
                continue
                
            # Get tempo for this segment
            tempo, _ = librosa.beat.beat_track(y=segment, sr=sr, hop_length=self.hop_length)
            
            # Convert position to time
            time = i / sr
            
            tempo_changes.append((time, tempo))
        
        return tempo_changes
    
    def visualize_features(self, file_path: str, save_path: Optional[str] = None):
        """Create a visualization of the extracted features."""
        features = self.extract_features(file_path)
        
        fig, axes = plt.subplots(4, 1, figsize=(15, 12))
        
        # Plot waveform
        times = np.linspace(0, features.duration, len(features.y))
        axes[0].plot(times, features.y)
        axes[0].set_title('Waveform')
        axes[0].set_xlabel('Time (s)')
        axes[0].set_ylabel('Amplitude')
        
        # Plot onset strength
        onset_times = librosa.frames_to_time(
            np.arange(len(features.onset_strength)), 
            sr=features.sample_rate, 
            hop_length=self.hop_length
        )
        axes[1].plot(onset_times, features.onset_strength)
        axes[1].set_title('Onset Strength')
        axes[1].set_xlabel('Time (s)')
        axes[1].set_ylabel('Strength')
        
        # Plot chromagram
        chroma_times = librosa.frames_to_time(
            np.arange(features.chromagram.shape[1]), 
            sr=features.sample_rate, 
            hop_length=self.hop_length
        )
        axes[2].imshow(features.chromagram, aspect='auto', origin='lower', 
                      extent=[0, chroma_times[-1], 0, 12])
        axes[2].set_title('Chromagram')
        axes[2].set_xlabel('Time (s)')
        axes[2].set_ylabel('Pitch Class')
        
        # Plot beat times
        axes[3].vlines(features.beat_times, 0, 1, color='r', alpha=0.5, label='Beats')
        axes[3].set_title(f'Beat Detection (Tempo: {features.tempo:.1f} BPM)')
        axes[3].set_xlabel('Time (s)')
        axes[3].set_ylabel('Beat')
        axes[3].legend()
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        else:
            plt.show()
        
        plt.close()


def analyze_song(file_path: str) -> Dict[str, Any]:
    """Convenience function to analyze a song and return all features."""
    processor = AudioProcessor()
    
    # Extract all features
    features = processor.extract_features(file_path)
    beat_analysis = processor.analyze_beats(file_path)
    onset_analysis = processor.analyze_onsets(file_path)
    chords = processor.detect_chords(file_path)
    key, key_confidence = processor.detect_key(file_path)
    intensity = processor.get_intensity_profile(file_path)
    
    return {
        'features': features,
        'beat_analysis': beat_analysis,
        'onset_analysis': onset_analysis,
        'chords': chords,
        'key': key,
        'key_confidence': key_confidence,
        'intensity': intensity
    }


if __name__ == "__main__":
    # Example usage
    processor = AudioProcessor()
    
    # Test with a sample file (you'll need to provide an actual audio file)
    # analysis = analyze_song("path/to/song.mp3")
    # print(f"Detected key: {analysis['key']} (confidence: {analysis['key_confidence']:.2f})")
    # print(f"Tempo: {analysis['beat_analysis'].tempo:.1f} BPM")
    # print(f"Duration: {analysis['features'].duration:.1f} seconds")