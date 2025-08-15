"""
Audio feature extraction using librosa for guitar stems.
"""

import pickle
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import librosa
import numpy as np
import pandas as pd
from tqdm import tqdm


class AudioFeatureExtractor:
    """Extract audio features from guitar stems for training."""
    
    def __init__(self, 
                 sample_rate: int = 22050,
                 hop_length: int = 512,
                 n_fft: int = 2048,
                 n_mels: int = 128,
                 n_mfcc: int = 13):
        """
        Initialize feature extractor.
        
        Args:
            sample_rate: Target sample rate for audio
            hop_length: Number of samples between successive frames
            n_fft: Length of FFT window
            n_mels: Number of mel bands
            n_mfcc: Number of MFCC coefficients
        """
        self.sample_rate = sample_rate
        self.hop_length = hop_length
        self.n_fft = n_fft
        self.n_mels = n_mels
        self.n_mfcc = n_mfcc
    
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
        
        # Load audio and resample to target sample rate
        y, sr = librosa.load(str(audio_path), sr=self.sample_rate, mono=True)
        return y, sr
    
    def extract_spectral_features(self, y: np.ndarray) -> Dict[str, np.ndarray]:
        """
        Extract spectral features from audio.
        
        Args:
            y: Audio time series
            
        Returns:
            Dictionary of spectral features
        """
        features = {}
        
        # Spectral centroid
        features['spectral_centroid'] = librosa.feature.spectral_centroid(
            y=y, sr=self.sample_rate, hop_length=self.hop_length
        )[0]
        
        # Spectral rolloff
        features['spectral_rolloff'] = librosa.feature.spectral_rolloff(
            y=y, sr=self.sample_rate, hop_length=self.hop_length
        )[0]
        
        # Spectral bandwidth
        features['spectral_bandwidth'] = librosa.feature.spectral_bandwidth(
            y=y, sr=self.sample_rate, hop_length=self.hop_length
        )[0]
        
        # Zero crossing rate
        features['zero_crossing_rate'] = librosa.feature.zero_crossing_rate(
            y, hop_length=self.hop_length
        )[0]
        
        # Spectral contrast
        features['spectral_contrast'] = librosa.feature.spectral_contrast(
            y=y, sr=self.sample_rate, hop_length=self.hop_length
        )
        
        return features
    
    def extract_rhythm_features(self, y: np.ndarray) -> Dict[str, np.ndarray]:
        """
        Extract rhythm-related features.
        
        Args:
            y: Audio time series
            
        Returns:
            Dictionary of rhythm features
        """
        features = {}
        
        # Tempo and beat tracking
        tempo, beats = librosa.beat.beat_track(
            y=y, sr=self.sample_rate, hop_length=self.hop_length
        )
        features['tempo'] = tempo
        features['beats'] = beats
        
        # Onset detection
        onset_frames = librosa.onset.onset_detect(
            y=y, sr=self.sample_rate, hop_length=self.hop_length
        )
        features['onsets'] = onset_frames
        
        # Onset strength
        features['onset_strength'] = librosa.onset.onset_strength(
            y=y, sr=self.sample_rate, hop_length=self.hop_length
        )
        
        return features
    
    def extract_harmonic_features(self, y: np.ndarray) -> Dict[str, np.ndarray]:
        """
        Extract harmonic features.
        
        Args:
            y: Audio time series
            
        Returns:
            Dictionary of harmonic features
        """
        features = {}
        
        # Harmonic-percussive separation
        y_harmonic, y_percussive = librosa.effects.hpss(y)
        features['harmonic_ratio'] = np.mean(y_harmonic**2) / (np.mean(y**2) + 1e-8)
        features['percussive_ratio'] = np.mean(y_percussive**2) / (np.mean(y**2) + 1e-8)
        
        # Chroma features
        features['chroma'] = librosa.feature.chroma_stft(
            y=y, sr=self.sample_rate, hop_length=self.hop_length
        )
        
        # Tonnetz (tonal centroid features)
        features['tonnetz'] = librosa.feature.tonnetz(
            y=y, sr=self.sample_rate, hop_length=self.hop_length
        )
        
        return features
    
    def extract_mel_features(self, y: np.ndarray) -> Dict[str, np.ndarray]:
        """
        Extract mel-scale features.
        
        Args:
            y: Audio time series
            
        Returns:
            Dictionary of mel features
        """
        features = {}
        
        # Mel spectrogram
        mel_spec = librosa.feature.melspectrogram(
            y=y, sr=self.sample_rate, hop_length=self.hop_length,
            n_fft=self.n_fft, n_mels=self.n_mels
        )
        features['mel_spectrogram'] = librosa.power_to_db(mel_spec, ref=np.max)
        
        # MFCCs
        features['mfcc'] = librosa.feature.mfcc(
            y=y, sr=self.sample_rate, hop_length=self.hop_length,
            n_mfcc=self.n_mfcc, n_fft=self.n_fft
        )
        
        # Delta MFCCs (first derivative)
        features['mfcc_delta'] = librosa.feature.delta(features['mfcc'])
        
        # Delta-delta MFCCs (second derivative)
        features['mfcc_delta2'] = librosa.feature.delta(features['mfcc'], order=2)
        
        return features
    
    def extract_all_features(self, audio_path: Union[str, Path]) -> Dict[str, np.ndarray]:
        """
        Extract all audio features from a file.
        
        Args:
            audio_path: Path to audio file
            
        Returns:
            Dictionary containing all extracted features
        """
        # Load audio
        y, sr = self.load_audio(audio_path)
        
        # Extract different types of features
        all_features = {}
        
        # Spectral features
        spectral_features = self.extract_spectral_features(y)
        all_features.update(spectral_features)
        
        # Rhythm features
        rhythm_features = self.extract_rhythm_features(y)
        all_features.update(rhythm_features)
        
        # Harmonic features
        harmonic_features = self.extract_harmonic_features(y)
        all_features.update(harmonic_features)
        
        # Mel features
        mel_features = self.extract_mel_features(y)
        all_features.update(mel_features)
        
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


def extract_features_for_training_data(data_dir: Union[str, Path]) -> None:
    """
    Extract features from all guitar stems in training data directory.
    
    Args:
        data_dir: Path to training data directory
    """
    data_dir = Path(data_dir)
    extractor = AudioFeatureExtractor()
    
    # Find all guitar stem files
    stem_files = list(data_dir.rglob("*_guitar_stem.wav"))
    
    if not stem_files:
        print(f"No guitar stem files found in {data_dir}")
        print("Make sure to run audio separation first!")
        return
    
    print(f"Found {len(stem_files)} guitar stem files to process")
    
    for stem_file in tqdm(stem_files, desc="Extracting features"):
        # Create output path for features
        features_path = stem_file.parent / f"{stem_file.stem}_features.pkl"
        
        # Skip if features already exist
        if features_path.exists():
            print(f"Features already exist: {features_path}")
            continue
        
        try:
            # Extract features
            features = extractor.extract_all_features(stem_file)
            
            # Save features
            extractor.save_features(features, features_path)
            print(f"Saved features: {features_path}")
            
        except Exception as e:
            print(f"Error processing {stem_file}: {e}")


def create_feature_summary(data_dir: Union[str, Path]) -> pd.DataFrame:
    """
    Create a summary of all extracted features.
    
    Args:
        data_dir: Path to training data directory
        
    Returns:
        DataFrame with feature summary
    """
    data_dir = Path(data_dir)
    feature_files = list(data_dir.rglob("*_features.pkl"))
    
    if not feature_files:
        print(f"No feature files found in {data_dir}")
        return pd.DataFrame()
    
    extractor = AudioFeatureExtractor()
    summary_data = []
    
    for feature_file in tqdm(feature_files, desc="Creating summary"):
        try:
            features = extractor.load_features(feature_file)
            
            # Extract summary statistics
            summary = {
                'file': feature_file.name,
                'duration': features.get('duration', 0),
                'n_frames': features.get('n_frames', 0),
                'tempo': features.get('tempo', 0),
                'mean_spectral_centroid': np.mean(features.get('spectral_centroid', [0])),
                'mean_spectral_rolloff': np.mean(features.get('spectral_rolloff', [0])),
                'mean_zero_crossing_rate': np.mean(features.get('zero_crossing_rate', [0])),
                'harmonic_ratio': features.get('harmonic_ratio', 0),
                'percussive_ratio': features.get('percussive_ratio', 0),
                'n_onsets': len(features.get('onsets', [])),
            }
            
            summary_data.append(summary)
            
        except Exception as e:
            print(f"Error processing {feature_file}: {e}")
    
    return pd.DataFrame(summary_data)


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) != 2:
        print("Usage: python feature_extractor.py <data_directory>")
        sys.exit(1)
    
    data_directory = sys.argv[1]
    
    # Extract features
    extract_features_for_training_data(data_directory)
    
    # Create summary
    summary_df = create_feature_summary(data_directory)
    if not summary_df.empty:
        summary_path = Path(data_directory) / "feature_summary.csv"
        summary_df.to_csv(summary_path, index=False)
        print(f"Feature summary saved to: {summary_path}")
        print(f"\nSummary statistics:")
        print(summary_df.describe())
