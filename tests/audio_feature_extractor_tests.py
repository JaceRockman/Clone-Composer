"""
Tests for the AudioFeatureExtractor component.
"""

import pytest
import numpy as np
import torch
import torchaudio
from pathlib import Path
import tempfile
import shutil
import pickle

from src.processing.audio.audio_feature_extractor import AudioFeatureExtractor


class TestAudioFeatureExtractor:
    """Test cases for AudioFeatureExtractor class."""
    
    def test_initialization(self):
        """Test feature extractor initialization."""
        extractor = AudioFeatureExtractor()
        
        assert extractor.sample_rate == 48000
        assert extractor.hop_length == 256
    
    def test_initialization_custom_params(self):
        """Test feature extractor initialization with custom parameters."""
        extractor = AudioFeatureExtractor(sample_rate=44100, hop_length=512)
        
        assert extractor.sample_rate == 44100
        assert extractor.hop_length == 512
    
    def test_load_audio(self, sample_audio_file):
        """Test audio loading functionality."""
        extractor = AudioFeatureExtractor()
        
        # Load audio
        y, sr = extractor.load_audio(sample_audio_file)
        
        # Check audio data
        assert isinstance(y, np.ndarray)
        assert len(y) > 0
        assert sr == extractor.sample_rate
        
        # Check audio properties
        assert y.ndim == 1  # Should be mono
        assert y.dtype == np.float32 or y.dtype == np.float64
    
    def test_load_audio_nonexistent_file(self):
        """Test audio loading with nonexistent file."""
        extractor = AudioFeatureExtractor()
        
        with pytest.raises(FileNotFoundError):
            extractor.load_audio("nonexistent_file.wav")
    
    def test_extract_timing_features(self, sample_audio_file):
        """Test timing feature extraction."""
        extractor = AudioFeatureExtractor()
        
        # Load audio
        y, sr = extractor.load_audio(sample_audio_file)
        
        # Extract timing features
        timing_features = extractor.extract_timing_features(y)
        
        # Check required keys
        required_keys = ['onset_strength', 'onset_frames', 'onset_times', 'tempo', 'beat_times', 'tempo_changes']
        for key in required_keys:
            assert key in timing_features
        
        # Check data types and shapes
        assert isinstance(timing_features['onset_strength'], np.ndarray)
        assert isinstance(timing_features['onset_times'], np.ndarray)
        # Tempo can be a numpy array or float
        tempo = timing_features['tempo']
        assert isinstance(tempo, (float, np.ndarray)) or (isinstance(tempo, np.ndarray) and tempo.size == 1)
        if isinstance(tempo, np.ndarray):
            tempo = float(tempo.item())
        assert tempo > 0
    
    def test_extract_pitch_features(self, sample_audio_file):
        """Test pitch feature extraction."""
        extractor = AudioFeatureExtractor()
        
        # Load audio
        y, sr = extractor.load_audio(sample_audio_file)
        
        # Extract pitch features
        pitch_features = extractor.extract_pitch_features(y)
        
        # Check required keys
        required_keys = ['f0', 'voiced_flags', 'voiced_probs', 'midi_notes', 'chroma', 'pitch_classes']
        for key in required_keys:
            assert key in pitch_features
        
        # Check data types and shapes
        assert isinstance(pitch_features['f0'], np.ndarray)
        assert isinstance(pitch_features['voiced_probs'], np.ndarray)
        assert isinstance(pitch_features['chroma'], np.ndarray)
        
        # Check chroma shape (12 pitch classes)
        if len(pitch_features['chroma']) > 0:
            assert pitch_features['chroma'].shape[0] == 12
    
    def test_extract_duration_features(self, sample_audio_file):
        """Test duration feature extraction."""
        extractor = AudioFeatureExtractor()
        
        # Load audio
        y, sr = extractor.load_audio(sample_audio_file)
        
        # Extract duration features
        duration_features = extractor.extract_duration_features(y)
        
        # Check required keys
        required_keys = ['spectral_centroid', 'rms_energy', 'spectral_rolloff', 'zero_crossing_rate', 'spectral_bandwidth']
        for key in required_keys:
            assert key in duration_features
        
        # Check data types
        for key in required_keys:
            assert isinstance(duration_features[key], np.ndarray)
            assert len(duration_features[key]) > 0
    
    def test_extract_structure_features(self, sample_audio_file):
        """Test structure feature extraction."""
        extractor = AudioFeatureExtractor()
        
        # Load audio
        y, sr = extractor.load_audio(sample_audio_file)
        
        # Extract structure features
        structure_features = extractor.extract_structure_features(y)
        
        # Check required keys
        required_keys = ['mfcc', 'spectral_contrast', 'harmonic_energy']
        for key in required_keys:
            assert key in structure_features
        
        # Check data types
        assert isinstance(structure_features['mfcc'], np.ndarray)
        assert isinstance(structure_features['spectral_contrast'], np.ndarray)
        assert isinstance(structure_features['harmonic_energy'], np.ndarray)
        
        # Check MFCC shape (13 coefficients)
        if len(structure_features['mfcc']) > 0:
            assert structure_features['mfcc'].shape[0] == 13
    
    def test_extract_all_features(self, sample_audio_file):
        """Test complete feature extraction pipeline."""
        extractor = AudioFeatureExtractor()
        
        # Extract all features
        all_features = extractor.extract_all_features(sample_audio_file)
        
        # Check metadata
        assert 'duration' in all_features
        assert 'sample_rate' in all_features
        assert 'n_frames' in all_features
        assert all_features['sample_rate'] == extractor.sample_rate
        assert all_features['duration'] > 0
        
        # Check chart features
        assert 'chart_features' in all_features
        chart_features = all_features['chart_features']
        
        # Check chart feature keys
        chart_keys = ['onset_times', 'onset_frames', 'onset_strength', 'tempo', 'beat_times',
                     'f0', 'voiced_probs', 'voiced_flags', 'midi_notes', 'chroma', 'pitch_classes',
                     'spectral_centroid', 'rms_energy', 'spectral_rolloff', 'mfcc', 'harmonic_energy']
        
        for key in chart_keys:
            assert key in chart_features
    
    def test_save_and_load_features(self, sample_audio_file, temp_dir):
        """Test feature saving and loading functionality."""
        extractor = AudioFeatureExtractor()
        
        # Extract features
        features = extractor.extract_all_features(sample_audio_file)
        
        # Save features
        features_path = temp_dir / "test_features.pkl"
        extractor.save_raw_features(features, features_path)
        
        # Check file was created
        assert features_path.exists()
        assert features_path.stat().st_size > 0
        
        # Load features
        loaded_features = extractor.load_raw_features(features_path)
        
        # Check loaded features match original
        assert 'duration' in loaded_features
        assert 'sample_rate' in loaded_features
        assert 'chart_features' in loaded_features
        assert loaded_features['duration'] == features['duration']
        assert loaded_features['sample_rate'] == features['sample_rate']
