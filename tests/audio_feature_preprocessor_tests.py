"""
Tests for the audio feature preprocessor module.
"""

import pytest
import numpy as np
from pathlib import Path

from src.processing.audio.audio_feature_preprocessor import AudioFeaturePreprocessor


class TestAudioFeaturePreprocessor:
    """Test cases for AudioFeaturePreprocessor class."""
    
    @pytest.fixture
    def preprocessor(self):
        """Create an AudioFeaturePreprocessor instance."""
        return AudioFeaturePreprocessor()
    
    @pytest.fixture
    def sample_chart_features(self):
        """Create sample chart features for testing."""
        # Create realistic sample data
        n_frames = 1000
        sample_rate = 48000
        hop_length = 256
        
        # Timing features
        onset_times = np.array([0.1, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0])
        onset_frames = (onset_times * sample_rate / hop_length).astype(int)
        onset_strength = np.random.random(len(onset_times))
        tempo = 120.0
        beat_times = np.arange(0, 3.5, 60.0/tempo)
        tempo_changes = np.array([tempo])
        
        # Pitch features
        f0 = np.random.random(n_frames) * 200 + 100  # 100-300 Hz
        voiced_flags = np.random.choice([True, False], n_frames)
        voiced_probs = np.random.random(n_frames)
        voiced_probabilities = voiced_probs  # Add alias for the preprocessor
        midi_notes = np.random.randint(60, 84, n_frames)  # C4 to C6
        chroma = np.random.random((12, n_frames))
        pitch_classes = np.random.randint(0, 12, n_frames)
        
        # Add required metadata
        n_frames_total = n_frames
        sample_rate = 48000
        hop_length = 256
        
        # Duration features
        spectral_centroid = np.random.random(n_frames) * 2000 + 500
        rms_energy = np.random.random(n_frames) * 0.5 + 0.1
        spectral_rolloff = np.random.random(n_frames) * 4000 + 1000
        zero_crossing_rate = np.random.random(n_frames) * 0.1
        spectral_bandwidth = np.random.random(n_frames) * 1000 + 200
        
        # Structure features
        mfcc = np.random.random((13, n_frames))
        spectral_contrast = np.random.random((7, n_frames))
        harmonic_energy = np.random.random(n_frames) * 0.5 + 0.1
        
        return {
            'onset_times': onset_times,
            'onset_frames': onset_frames,
            'onset_strength': onset_strength,
            'tempo': tempo,
            'beat_times': beat_times,
            'tempo_changes': tempo_changes,
            'f0': f0,
            'voiced_flags': voiced_flags,
            'voiced_probs': voiced_probs,
            'voiced_probabilities': voiced_probabilities,
            'midi_notes': midi_notes,
            'chroma': chroma,
            'pitch_classes': pitch_classes,
            'spectral_centroid': spectral_centroid,
            'rms_energy': rms_energy,
            'spectral_rolloff': spectral_rolloff,
            'zero_crossing_rate': zero_crossing_rate,
            'spectral_bandwidth': spectral_bandwidth,
            'mfcc': mfcc,
            'spectral_contrast': spectral_contrast,
            'harmonic_energy': harmonic_energy,
            'n_frames': n_frames_total,
            'sample_rate': sample_rate,
            'hop_length': hop_length
        }
    
    def test_initialization_default(self):
        """Test preprocessor initialization with default parameters."""
        preprocessor = AudioFeaturePreprocessor()
        
        assert preprocessor.duration_method == 'rms_energy'
        assert preprocessor.pitch_method == 'f0'
        assert preprocessor.use_mfcc == 'full'
    
    def test_initialization_custom_params(self):
        """Test preprocessor initialization with custom parameters."""
        preprocessor = AudioFeaturePreprocessor(
            pitch_method='chroma',
            duration_method='voiced_probabilities',
            use_mfcc='none'
        )
        
        assert preprocessor.duration_method == 'voiced_probabilities'
        assert preprocessor.pitch_method == 'chroma'
        assert preprocessor.use_mfcc == 'none'
    
    def test_initialization_invalid_duration_method(self):
        """Test initialization with invalid duration method."""
        with pytest.raises(ValueError, match="duration_method must be one of"):
            AudioFeaturePreprocessor(duration_method='invalid')
    
    def test_initialization_invalid_pitch_method(self):
        """Test initialization with invalid pitch method."""
        with pytest.raises(ValueError, match="pitch_method must be one of"):
            AudioFeaturePreprocessor(pitch_method='invalid')
    
    def test_preprocess_features_basic(self, preprocessor, sample_chart_features):
        """Test basic preprocessing functionality."""
        result = preprocessor.preprocess_features(sample_chart_features)
        
        # Check result structure
        assert 'feature_matrix' in result
        assert 'metadata' in result
        
        # Check metadata
        metadata = result['metadata']
        assert metadata['n_onsets'] == 7  # 7 onsets in sample data
        assert metadata['duration_method'] == 'rms_energy'
        assert metadata['pitch_method'] == 'f0'
        assert metadata['use_mfcc'] == 'full'
        assert 'feature_names' in metadata
        
        # Check feature matrix
        feature_matrix = result['feature_matrix']
        assert isinstance(feature_matrix, np.ndarray)
        assert feature_matrix.shape[0] == 7  # One row per onset
        
        # Check that feature matrix has reasonable values
        assert not np.any(np.isnan(feature_matrix))
        assert not np.any(np.isinf(feature_matrix))
    
    def test_preprocess_features_no_onsets(self, preprocessor):
        """Test preprocessing with no onsets."""
        # Create features with no onsets
        empty_features = {
            'onset_times': np.array([]),
            'onset_frames': np.array([]),
            'onset_strength': np.array([]),
            'tempo': 120.0,
            'beat_times': np.array([]),
            'tempo_changes': np.array([]),
            'f0': np.array([]),
            'voiced_flags': np.array([]),
            'voiced_probs': np.array([]),
            'midi_notes': np.array([]),
            'chroma': np.array([]),
            'pitch_classes': np.array([]),
            'spectral_centroid': np.array([]),
            'rms_energy': np.array([]),
            'spectral_rolloff': np.array([]),
            'zero_crossing_rate': np.array([]),
            'spectral_bandwidth': np.array([]),
            'mfcc': np.array([]),
            'spectral_contrast': np.array([]),
            'harmonic_energy': np.array([]),
            'n_frames': 0,
            'sample_rate': 48000,
            'hop_length': 256
        }
        
        result = preprocessor.preprocess_features(empty_features)
        
        # Should return empty result
        assert result['feature_matrix'].shape[0] == 0
        assert result['metadata']['n_onsets'] == 0
    
    def test_preprocess_features_rms_energy_duration(self, sample_chart_features):
        """Test preprocessing with RMS energy duration method."""
        preprocessor = AudioFeaturePreprocessor(duration_method='rms_energy')
        result = preprocessor.preprocess_features(sample_chart_features)
        
        metadata = result['metadata']
        assert metadata['duration_method'] == 'rms_energy'
        
        # Check that durations are calculated
        feature_matrix = result['feature_matrix']
        assert feature_matrix.shape[0] > 0
    
    def test_preprocess_features_voiced_probabilities_duration(self, sample_chart_features):
        """Test preprocessing with voiced probabilities duration method."""
        preprocessor = AudioFeaturePreprocessor(duration_method='voiced_probabilities')
        result = preprocessor.preprocess_features(sample_chart_features)
        
        metadata = result['metadata']
        assert metadata['duration_method'] == 'voiced_probabilities'
        
        # Check that durations are calculated
        feature_matrix = result['feature_matrix']
        assert feature_matrix.shape[0] > 0
    
    def test_preprocess_features_f0_pitch(self, sample_chart_features):
        """Test preprocessing with F0 pitch method."""
        preprocessor = AudioFeaturePreprocessor(pitch_method='f0')
        result = preprocessor.preprocess_features(sample_chart_features)
        
        metadata = result['metadata']
        assert metadata['pitch_method'] == 'f0'
        
        # Check that pitch features are included
        feature_matrix = result['feature_matrix']
        assert feature_matrix.shape[0] > 0
    
    def test_preprocess_features_chroma_pitch(self, sample_chart_features):
        """Test preprocessing with chroma pitch method."""
        preprocessor = AudioFeaturePreprocessor(pitch_method='chroma')
        result = preprocessor.preprocess_features(sample_chart_features)
        
        metadata = result['metadata']
        assert metadata['pitch_method'] == 'chroma'
        
        # Check that pitch features are included
        feature_matrix = result['feature_matrix']
        assert feature_matrix.shape[0] > 0
    
    def test_preprocess_features_midi_notes_pitch(self, sample_chart_features):
        """Test preprocessing with MIDI notes pitch method."""
        preprocessor = AudioFeaturePreprocessor(pitch_method='midi_notes')
        result = preprocessor.preprocess_features(sample_chart_features)
        
        metadata = result['metadata']
        assert metadata['pitch_method'] == 'midi_notes'
        
        # Check that pitch features are included
        feature_matrix = result['feature_matrix']
        assert feature_matrix.shape[0] > 0
    
    def test_preprocess_features_pitch_classes_pitch(self, sample_chart_features):
        """Test preprocessing with pitch classes pitch method."""
        preprocessor = AudioFeaturePreprocessor(pitch_method='pitch_classes')
        result = preprocessor.preprocess_features(sample_chart_features)
        
        metadata = result['metadata']
        assert metadata['pitch_method'] == 'pitch_classes'
        
        # Check that pitch features are included
        feature_matrix = result['feature_matrix']
        assert feature_matrix.shape[0] > 0
    
    def test_preprocess_features_full_mfcc(self, sample_chart_features):
        """Test preprocessing with full MFCC features."""
        preprocessor = AudioFeaturePreprocessor(use_mfcc='full')
        result = preprocessor.preprocess_features(sample_chart_features)
        
        metadata = result['metadata']
        assert metadata['use_mfcc'] == 'full'
        
        # Check that MFCC features are included
        feature_matrix = result['feature_matrix']
        assert feature_matrix.shape[0] > 0
    
    def test_preprocess_features_no_mfcc(self, sample_chart_features):
        """Test preprocessing without MFCC features."""
        preprocessor = AudioFeaturePreprocessor(use_mfcc='none')
        result = preprocessor.preprocess_features(sample_chart_features)
        
        metadata = result['metadata']
        assert metadata['use_mfcc'] == 'none'
        
        # Check that features are still included
        feature_matrix = result['feature_matrix']
        assert feature_matrix.shape[0] > 0
    
    def test_preprocess_features_timing_accuracy(self, preprocessor, sample_chart_features):
        """Test that timing information is preserved accurately."""
        result = preprocessor.preprocess_features(sample_chart_features)
        feature_matrix = result['feature_matrix']
        
        # Check that onset times are preserved
        original_onset_times = sample_chart_features['onset_times']
        
        for i, original_time in enumerate(original_onset_times):
            # Find corresponding row in feature matrix
            # First column should be onset time
            onset_time_in_matrix = feature_matrix[i, 0]
            assert abs(onset_time_in_matrix - original_time) < 0.001
    
    def test_preprocess_features_duration_calculation(self, preprocessor, sample_chart_features):
        """Test that duration calculation works correctly."""
        result = preprocessor.preprocess_features(sample_chart_features)
        feature_matrix = result['feature_matrix']
        
        # Check that durations are reasonable
        # Durations should be positive and not too large
        for row in feature_matrix:
            # Duration features should be in specific columns
            # This depends on the exact feature layout
            duration_features = row[1:]  # Skip onset time
            assert not np.any(np.isnan(duration_features))
            assert not np.any(np.isinf(duration_features))
    
    def test_preprocess_features_pitch_extraction(self, preprocessor, sample_chart_features):
        """Test that pitch features are extracted correctly."""
        result = preprocessor.preprocess_features(sample_chart_features)
        feature_matrix = result['feature_matrix']
        
        # Check that pitch features are included
        # This depends on the exact feature layout
        assert feature_matrix.shape[1] > 1  # Should have more than just onset time
        
        # Check that pitch features are reasonable
        for row in feature_matrix:
            pitch_features = row[1:]  # Skip onset time
            assert not np.any(np.isnan(pitch_features))
            assert not np.any(np.isinf(pitch_features))
    
    def test_preprocess_features_feature_names(self, preprocessor, sample_chart_features):
        """Test that feature names are correctly specified."""
        result = preprocessor.preprocess_features(sample_chart_features)
        metadata = result['metadata']
        
        feature_names = metadata['feature_names']
        assert isinstance(feature_names, list)
        assert len(feature_names) > 0
        
        # First feature should be onset time
        assert 'onset_time' in feature_names[0] or 'time' in feature_names[0]
    
    def test_preprocess_features_consistency(self, sample_chart_features):
        """Test that preprocessing is consistent across multiple runs."""
        preprocessor = AudioFeaturePreprocessor()
        
        # Run preprocessing multiple times
        result1 = preprocessor.preprocess_features(sample_chart_features)
        result2 = preprocessor.preprocess_features(sample_chart_features)
        
        # Results should be identical
        np.testing.assert_array_equal(result1['feature_matrix'], result2['feature_matrix'])
        assert result1['metadata'] == result2['metadata']
    
    def test_preprocess_features_edge_cases(self, preprocessor):
        """Test preprocessing with edge case data that produces NaN values."""
        # Create edge case features that will cause issues
        edge_features = {
            'onset_times': np.array([0.0, 0.001, 999.999]),
            'onset_frames': np.array([0, 1, 2]),
            'onset_strength': np.array([0.0, 0.5, 1.0]),
            'tempo': 60.0,  # Very slow tempo
            'beat_times': np.array([0.0, 1.0, 2.0]),
            'tempo_changes': np.array([60.0]),
            'f0': np.array([50.0, 100.0, 2000.0]),  # Very low and very high frequencies
            'voiced_flags': np.array([True, False, True]),
            'voiced_probs': np.array([0.0, 0.5, 1.0]),
            'voiced_probabilities': np.array([0.0, 0.5, 1.0]),
            'midi_notes': np.array([21, 60, 108]),  # Very low and very high MIDI notes
            'chroma': np.random.random((12, 3)),
            'pitch_classes': np.array([0, 6, 11]),
            'spectral_centroid': np.array([100.0, 1000.0, 10000.0]),
            'rms_energy': np.array([0.001, 0.5, 1.0]),
            'spectral_rolloff': np.array([500.0, 2000.0, 8000.0]),
            'zero_crossing_rate': np.array([0.0, 0.05, 0.1]),
            'spectral_bandwidth': np.array([100.0, 500.0, 2000.0]),
            'mfcc': np.random.random((13, 3)),
            'spectral_contrast': np.random.random((7, 3)),
            'harmonic_energy': np.array([0.001, 0.5, 1.0]),
            'n_frames': 3,
            'sample_rate': 48000,
            'hop_length': 256
        }
        
        # This should produce NaN values due to empty segments when extracting features
        result = preprocessor.preprocess_features(edge_features)
        
        # Check that the result contains NaN values, indicating the problematic data was detected
        feature_matrix = result['feature_matrix']
        assert np.any(np.isnan(feature_matrix)), "Expected NaN values due to problematic edge case data"
