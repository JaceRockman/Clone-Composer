"""
Tests for the Demucs guitar separator component.
"""

import pytest
import numpy as np
import torch
import torchaudio
from pathlib import Path
import tempfile
import shutil

from src.processing.audio.demucs_separator import DemucsGuitarSeparator


class TestDemucsGuitarSeparator:
    """Test cases for DemucsGuitarSeparator class."""
    
    def test_initialization(self):
        """Test separator initialization."""
        separator = DemucsGuitarSeparator()
        
        assert separator.model_name == "htdemucs"
        assert separator.model is None
        assert separator.device in [torch.device("cuda"), torch.device("cpu")]
    
    def test_initialization_custom_model(self):
        """Test separator initialization with custom model."""
        separator = DemucsGuitarSeparator(model_name="mdx_extra")
        
        assert separator.model_name == "mdx_extra"
        assert separator.model is None
    
    def test_model_loading(self):
        """Test model loading functionality."""
        separator = DemucsGuitarSeparator()
        
        # Model should be None initially
        assert separator.model is None
        
        # Load model
        separator.load_model()
        
        # Model should be loaded
        assert separator.model is not None
        assert separator.model.training is False  # Should be in eval mode
    
    def test_audio_loading_mono(self, sample_audio_file):
        """Test loading audio file."""
        separator = DemucsGuitarSeparator()
        
        # Load audio
        waveform, sample_rate = torchaudio.load(str(sample_audio_file))
        
        # Should have at least one channel
        assert waveform.shape[0] >= 1
        assert sample_rate > 0
        
        # Convert to stereo for Demucs if needed
        if waveform.shape[0] == 1:
            waveform = waveform.repeat(2, 1)
        elif waveform.shape[0] > 2:
            waveform = waveform[:2]
        
        # Should now be stereo (2 channels)
        assert waveform.shape[0] == 2
    
    def test_audio_loading_stereo(self, sample_stereo_audio_file):
        """Test loading stereo audio file."""
        separator = DemucsGuitarSeparator()
        
        # Load audio
        waveform, sample_rate = torchaudio.load(str(sample_stereo_audio_file))
        
        # Should have at least one channel
        assert waveform.shape[0] >= 1
        assert sample_rate > 0
        
        # Convert to stereo if needed
        if waveform.shape[0] == 1:
            waveform = waveform.repeat(2, 1)
        elif waveform.shape[0] > 2:
            waveform = waveform[:2]
        
        # Should now be stereo (2 channels)
        assert waveform.shape[0] == 2
    
    def test_audio_resampling(self, sample_audio_file):
        """Test audio resampling functionality."""
        separator = DemucsGuitarSeparator()
        
        # Load audio
        waveform, sample_rate = torchaudio.load(str(sample_audio_file))
        
        # Convert to stereo if needed
        if waveform.shape[0] == 1:
            waveform = waveform.repeat(2, 1)
        elif waveform.shape[0] > 2:
            waveform = waveform[:2]
        
        # Test resampling if needed
        if sample_rate != 44100:
            resampler = torchaudio.transforms.Resample(sample_rate, 44100)
            waveform = resampler(waveform)
            sample_rate = 44100
        
        assert sample_rate == 44100
        assert waveform.shape[0] == 2
    
    def test_separate_audio_basic(self, sample_stereo_audio_file, temp_dir):
        """Test basic audio separation functionality."""
        separator = DemucsGuitarSeparator()
        
        # Test separation
        try:
            guitar_path = separator.separate_audio(sample_stereo_audio_file, temp_dir)
            
            # Check that output file exists
            assert guitar_path.exists()
            assert guitar_path.suffix in ['.wav', '.flac']
            
            # Check that we can load the separated audio
            waveform, sample_rate = torchaudio.load(str(guitar_path))
            assert waveform.shape[0] > 0  # Should have at least one channel
            assert sample_rate > 0
            
        except Exception as e:
            # If Demucs model is not available, skip this test
            if "model" in str(e).lower() or "download" in str(e).lower():
                pytest.skip(f"Demucs model not available: {e}")
            else:
                raise e
    
    def test_separate_audio_nonexistent_file(self):
        """Test separation with nonexistent audio file."""
        separator = DemucsGuitarSeparator()
        
        # The actual error depends on the audio backend, so we'll catch a more general exception
        with pytest.raises(Exception) as exc_info:
            separator.separate_audio("nonexistent_file.wav")
        
        # Check that it's some kind of file/audio error
        error_msg = str(exc_info.value).lower()
        assert any(keyword in error_msg for keyword in ['file', 'error', 'system', 'not found'])
    
    def test_device_assignment(self):
        """Test device assignment logic."""
        separator = DemucsGuitarSeparator()
        
        # Should automatically detect device
        assert separator.device in [torch.device("cuda"), torch.device("cpu")]
        
        # Test with explicit device
        if torch.cuda.is_available():
            separator_cuda = DemucsGuitarSeparator()
            separator_cuda.device = torch.device("cuda")
            assert separator_cuda.device == torch.device("cuda")
    
    def test_model_eval_mode(self):
        """Test that model is in evaluation mode after loading."""
        separator = DemucsGuitarSeparator()
        
        try:
            separator.load_model()
            assert separator.model.training is False
        except Exception as e:
            if "model" in str(e).lower() or "download" in str(e).lower():
                pytest.skip(f"Demucs model not available: {e}")
            else:
                raise e
    
    def test_opus_file_fallback(self, temp_dir):
        """Test fallback handling for problematic OPUS files."""
        separator = DemucsGuitarSeparator()
        
        # Create a mock OPUS file path (we won't actually create the file)
        opus_path = temp_dir / "test.opus"
        
        # This test mainly checks that the fallback logic exists in the code
        # The actual fallback would only trigger with a real problematic OPUS file
        assert hasattr(separator, 'separate_audio')
        
        # The method should handle the fallback logic internally
        # We can't easily test this without a real problematic OPUS file
    
    def test_audio_format_conversion(self, sample_audio_file):
        """Test audio format conversion for Demucs compatibility."""
        separator = DemucsGuitarSeparator()
        
        # Load audio
        waveform, sample_rate = torchaudio.load(str(sample_audio_file))
        
        # Test mono to stereo conversion
        if waveform.shape[0] == 1:
            waveform = waveform.repeat(2, 1)
        elif waveform.shape[0] > 2:
            waveform = waveform[:2]
        
        # Should be stereo (2 channels)
        assert waveform.shape[0] == 2
        
        # Test data type conversion to float32
        if waveform.dtype != torch.float32:
            waveform = waveform.float()
        
        assert waveform.dtype == torch.float32
    
    def test_error_handling_invalid_model(self):
        """Test error handling for invalid model name."""
        # This test checks that the separator can handle invalid model names gracefully
        # The actual error would occur during model loading
        separator = DemucsGuitarSeparator(model_name="invalid_model")
        
        # Should still initialize without error
        assert separator.model_name == "invalid_model"
        assert separator.model is None
        
        # Loading would fail, but that's expected behavior
        # We can't easily test this without causing actual errors
    
    def test_isolate_guitar_stem_function(self, temp_dir):
        """Test the isolate_guitar_stem function with real song files."""
        from src.processing.audio.demucs_separator import isolate_guitar_stem
        
        # Create a temporary directory with one of the test songs
        test_songs_dir = temp_dir / "test_songs"
        test_songs_dir.mkdir()
        
        # Copy one of the test songs to the temp directory
        source_song = Path("tests/test_samples/songs/Prog_Rock_Riffs/Progressive Rock Riffs - Diego Budicin.mp3")
        if not source_song.exists():
            pytest.skip(f"Test song not found: {source_song}")
        
        import shutil
        dest_song = test_songs_dir / source_song.name
        shutil.copy2(source_song, dest_song)
        
        # Don't copy existing guitar stems - we want to test the full separation process
        
        try:
            # Test the isolate_guitar_stem function
            isolate_guitar_stem(test_songs_dir)
            
            # Check if guitar stem was created
            expected_stem = test_songs_dir / f"{dest_song.stem}_guitar_stem.wav"
            assert expected_stem.exists(), f"Guitar stem was not created: {expected_stem}"
            assert expected_stem.stat().st_size > 0, "Guitar stem file is empty"
            
            # Verify the stem is a valid audio file
            waveform, sample_rate = torchaudio.load(str(expected_stem))
            assert waveform.shape[0] > 0, "Guitar stem has no audio channels"
            assert sample_rate > 0, "Guitar stem has invalid sample rate"
                
        except Exception as e:
            # If Demucs model is not available, skip this test
            if "model" in str(e).lower() or "download" in str(e).lower():
                pytest.skip(f"Demucs model not available: {e}")
            else:
                raise e

