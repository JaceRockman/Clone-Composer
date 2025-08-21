"""
Basic tests to verify the test suite setup is working.
"""

import pytest
import numpy as np
from pathlib import Path


def test_imports():
    """Test that all required modules can be imported."""
    try:
        import torch
        import torchaudio
        import librosa
        import numpy as np
        import pandas as pd
        print("✅ All required modules imported successfully")
    except ImportError as e:
        pytest.fail(f"Failed to import required module: {e}")


def test_fixtures(temp_dir, sample_audio_file, sample_stereo_audio_file, sample_chart_file):
    """Test that all fixtures are working correctly."""
    # Test temp_dir fixture
    assert temp_dir.exists()
    assert temp_dir.is_dir()
    
    # Test sample_audio_file fixture
    assert sample_audio_file.exists()
    assert sample_audio_file.suffix in ['.wav', '.mp3']
    
    # Test sample_stereo_audio_file fixture
    assert sample_stereo_audio_file.exists()
    assert sample_stereo_audio_file.suffix in ['.wav', '.mp3']
    
    # Test sample_chart_file fixture
    assert sample_chart_file.exists()
    assert sample_chart_file.suffix == '.chart'
    
    print("✅ All fixtures working correctly")


def test_audio_file_loading(sample_audio_file):
    """Test that test audio files can be loaded."""
    import torchaudio
    
    # Load the audio file
    waveform, sample_rate = torchaudio.load(str(sample_audio_file))
    
    # Check basic properties
    assert len(waveform.shape) == 2  # (channels, samples)
    assert waveform.shape[1] > 0  # Has samples
    assert sample_rate > 0  # Valid sample rate
    
    print("✅ Audio file loading working correctly")


def test_chart_file_generation(sample_chart_file):
    """Test that generated chart files are valid."""
    # Read the chart file
    with open(sample_chart_file, 'r') as f:
        content = f.read()
    
    # Check that it contains expected sections
    assert '[Song]' in content
    assert '[SyncTrack]' in content
    assert '[ExpertSingle]' in content
    
    # Check that it has some note data
    assert 'N 0 0' in content
    assert 'N 1 0' in content
    
    print("✅ Chart file generation working correctly")

if __name__ == "__main__":
    # Run basic tests
    test_imports()
    print("Basic test suite setup is working correctly!")
