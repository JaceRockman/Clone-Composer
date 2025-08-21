"""
Pytest fixtures for audio processing tests.
"""

import pytest
import numpy as np
import torch
import torchaudio
from pathlib import Path
import tempfile
import shutil


@pytest.fixture
def temp_dir():
    """Create a temporary directory for test outputs."""
    temp_dir = Path(tempfile.mkdtemp())
    yield temp_dir
    # Cleanup
    if temp_dir.exists():
        shutil.rmtree(temp_dir)


@pytest.fixture
def sample_audio_file():
    """Get a sample mono audio file from test samples."""
    # Use the smallest file for faster tests
    audio_path = Path("tests/test_samples/songs/Prog_Rock_Riffs/Progressive Rock Riffs - Diego Budicin.mp3")
    if not audio_path.exists():
        pytest.skip(f"Test audio file not found: {audio_path}")
    return audio_path


@pytest.fixture
def sample_stereo_audio_file():
    """Get a sample stereo audio file from test samples."""
    # Use the smallest file for faster tests
    audio_path = Path("tests/test_samples/songs/Prog_Rock_Riffs/Progressive Rock Riffs - Diego Budicin.mp3")
    if not audio_path.exists():
        pytest.skip(f"Test audio file not found: {audio_path}")
    return audio_path


@pytest.fixture
def all_test_songs():
    """Get all test song files."""
    songs_dir = Path("tests/test_samples/songs")
    if not songs_dir.exists():
        pytest.skip(f"Test songs directory not found: {songs_dir}")
    
    song_files = []
    for song_dir in songs_dir.iterdir():
        if song_dir.is_dir():
            for audio_file in song_dir.glob("*.mp3"):
                song_files.append(audio_file)
    
    if not song_files:
        pytest.skip("No test song files found")
    
    return song_files


@pytest.fixture
def sample_chart_file():
    """Get a sample chart file from test samples."""
    chart_path = Path("tests/test_samples/charts/Reptilia/notes.chart")
    if not chart_path.exists():
        pytest.skip(f"Test chart file not found: {chart_path}")
    return chart_path
