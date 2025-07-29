"""
Audio Analysis Module

This module provides audio processing and feature extraction capabilities
for Clone Hero chart generation.
"""

from .audio_processor import AudioProcessor, analyze_song, AudioFeatures, BeatAnalysis, OnsetAnalysis

__all__ = [
    'AudioProcessor',
    'analyze_song',
    'AudioFeatures',
    'BeatAnalysis',
    'OnsetAnalysis'
]