"""
Audio processing module for Clone Composer.

This module contains audio feature extraction and preprocessing functionality.
"""

from .audio_feature_extractor import BaseAudioFeatureExtractor, RhythmicFeatureExtractor, HarmonicFeatureExtractor, AudioFeatureExtractor
from .audio_feature_preprocessor import AudioFeaturePreprocessor

__all__ = ['BaseAudioFeatureExtractor', 'RhythmicFeatureExtractor', 'HarmonicFeatureExtractor', 'AudioFeatureExtractor', 'AudioFeaturePreprocessor']
