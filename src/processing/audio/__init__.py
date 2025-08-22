"""
Audio processing module for Clone Composer.

This module contains audio feature extraction and preprocessing functionality.
"""

from .audio_feature_extractor import AudioFeatureExtractor
from .audio_feature_preprocessor import AudioFeaturePreprocessor

__all__ = ['AudioFeatureExtractor', 'AudioFeaturePreprocessor']
