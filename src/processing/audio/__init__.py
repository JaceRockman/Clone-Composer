"""
Audio processing module for Clone Composer.

This module contains audio feature extraction and preprocessing functionality.
"""

from .feature_extractor import AudioFeatureExtractor
from .feature_preprocessor import FeaturePreprocessor

__all__ = ['AudioFeatureExtractor', 'FeaturePreprocessor']
