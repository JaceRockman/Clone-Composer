"""
Processing module for Clone Composer.

This module contains data processing functionality for audio and charts.
"""

from .audio.audio_feature_extractor import AudioFeatureExtractor
from .audio.demucs_separator import DemucsStemSeparator
from .charts.chart_feature_extractor import ChartFeatureExtractor

__all__ = ['AudioFeatureExtractor', 'ChartFeatureExtractor', 'DemucsStemSeparator']
