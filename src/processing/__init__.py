"""
Processing module for Clone Composer.

This module contains data processing functionality for audio and charts.
"""

from .audio.feature_extractor import AudioFeatureExtractor
from .charts.chart_parser import ChartParser

__all__ = ['AudioFeatureExtractor', 'ChartParser']
