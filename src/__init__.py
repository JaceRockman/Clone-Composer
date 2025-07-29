"""
Clone Hero Chart Generator

An AI-powered system for generating Clone Hero charts from audio files.
"""

__version__ = "1.0.0"
__author__ = "Clone Composer Team"
__description__ = "AI-powered Clone Hero chart generation from audio files"

from .audio_analysis.audio_processor import AudioProcessor, analyze_song
from .chart_generator.chart_generator import ChartGenerator, ChartGenerationConfig, generate_chart_from_audio
from .chart_generator.chart_parser import ChartParser, parse_chart_file
from .ml_model.training_pipeline import process_clone_hero_charts
from .ml_model.chart_llm import ChartLLM, ChartLLMTrainer, train_chart_llm

__all__ = [
    'AudioProcessor',
    'analyze_song',
    'ChartGenerator',
    'ChartGenerationConfig',
    'generate_chart_from_audio',
    'ChartParser',
    'parse_chart_file',
    'process_clone_hero_charts',
    'ChartLLM',
    'ChartLLMTrainer',
    'train_chart_llm'
]