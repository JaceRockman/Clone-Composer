"""
Machine Learning Model Module

This module provides the LLM-based chart generation capabilities
and training pipeline for Clone Hero charts.
"""

from .chart_llm import ChartLLM, ChartLLMTrainer, train_chart_llm, ChartGenerationInput, ChartGenerationOutput
from .training_pipeline import process_clone_hero_charts, TrainingDataPipeline, TrainingExample

__all__ = [
    'ChartLLM',
    'ChartLLMTrainer',
    'train_chart_llm',
    'ChartGenerationInput',
    'ChartGenerationOutput',
    'process_clone_hero_charts',
    'TrainingDataPipeline',
    'TrainingExample'
]