"""
Training module for Clone Composer.

This module contains the training pipeline for the Clone Hero chart generation model.
"""

from .train_model import train_model, AudioNoteDataset
from .prepare_training_data import process_training_data
from .export_model import ModelExporter

__all__ = ['train_model', 'AudioNoteDataset', 'process_training_data', 'ModelExporter']
