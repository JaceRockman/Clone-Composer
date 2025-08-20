"""
Model architectures module for Clone Composer.

This module contains model architecture definitions.
"""

from .note_sequence_model import AudioToNoteSequenceModel, create_note_sequence_model

__all__ = ['AudioToNoteSequenceModel', 'create_note_sequence_model']
