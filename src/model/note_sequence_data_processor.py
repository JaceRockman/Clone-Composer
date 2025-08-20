#!/usr/bin/env python3
"""
Data processor for note sequence training.
"""

import numpy as np
import pickle
import torch
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
from typing import Dict, List, Tuple, Optional
from sklearn.model_selection import train_test_split

from ..chart_processing.note_sequence_processor import NoteSequenceProcessor, NoteEvent


class NoteSequenceDataset(Dataset):
    """Dataset for note sequence training."""
    
    def __init__(self, 
                 audio_features: List[Dict[str, np.ndarray]],
                 note_sequences: List[List[NoteEvent]],
                 sequence_length: int = 100):
        """
        Initialize dataset.
        
        Args:
            audio_features: List of audio feature dictionaries
            note_sequences: List of note event sequences
            sequence_length: Length of sequences for training
        """
        self.audio_features = audio_features
        self.note_sequences = note_sequences
        self.sequence_length = sequence_length
        self.processor = NoteSequenceProcessor()
        
        # Create aligned sequences
        self.sequences = self._create_sequences()
    
    def _create_sequences(self) -> List[Tuple[np.ndarray, np.ndarray]]:
        """Create aligned audio-note sequences."""
        sequences = []
        
        for audio_feat, note_events in zip(self.audio_features, self.note_sequences):
            try:
                # Get audio duration
                duration = audio_feat.get('duration', 60.0)
                
                # Prepare audio features
                audio_seq = self._prepare_audio_features(audio_feat, duration)
                
                # Prepare note targets
                note_targets = self.processor.note_sequence_to_model_targets(
                    note_events, duration, self.sequence_length
                )
                
                if audio_seq is not None and note_targets is not None:
                    sequences.append((audio_seq, note_targets))
                    
            except Exception as e:
                print(f"Error processing sequence: {e}")
                continue
        
        return sequences
    
    def _prepare_audio_features(self, audio_feat: Dict[str, np.ndarray], 
                              duration: float) -> Optional[np.ndarray]:
        """Prepare audio features for model input using native resolution (no interpolation)."""
        # Use the feature extractor's approach for consistency
        from src.audio_processing.feature_extractor import AudioFeatureExtractor
        
        extractor = AudioFeatureExtractor()
        feature_matrix = extractor.get_feature_matrix_for_model(audio_feat)
        
        if feature_matrix is None or feature_matrix.size == 0:
            return None
            
        return feature_matrix
    
    def __len__(self) -> int:
        return len(self.sequences)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        audio_seq, note_targets = self.sequences[idx]
        
        return (
            torch.FloatTensor(audio_seq),
            torch.FloatTensor(note_targets)
        )


def load_note_sequence_training_data(data_dir: Path) -> Tuple[List[Dict], List[List[NoteEvent]]]:
    """
    Load training data for note sequence training.
    
    Args:
        data_dir: Directory containing training data
        
    Returns:
        Tuple of (audio_features, note_sequences)
    """
    audio_features = []
    note_sequences = []
    
    print(f"Loading note sequence training data from {data_dir}")
    
    # Find audio feature files
    audio_files = list(data_dir.glob("**/*guitar_stem_features.pkl"))
    print(f"Found {len(audio_files)} audio feature files")
    
    # Find note sequence files (we'll need to create these)
    note_files = list(data_dir.glob("**/*note_sequence.pkl"))
    print(f"Found {len(note_files)} note sequence files")
    
    if len(note_files) == 0:
        print("No note sequence files found. Converting charts to note sequences...")
        # Convert charts to note sequences
        processor = NoteSequenceProcessor()
        
        for song_folder in data_dir.iterdir():
            if not song_folder.is_dir():
                continue
            
            # Find chart file
            chart_files = list(song_folder.glob("*.chart"))
            if not chart_files:
                continue
            
            chart_path = chart_files[0]
            
            try:
                # Convert to note sequence
                note_events = processor.chart_to_note_sequence(chart_path)
                
                if note_events:
                    # Save note sequence
                    output_path = song_folder / "note_sequence.pkl"
                    processor.save_note_sequence(note_events, output_path)
                    print(f"Created note sequence for {song_folder.name}: {len(note_events)} notes")
                    
            except Exception as e:
                print(f"Error processing {song_folder.name}: {e}")
        
        # Reload note files
        note_files = list(data_dir.glob("**/*note_sequence.pkl"))
        print(f"Created {len(note_files)} note sequence files")
    
    # Match audio features with note sequences
    matched_pairs = []
    
    for audio_file in audio_files:
        # Find corresponding note sequence file
        song_folder = audio_file.parent
        note_file = song_folder / "note_sequence.pkl"
        
        if note_file.exists():
            matched_pairs.append((audio_file, note_file))
        else:
            print(f"No note sequence found for {audio_file}")
    
    print(f"Matched {len(matched_pairs)} audio-note pairs")
    
    # Load matched pairs
    for audio_file, note_file in matched_pairs:
        try:
            # Load audio features
            with open(audio_file, 'rb') as f:
                audio_feat = pickle.load(f)
            
            # Load note sequence
            with open(note_file, 'rb') as f:
                note_seq = pickle.load(f)
            
            if len(note_seq) > 0:  # Only include songs with notes
                audio_features.append(audio_feat)
                note_sequences.append(note_seq)
                
        except Exception as e:
            print(f"Error loading {audio_file}: {e}")
    
    print(f"Successfully loaded {len(audio_features)} training pairs")
    return audio_features, note_sequences


def create_note_sequence_dataloaders(data_dir: Path,
                                   sequence_length: int = 100,
                                   batch_size: int = 8,
                                   test_size: float = 0.2) -> Tuple[DataLoader, DataLoader]:
    """
    Create train and validation dataloaders for note sequence training.
    
    Args:
        data_dir: Directory containing training data
        sequence_length: Length of sequences
        batch_size: Batch size
        test_size: Fraction for validation
        
    Returns:
        Tuple of (train_loader, val_loader)
    """
    # Load data
    audio_features, note_sequences = load_note_sequence_training_data(data_dir)
    
    if len(audio_features) == 0:
        raise ValueError(f"No training data found in {data_dir}")
    
    # Split into train/val
    if len(audio_features) > 1:
        indices = list(range(len(audio_features)))
        train_indices, val_indices = train_test_split(
            indices, test_size=test_size, random_state=42
        )
        
        train_audio = [audio_features[i] for i in train_indices]
        train_notes = [note_sequences[i] for i in train_indices]
        val_audio = [audio_features[i] for i in val_indices]
        val_notes = [note_sequences[i] for i in val_indices]
    else:
        # Single sample - use for both train and val
        train_audio = val_audio = audio_features
        train_notes = val_notes = note_sequences
    
    # Create datasets
    train_dataset = NoteSequenceDataset(train_audio, train_notes, sequence_length)
    val_dataset = NoteSequenceDataset(val_audio, val_notes, sequence_length)
    
    print(f"Train dataset size: {len(train_dataset)}")
    print(f"Val dataset size: {len(val_dataset)}")
    
    # Create dataloaders
    train_loader = DataLoader(
        train_dataset, batch_size=min(batch_size, len(train_dataset)), shuffle=True, drop_last=False
    )
    val_loader = DataLoader(
        val_dataset, batch_size=min(batch_size, len(val_dataset)), shuffle=False, drop_last=False
    )
    
    return train_loader, val_loader


if __name__ == "__main__":
    # Test data loading
    data_dir = Path("data/quick_training_data")
    
    try:
        train_loader, val_loader = create_note_sequence_dataloaders(data_dir, batch_size=2)
        
        # Test batch
        for batch_idx, (audio_feat, note_targets) in enumerate(train_loader):
            print(f"Batch {batch_idx}:")
            print(f"  Audio features shape: {audio_feat.shape}")
            print(f"  Note targets shape: {note_targets.shape}")
            print(f"  Note targets sample: {note_targets[0, :5]}")  # First 5 time steps
            break
            
    except Exception as e:
        print(f"Error: {e}")
