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
    """Dataset for note sequence training with variable sequence lengths."""
    
    def __init__(self, 
                 audio_features: List[Dict[str, np.ndarray]],
                 note_sequences: List[List[NoteEvent]]):
        """
        Initialize dataset.
        
        Args:
            audio_features: List of audio feature dictionaries
            note_sequences: List of note event sequences
        """
        self.audio_features = audio_features
        self.note_sequences = note_sequences
        self.processor = NoteSequenceProcessor()
        
        # Create aligned sequences
        self.sequences = self._create_sequences()
    
    def _create_sequences(self) -> List[Tuple[np.ndarray, np.ndarray]]:
        """Create aligned audio-note sequences with variable lengths."""
        sequences = []
        
        for audio_feat, note_events in zip(self.audio_features, self.note_sequences):
            try:
                # Get audio duration
                duration = audio_feat.get('duration', 60.0)
                
                # Prepare audio features (variable length)
                audio_seq = self._prepare_audio_features(audio_feat)
                
                # Prepare note targets (variable length)
                note_targets = self._prepare_note_targets(note_events, duration)
                
                if audio_seq is not None and note_targets is not None:
                    sequences.append((audio_seq, note_targets))
                    
            except Exception as e:
                print(f"Error processing sequence: {e}")
                continue
        
        return sequences
    
    def _prepare_audio_features(self, audio_feat: Dict[str, np.ndarray]) -> Optional[np.ndarray]:
        """Prepare audio features for model input using onset-based features."""
        from src.processing.audio.feature_preprocessor import FeaturePreprocessor
        
        preprocessor = FeaturePreprocessor()
        processed = preprocessor.preprocess_features(audio_feat)
        
        feature_matrix = processed['feature_matrix']
        
        if feature_matrix is None or feature_matrix.size == 0:
            return None
            
        return feature_matrix
    
    def _prepare_note_targets(self, note_events: List[NoteEvent], duration: float) -> Optional[np.ndarray]:
        """Prepare note targets aligned with onset times."""
        if not note_events:
            return None
        
        # Get onset times from the audio features
        from src.processing.audio.feature_preprocessor import FeaturePreprocessor
        preprocessor = FeaturePreprocessor()
        
        # Create a mock audio features dict with onset times for the preprocessor
        mock_audio_features = {
            'onset_times': [n.time for n in note_events],
            'onset_frames': [int(n.time * 22050 / 512) for n in note_events],  # Approximate frame conversion
            'f0': np.array([440.0] * len(note_events)),  # Default frequency
            'chroma': np.zeros((len(note_events), 12)),  # Default chroma
            'rms_energy': np.array([0.5] * len(note_events)),  # Default energy
            'mfcc': np.zeros((len(note_events), 13)),  # Default MFCC
            'voiced_probs': np.array([0.8] * len(note_events))  # Default voiced probability
        }
        
        # Get onset-based features to determine sequence length
        processed = preprocessor.preprocess_features(mock_audio_features)
        feature_matrix = processed['feature_matrix']
        
        if feature_matrix.shape[0] == 0:
            return None
        
        n_onsets = feature_matrix.shape[0]
        
        # Create targets aligned with onset times
        targets = np.zeros((n_onsets, 8))  # [has_note, fret_0-4, fret_open, duration]
        
        # Group notes by onset time (with small tolerance)
        onset_times = [n.time for n in note_events]
        unique_onsets = np.unique(onset_times)
        
        for i, onset_time in enumerate(unique_onsets):
            if i >= n_onsets:
                break
                
            # Find notes at this onset time
            onset_notes = [n for n in note_events if abs(n.time - onset_time) < 0.1]
            
            if onset_notes:
                # Mark that there's a note
                targets[i, 0] = 1.0
                
                # For multiple notes, take the first one (or could aggregate)
                note = onset_notes[0]
                
                # Set fret (one-hot encoding)
                if 0 <= note.fret <= 4:
                    targets[i, 1 + note.fret] = 1.0
                elif note.fret == 7:  # Open string
                    targets[i, 6] = 1.0
                
                # Set duration (normalized)
                targets[i, 7] = min(note.duration / 2.0, 1.0)  # Cap at 2 seconds
        
        return targets
    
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
                                   batch_size: int = 8,
                                   test_size: float = 0.2) -> Tuple[DataLoader, DataLoader]:
    """
    Create train and validation dataloaders for note sequence training.
    
    Args:
        data_dir: Directory containing training data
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
    train_dataset = NoteSequenceDataset(train_audio, train_notes)
    val_dataset = NoteSequenceDataset(val_audio, val_notes)
    
    print(f"Train dataset size: {len(train_dataset)}")
    print(f"Val dataset size: {len(val_dataset)}")
    
    # Create dataloaders with custom collate function
    train_loader = DataLoader(
        train_dataset, batch_size=min(batch_size, len(train_dataset)), 
        shuffle=True, drop_last=False, collate_fn=variable_length_collate
    )
    val_loader = DataLoader(
        val_dataset, batch_size=min(batch_size, len(val_dataset)), 
        shuffle=False, drop_last=False, collate_fn=variable_length_collate
    )
    
    return train_loader, val_loader


def variable_length_collate(batch: List[Tuple[np.ndarray, np.ndarray]]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Custom collate function for variable-length sequences.
    
    Args:
        batch: List of (audio_features, note_targets) tuples
        
    Returns:
        Tuple of (padded_audio_features, padded_note_targets, padding_mask)
    """
    # Separate audio features and note targets
    audio_features = [item[0] for item in batch]
    note_targets = [item[1] for item in batch]
    
    # Get sequence lengths
    audio_lengths = [seq.shape[0] for seq in audio_features]
    target_lengths = [seq.shape[0] for seq in note_targets]
    
    # Find maximum lengths in this batch
    max_audio_len = max(audio_lengths) if audio_lengths else 0
    max_target_len = max(target_lengths) if target_lengths else 0
    
    # Pad sequences to maximum length
    padded_audio = []
    padded_targets = []
    audio_mask = []
    target_mask = []
    
    for i, (audio_seq, target_seq) in enumerate(zip(audio_features, note_targets)):
        # Pad audio features
        if audio_seq.shape[0] < max_audio_len:
            # Pad with zeros
            padding_len = max_audio_len - audio_seq.shape[0]
            padded_audio_seq = np.pad(audio_seq, ((0, padding_len), (0, 0)), mode='constant')
            audio_mask_seq = np.concatenate([np.ones(audio_seq.shape[0]), np.zeros(padding_len)])
        else:
            padded_audio_seq = audio_seq
            audio_mask_seq = np.ones(audio_seq.shape[0])
        
        # Pad note targets
        if target_seq.shape[0] < max_target_len:
            # Pad with zeros
            padding_len = max_target_len - target_seq.shape[0]
            padded_target_seq = np.pad(target_seq, ((0, padding_len), (0, 0)), mode='constant')
            target_mask_seq = np.concatenate([np.ones(target_seq.shape[0]), np.zeros(padding_len)])
        else:
            padded_target_seq = target_seq
            target_mask_seq = np.ones(target_seq.shape[0])
        
        padded_audio.append(padded_audio_seq)
        padded_targets.append(padded_target_seq)
        audio_mask.append(audio_mask_seq)
        target_mask.append(target_mask_seq)
    
    # Convert to tensors
    audio_tensor = torch.FloatTensor(np.stack(padded_audio))
    target_tensor = torch.FloatTensor(np.stack(padded_targets))
    audio_mask_tensor = torch.BoolTensor(np.stack(audio_mask))
    target_mask_tensor = torch.BoolTensor(np.stack(target_mask))
    
    return audio_tensor, target_tensor, audio_mask_tensor, target_mask_tensor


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
