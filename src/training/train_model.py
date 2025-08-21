#!/usr/bin/env python3
"""
Train the audio-to-note-sequence model.
"""

import argparse
import json
import pickle
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
import numpy as np
import pandas as pd

from src.model.note_sequence_model import create_note_sequence_model
from src.chart_processing.midi_processor import process_training_data


class AudioNoteDataset(Dataset):
    """Dataset for audio features and note sequences."""
    
    def __init__(self, processed_data_dir: Path, sequence_length: int = 100):
        """
        Initialize dataset.
        
        Args:
            processed_data_dir: Directory with processed training data
            sequence_length: Length of sequences for training
        """
        self.processed_data_dir = processed_data_dir
        self.sequence_length = sequence_length
        
        # Load all processed song data
        self.song_data = []
        for pkl_file in processed_data_dir.glob("*_processed.pkl"):
            with open(pkl_file, 'rb') as f:
                song_data = pickle.load(f)
                self.song_data.append(song_data)
        
        print(f"Loaded {len(self.song_data)} songs for training")
    
    def __len__(self) -> int:
        return len(self.song_data)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Get a training sample.
        
        Args:
            idx: Index of the song
            
        Returns:
            Tuple of (audio_features, note_targets)
        """
        song_data = self.song_data[idx]
        
        # Get audio features
        audio_features = song_data['audio_features']
        
        # Get chart notes
        chart_notes = song_data['chart_notes']
        
        # Convert to training format
        audio_input = self._prepare_audio_features(audio_features)
        note_targets = self._prepare_note_targets(chart_notes, audio_features.get('duration', 60.0))
        
        return audio_input, note_targets
    
    def _prepare_audio_features(self, audio_features: Dict) -> torch.Tensor:
        """Prepare audio features for model input using onset-based features."""
        # Use the feature preprocessor to create the feature matrix
        from src.processing.audio.feature_preprocessor import FeaturePreprocessor
        
        preprocessor = FeaturePreprocessor()
        processed = preprocessor.preprocess_features(audio_features)
        
        feature_matrix = processed['feature_matrix']
        
        return torch.FloatTensor(feature_matrix)
    
    def _prepare_note_targets(self, chart_notes: List, duration: float) -> torch.Tensor:
        """Prepare note targets for training using chart notes."""
        # Initialize targets: [has_note, fret_0, fret_1, fret_2, fret_3, fret_4, fret_open, duration]
        targets = np.zeros((self.sequence_length, 8))
        
        if not chart_notes:
            return torch.FloatTensor(targets)
        
        # Convert chart notes to time-based format
        # Sort notes by tick first to ensure proper ordering
        sorted_notes = sorted(chart_notes, key=lambda n: n.tick)
        
        for i, note in enumerate(sorted_notes):
            # Distribute notes evenly across the sequence length
            time_idx = int((i / len(sorted_notes)) * self.sequence_length)
            
            if 0 <= time_idx < self.sequence_length:
                # Mark that there's a note
                targets[time_idx, 0] = 1.0
                
                # Set fret (one-hot encoding)
                if 0 <= note.fret <= 4:
                    targets[time_idx, 1 + note.fret] = 1.0
                elif note.fret == 7:  # Open string
                    targets[time_idx, 6] = 1.0
                
                # Set duration (normalized - use a fixed small value for now)
                targets[time_idx, 7] = 0.1
        
        return torch.FloatTensor(targets)


def train_model(model: nn.Module,
                train_loader: DataLoader,
                val_loader: DataLoader,
                num_epochs: int,
                learning_rate: float,
                device: torch.device,
                save_dir: Path) -> Dict:
    """Train the model with variable-length sequences."""
    
    # Loss function and optimizer
    criterion = nn.BCELoss()  # Binary cross-entropy for note prediction
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', patience=5)
    
    # Training history
    history = {
        'train_loss': [],
        'val_loss': [],
        'best_val_loss': float('inf')
    }
    
    for epoch in range(num_epochs):
        # Training phase
        model.train()
        train_loss = 0.0
        
        for audio_features, note_targets, audio_mask, target_mask in train_loader:
            audio_features = audio_features.to(device)
            note_targets = note_targets.to(device)
            audio_mask = audio_mask.to(device)
            target_mask = target_mask.to(device)
            
            optimizer.zero_grad()
            
            predictions = model(audio_features, audio_mask)
            
            # Combine predictions into single tensor for loss calculation
            combined_outputs = torch.cat([
                predictions['has_note'],
                predictions['fret_selection'],
                predictions['duration']
            ], dim=-1)
            
            # Apply mask to ignore padded positions
            mask = target_mask.unsqueeze(-1).expand_as(combined_outputs)
            masked_outputs = combined_outputs * mask.float()
            masked_targets = note_targets * mask.float()
            
            loss = criterion(masked_outputs, masked_targets)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
        
        train_loss /= len(train_loader)
        
        # Validation phase
        model.eval()
        val_loss = 0.0
        
        with torch.no_grad():
            for audio_features, note_targets, audio_mask, target_mask in val_loader:
                audio_features = audio_features.to(device)
                note_targets = note_targets.to(device)
                audio_mask = audio_mask.to(device)
                target_mask = target_mask.to(device)
                
                predictions = model(audio_features, audio_mask)
                
                # Combine predictions into single tensor for loss calculation
                combined_outputs = torch.cat([
                    predictions['has_note'],
                    predictions['fret_selection'],
                    predictions['duration']
                ], dim=-1)
                
                # Apply mask to ignore padded positions
                mask = target_mask.unsqueeze(-1).expand_as(combined_outputs)
                masked_outputs = combined_outputs * mask.float()
                masked_targets = note_targets * mask.float()
                
                loss = criterion(masked_outputs, masked_targets)
                val_loss += loss.item()
        
        val_loss /= len(val_loader)
        
        # Update learning rate
        scheduler.step(val_loss)
        
        # Save history
        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        
        print(f"Epoch {epoch+1}/{num_epochs}: "
              f"Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}")
        
        # Save best model
        if val_loss < history['best_val_loss']:
            history['best_val_loss'] = val_loss
            
            # Save checkpoint
            checkpoint = {
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'train_loss': train_loss,
                'val_loss': val_loss,
                'model_config': {
                    'audio_input_dim': 28,  # Updated to match onset-based features
                    'hidden_dim': 256,
                    'num_layers': 6,
                    'num_heads': 8,
                    'dropout': 0.1
                }
            }
            
            torch.save(checkpoint, save_dir / 'best_model.pt')
            print(f"Saved best model (val_loss: {val_loss:.4f})")
        
        # Save regular checkpoint
        if (epoch + 1) % 10 == 0:
            torch.save(checkpoint, save_dir / f'checkpoint_epoch_{epoch+1}.pt')
    
    return history


def main():
    parser = argparse.ArgumentParser(description="Train audio-to-note-sequence model")
    parser.add_argument("--data_dir", type=str, default="data/quick_training_data",
                       help="Directory containing training data")
    parser.add_argument("--output_dir", type=str, default="models/trained",
                       help="Directory to save trained model")
    parser.add_argument("--num_epochs", type=int, default=50,
                       help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=8,
                       help="Batch size for training")
    parser.add_argument("--learning_rate", type=float, default=1e-4,
                       help="Learning rate")
    
    args = parser.parse_args()
    
    # Setup directories
    data_dir = Path(args.data_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"Loading data from {data_dir}")
    print(f"Saving model to {output_dir}")
    
    # Load training data
    from src.models.architectures.note_sequence_data_processor import create_note_sequence_dataloaders
    
    try:
        train_loader, val_loader = create_note_sequence_dataloaders(
            data_dir, batch_size=args.batch_size
        )
    except Exception as e:
        print(f"Error loading data: {e}")
        return
    
    print(f"Training samples: {len(train_loader.dataset)}")
    print(f"Validation samples: {len(val_loader.dataset)}")
    
    # Create model
    print("Creating model...")
    model = create_note_sequence_model(
        audio_input_dim=28,  # Updated to match onset-based features
        hidden_dim=256,
        num_layers=6,
        num_heads=8,
        dropout=0.1
    )
    
    # Train model
    print("Starting training...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    history = train_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        num_epochs=args.num_epochs,
        learning_rate=args.learning_rate,
        device=device,
        save_dir=output_dir
    )
    
    # Save training history
    with open(output_dir / 'training_history.json', 'w') as f:
        json.dump(history, f, indent=2)
    
    print("Training completed!")


if __name__ == "__main__":
    main()
