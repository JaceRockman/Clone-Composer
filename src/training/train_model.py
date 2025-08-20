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
        """Prepare audio features for model input using optimized chart-relevant features."""
        # Use the new chart-relevant features
        chart_features = audio_features.get('chart_features', {})
        
        # Create optimized feature matrix using the new method
        from src.audio_processing.feature_extractor import AudioFeatureExtractor
        extractor = AudioFeatureExtractor()
        
        # Generate the optimized feature matrix
        feature_matrix = extractor.get_feature_matrix_for_model(
            audio_features, sequence_length=self.sequence_length
        )
        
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
    """
    Train the model.
    
    Args:
        model: Model to train
        train_loader: Training data loader
        val_loader: Validation data loader
        num_epochs: Number of training epochs
        learning_rate: Learning rate
        device: Device to train on
        save_dir: Directory to save checkpoints
        
    Returns:
        Training history
    """
    model.to(device)
    
    # Loss function and optimizer
    criterion = nn.BCELoss()  # Use BCELoss since model already applies sigmoid
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, factor=0.5)
    
    # Training history
    history = {
        'train_loss': [],
        'val_loss': [],
        'best_val_loss': float('inf')
    }
    
    save_dir.mkdir(parents=True, exist_ok=True)
    
    for epoch in range(num_epochs):
        # Training phase
        model.train()
        train_loss = 0.0
        
        for batch_idx, (audio_features, note_targets) in enumerate(train_loader):
            audio_features = audio_features.to(device)
            note_targets = note_targets.to(device)
            
            optimizer.zero_grad()
            
            # Forward pass
            predictions = model(audio_features)
            
            # Combine predictions into single tensor for loss calculation
            # Format: [has_note, fret_0, fret_1, fret_2, fret_3, fret_4, fret_open, duration]
            combined_outputs = torch.cat([
                predictions['has_note'],
                predictions['fret_selection'],
                predictions['duration']
            ], dim=-1)
            
            # Debug: Check for NaN values
            if torch.isnan(combined_outputs).any():
                print(f"Warning: NaN in model outputs")
                print(f"has_note range: {predictions['has_note'].min():.4f} - {predictions['has_note'].max():.4f}")
                print(f"fret_selection range: {predictions['fret_selection'].min():.4f} - {predictions['fret_selection'].max():.4f}")
                print(f"duration range: {predictions['duration'].min():.4f} - {predictions['duration'].max():.4f}")
            
            if torch.isnan(note_targets).any():
                print(f"Warning: NaN in targets")
            
            loss = criterion(combined_outputs, note_targets)
            
            # Backward pass
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            
            if batch_idx % 10 == 0:
                print(f"Epoch {epoch+1}/{num_epochs}, Batch {batch_idx}/{len(train_loader)}, "
                      f"Loss: {loss.item():.4f}")
        
        train_loss /= len(train_loader)
        
        # Validation phase
        model.eval()
        val_loss = 0.0
        
        with torch.no_grad():
            for audio_features, note_targets in val_loader:
                audio_features = audio_features.to(device)
                note_targets = note_targets.to(device)
                
                predictions = model(audio_features)
                
                # Combine predictions into single tensor for loss calculation
                combined_outputs = torch.cat([
                    predictions['has_note'],
                    predictions['fret_selection'],
                    predictions['duration']
                ], dim=-1)
                
                loss = criterion(combined_outputs, note_targets)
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
                    'audio_input_dim': 15,  # New optimized feature dimension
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
            torch.save(checkpoint, save_dir / f'checkpoint_epoch_{epoch}.pt')
    
    return history


def main():
    parser = argparse.ArgumentParser(description='Train audio-to-note-sequence model')
    parser.add_argument('--training_dir', type=str, required=True,
                       help='Path to training data directory')
    parser.add_argument('--output_dir', type=str, default='checkpoints',
                       help='Output directory for checkpoints')
    parser.add_argument('--processed_data_dir', type=str, default='processed_data',
                       help='Directory for processed training data')
    parser.add_argument('--batch_size', type=int, default=8,
                       help='Batch size for training')
    parser.add_argument('--num_epochs', type=int, default=100,
                       help='Number of training epochs')
    parser.add_argument('--learning_rate', type=float, default=0.001,
                       help='Learning rate')
    parser.add_argument('--max_songs', type=int, default=None,
                       help='Maximum number of songs to process')
    parser.add_argument('--sequence_length', type=int, default=100,
                       help='Length of sequences for training')
    parser.add_argument('--use_demucs', action='store_true',
                       help='Use Demucs for source separation when guitar tracks not available')
    
    args = parser.parse_args()
    
    # Setup paths
    training_dir = Path(args.training_dir)
    output_dir = Path(args.output_dir)
    processed_data_dir = Path(args.processed_data_dir)
    
    # Process training data if not already done
    if not processed_data_dir.exists() or not list(processed_data_dir.glob("*_processed.pkl")):
        print("Processing training data...")
        process_training_data(training_dir, processed_data_dir, args.max_songs, args.use_demucs)
    
    # Create dataset
    print("Creating dataset...")
    dataset = AudioNoteDataset(processed_data_dir, args.sequence_length)
    
    # Split into train/val
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(dataset, [train_size, val_size])
    
    # Create data loaders
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False)
    
    print(f"Training samples: {len(train_dataset)}")
    print(f"Validation samples: {len(val_dataset)}")
    
    # Create model
    print("Creating model...")
    model = create_note_sequence_model(
        audio_input_dim=15,  # New optimized feature dimension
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
