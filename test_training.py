#!/usr/bin/env python3
"""
Temporary training script to test timing without file saving issues
"""

import torch
import torch.nn as nn
import torch.optim as optim
from pathlib import Path
import time
import sys

# Add project root to path
sys.path.append('.')

from src.model.note_sequence_model import AudioToNoteSequenceModel, NoteSequenceLoss
from src.model.note_sequence_data_processor import create_note_sequence_dataloaders

def test_training():
    print("🔧 Testing training speed without file saving...")
    
    # Set up device
    device = torch.device('cpu')
    print(f"Using device: {device}")
    
    # Load data
    data_dir = Path('data/quick_training_data')
    train_loader, val_loader = create_note_sequence_dataloaders(
        data_dir=data_dir,
        batch_size=2,
        sequence_length=100,
        test_size=0.2
    )
    
    print(f"\nDataset Info:")
    print(f"  Training batches: {len(train_loader)}")
    print(f"  Validation batches: {len(val_loader)}")
    print(f"  Total training samples: {len(train_loader.dataset)}")
    
    # Create model
    model_config = {
        'audio_input_dim': 512,  # This should match the actual audio feature size
        'hidden_dim': 256,
        'num_layers': 6,
        'num_heads': 8,
        'dropout': 0.1,
        'note_output_dim': 8
    }
    
    model = AudioToNoteSequenceModel(**model_config).to(device)
    criterion = NoteSequenceLoss()
    optimizer = optim.AdamW(model.parameters(), lr=1e-4)
    
    print(f"\nModel parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Test training for 3 epochs to see actual timing
    print(f"\n🚀 Starting test training...")
    start_time = time.time()
    
    for epoch in range(3):
        model.train()
        epoch_start = time.time()
        train_loss = 0.0
        
        for batch_idx, (audio_features, note_sequences) in enumerate(train_loader):
            batch_start = time.time()
            
            audio_features = audio_features.to(device)
            note_sequences = note_sequences.to(device)
            
            optimizer.zero_grad()
            outputs = model(audio_features)
            loss = criterion(outputs, note_sequences)
            loss.backward()
            optimizer.step()
            
            batch_time = time.time() - batch_start
            train_loss += loss.item()
            
            print(f"  Epoch {epoch}, Batch {batch_idx+1}/{len(train_loader)}, "
                  f"Loss: {loss.item():.4f}, Time: {batch_time:.2f}s")
        
        epoch_time = time.time() - epoch_start
        avg_loss = train_loss / len(train_loader)
        print(f"Epoch {epoch} completed in {epoch_time:.2f}s, Avg Loss: {avg_loss:.4f}")
    
    total_time = time.time() - start_time
    print(f"\n⏱️  Total training time for 3 epochs: {total_time:.2f}s")
    print(f"   Average time per epoch: {total_time/3:.2f}s")
    
    if total_time < 30:
        print("⚠️  Training is suspiciously fast!")
        print("   This suggests either:")
        print("   1. Very small dataset (we have 12 samples)")
        print("   2. Model is not actually learning complex patterns")
        print("   3. CPU training with small batch sizes")
    else:
        print("✅ Training time looks reasonable")

if __name__ == "__main__":
    test_training()
