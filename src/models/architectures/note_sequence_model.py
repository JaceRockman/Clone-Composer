#!/usr/bin/env python3
"""
Note sequence model for direct note event generation.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, List, Tuple, Optional


class AudioToNoteSequenceModel(nn.Module):
    """Model that directly generates note sequences from audio features."""
    
    def __init__(self,
                 audio_input_dim: int = 512,
                 hidden_dim: int = 256,
                 num_layers: int = 6,
                 num_heads: int = 8,
                 dropout: float = 0.1,
                 note_output_dim: int = 8):  # [has_note, fret_0-4, fret_open, duration]
        super().__init__()
        
        self.audio_input_dim = audio_input_dim
        self.hidden_dim = hidden_dim
        self.note_output_dim = note_output_dim
        
        # Audio feature projection
        self.audio_projection = nn.Linear(audio_input_dim, hidden_dim)
        
        # Positional encoding
        self.pos_encoding = PositionalEncoding(hidden_dim, max_len=1000)
        
        # Transformer encoder for processing audio features
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=dropout,
            batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        # Note prediction heads
        self.note_heads = nn.ModuleDict({
            'has_note': nn.Linear(hidden_dim, 1),      # Binary: note present or not
            'fret_selection': nn.Linear(hidden_dim, 6), # 6 frets: 0-4 + open(7)
            'duration': nn.Linear(hidden_dim, 1)       # Continuous: note duration
        })
        
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, audio_features: torch.Tensor, 
                audio_mask: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        """
        Forward pass.
        
        Args:
            audio_features: Input audio features (batch_size, seq_len, audio_input_dim)
            audio_mask: Mask for audio features
            
        Returns:
            Dictionary with note predictions
        """
        batch_size, seq_len = audio_features.shape[:2]
        
        # Project audio features to hidden dimension
        x = self.audio_projection(audio_features)
        
        # Add positional encoding
        x = self.pos_encoding(x)
        x = self.dropout(x)
        
        # Process with transformer encoder
        encoded = self.transformer_encoder(x, src_key_padding_mask=audio_mask)
        
        # Generate note predictions
        predictions = {}
        
        # Has note prediction (sigmoid for binary classification)
        predictions['has_note'] = torch.sigmoid(self.note_heads['has_note'](encoded))
        
        # Fret selection (sigmoid for multi-label - can have multiple frets)
        predictions['fret_selection'] = torch.sigmoid(self.note_heads['fret_selection'](encoded))
        
        # Duration prediction (sigmoid for 0-1 range, then scale)
        predictions['duration'] = torch.sigmoid(self.note_heads['duration'](encoded))
        
        return predictions
    
    def generate_notes(self, audio_features: torch.Tensor,
                      time_steps: np.ndarray,
                      bpm: float = 120.0,
                      note_threshold: float = 0.5,  # Higher threshold for more selective generation
                      fret_threshold: float = 0.3) -> List[Tuple[int, int, int]]:
        """
        Generate note events from audio features using model predictions.
        
        Args:
            audio_features: Input audio features
            time_steps: Time steps in seconds
            bpm: Beats per minute
            note_threshold: Threshold for note presence
            fret_threshold: Threshold for fret selection
            
        Returns:
            List of (tick, fret, duration_ticks) tuples
        """
        self.eval()
        
        with torch.no_grad():
            predictions = self(audio_features)
        
        # Convert to numpy
        has_note = predictions['has_note'].cpu().numpy().squeeze()
        fret_selection = predictions['fret_selection'].cpu().numpy().squeeze()
        duration = predictions['duration'].cpu().numpy().squeeze()
        
        # Find time steps where notes should occur (above threshold)
        note_indices = np.where(has_note > note_threshold)[0]
        
        # Generate notes at realistic intervals - be more selective
        notes = []
        resolution = 192  # Standard Clone Hero resolution
        
        # Limit the number of notes to generate (more realistic)
        max_notes = min(50, len(note_indices))  # Generate at most 50 notes
        
        # Select the most confident note predictions
        if len(note_indices) > max_notes:
            note_confidences = has_note[note_indices]
            top_indices = np.argsort(note_confidences)[-max_notes:]
            candidate_times = note_indices[top_indices]
        else:
            candidate_times = note_indices
        
        # Add minimum spacing between notes to avoid clustering
        if len(candidate_times) > 1:
            spaced_times = [candidate_times[0]]
            min_spacing = 3  # Minimum 3 time steps between notes
            
            for time_idx in candidate_times[1:]:
                if time_idx - spaced_times[-1] >= min_spacing:
                    spaced_times.append(time_idx)
            
            candidate_times = spaced_times
        
        # Generate notes at candidate times
        for i in candidate_times:
            if i >= len(time_steps):
                break
                
            time_sec = time_steps[i]
            
            # Get fret probabilities
            fret_probs = fret_selection[i] if fret_selection.ndim > 1 else fret_selection
            
            # Find active frets
            active_frets = []
            for fret_idx in range(6):
                if fret_probs[fret_idx] > fret_threshold:
                    if fret_idx <= 4:
                        active_frets.append(fret_idx)
                    else:  # fret_idx == 5 (open string)
                        active_frets.append(7)
            
            # If no frets above threshold, take the highest probability
            if not active_frets:
                best_fret_idx = np.argmax(fret_probs)
                if best_fret_idx <= 4:
                    active_frets = [best_fret_idx]
                else:
                    active_frets = [7]
            
            # Convert time to tick
            tick = int((time_sec * bpm * resolution) / 60)
            
            # Convert duration
            duration_val = duration[i] if duration.ndim > 0 else duration
            duration_sec = float(duration_val) * 2.0  # Scale to max 2 seconds
            duration_ticks = int((duration_sec * bpm * resolution) / 60) if duration_sec > 0.1 else 0
            
            # Add notes
            for fret in active_frets:
                notes.append((tick, fret, duration_ticks))
        
        return notes


class PositionalEncoding(nn.Module):
    """Positional encoding for transformer."""
    
    def __init__(self, d_model: int, max_len: int = 1000):
        super().__init__()
        
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-np.log(10000.0) / d_model))
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        
        self.register_buffer('pe', pe)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        seq_len = x.size(1)
        return x + self.pe[:, :seq_len]


class NoteSequenceLoss(nn.Module):
    """Custom loss function for note sequence generation."""
    
    def __init__(self, 
                 note_weight: float = 2.0,
                 fret_weight: float = 1.0,
                 duration_weight: float = 0.5):
        super().__init__()
        self.note_weight = note_weight
        self.fret_weight = fret_weight
        self.duration_weight = duration_weight
        
        self.bce_loss = nn.BCELoss()
        self.mse_loss = nn.MSELoss()
    
    def forward(self, predictions: Dict[str, torch.Tensor], 
                targets: torch.Tensor) -> torch.Tensor:
        """
        Calculate loss.
        
        Args:
            predictions: Model predictions dict
            targets: Target tensor (batch, seq, 8) - [has_note, fret_0-4, fret_open, duration]
            
        Returns:
            Total loss
        """
        # Extract target components
        target_has_note = targets[:, :, 0:1]          # Note presence
        target_frets = targets[:, :, 1:7]             # Fret selection (6 frets)
        target_duration = targets[:, :, 7:8]          # Duration
        
        # Note presence loss (binary)
        note_loss = self.bce_loss(predictions['has_note'], target_has_note)
        
        # Fret selection loss (multi-label binary)
        fret_loss = self.bce_loss(predictions['fret_selection'], target_frets)
        
        # Duration loss (regression)
        duration_loss = self.mse_loss(predictions['duration'], target_duration)
        
        # Combine losses
        total_loss = (self.note_weight * note_loss + 
                     self.fret_weight * fret_loss + 
                     self.duration_weight * duration_loss)
        
        return total_loss


def create_note_sequence_model(audio_input_dim: int = 512,
                             hidden_dim: int = 256,
                             num_layers: int = 6,
                             num_heads: int = 8,
                             dropout: float = 0.1) -> AudioToNoteSequenceModel:
    """Create a note sequence model with specified parameters."""
    model = AudioToNoteSequenceModel(
        audio_input_dim=audio_input_dim,
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        num_heads=num_heads,
        dropout=dropout
    )
    
    # Initialize weights
    for p in model.parameters():
        if p.dim() > 1:
            nn.init.xavier_uniform_(p)
    
    return model


if __name__ == "__main__":
    # Test model creation and forward pass
    model = create_note_sequence_model()
    
    # Test input
    batch_size, seq_len, audio_dim = 2, 100, 512
    audio_features = torch.randn(batch_size, seq_len, audio_dim)
    
    # Forward pass
    predictions = model(audio_features)
    
    print("Model created successfully!")
    print(f"Has note shape: {predictions['has_note'].shape}")
    print(f"Fret selection shape: {predictions['fret_selection'].shape}")
    print(f"Duration shape: {predictions['duration'].shape}")
    
    # Test note generation
    time_steps = np.linspace(0, 60, seq_len)  # 60 second song
    notes = model.generate_notes(audio_features[:1], time_steps)
    print(f"Generated {len(notes)} notes")
