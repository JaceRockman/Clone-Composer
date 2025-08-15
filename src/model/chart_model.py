"""
Neural network model for audio-to-chart generation.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional
import math


class PositionalEncoding(nn.Module):
    """Positional encoding for transformer model."""
    
    def __init__(self, d_model: int, max_len: int = 5000):
        super().__init__()
        
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * 
                           (-math.log(10000.0) / d_model))
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0).transpose(0, 1)
        
        self.register_buffer('pe', pe)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:x.size(0), :]


class AudioEncoder(nn.Module):
    """Encoder for audio features."""
    
    def __init__(self, 
                 input_dim: int = 512,
                 hidden_dim: int = 256,
                 num_layers: int = 4,
                 num_heads: int = 8,
                 dropout: float = 0.1):
        super().__init__()
        
        self.input_projection = nn.Linear(input_dim, hidden_dim)
        self.pos_encoding = PositionalEncoding(hidden_dim)
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=dropout,
            batch_first=True
        )
        
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer, num_layers=num_layers
        )
        
        self.layer_norm = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            x: Input tensor of shape (batch_size, seq_len, input_dim)
            mask: Optional attention mask
            
        Returns:
            Encoded features of shape (batch_size, seq_len, hidden_dim)
        """
        # Project input to hidden dimension
        x = self.input_projection(x)
        
        # Add positional encoding
        x = x.transpose(0, 1)  # (seq_len, batch_size, hidden_dim)
        x = self.pos_encoding(x)
        x = x.transpose(0, 1)  # (batch_size, seq_len, hidden_dim)
        
        # Apply transformer encoder
        x = self.transformer_encoder(x, src_key_padding_mask=mask)
        
        # Layer norm and dropout
        x = self.layer_norm(x)
        x = self.dropout(x)
        
        return x


class ChartDecoder(nn.Module):
    """Decoder for chart generation."""
    
    def __init__(self,
                 hidden_dim: int = 256,
                 output_dim: int = 12,  # 6 frets + 6 other features
                 num_layers: int = 4,
                 num_heads: int = 8,
                 dropout: float = 0.1):
        super().__init__()
        
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        
        # Learnable start token
        self.start_token = nn.Parameter(torch.randn(1, 1, hidden_dim))
        
        self.pos_encoding = PositionalEncoding(hidden_dim)
        
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=dropout,
            batch_first=True
        )
        
        self.transformer_decoder = nn.TransformerDecoder(
            decoder_layer, num_layers=num_layers
        )
        
        # Input projection for target features (12 -> hidden_dim)
        self.input_projection = nn.Linear(output_dim, hidden_dim)
        
        # Output projection layers (hidden_dim -> output_dim)
        self.output_projection = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, output_dim)
        )
        
        # Separate heads for different chart features
        self.fret_head = nn.Linear(output_dim, 6)  # 6 frets (5 colored + 1 open, probability distribution)
        self.density_head = nn.Linear(output_dim, 1)  # Note density
        self.velocity_head = nn.Linear(output_dim, 1)  # Note velocity
        self.complexity_head = nn.Linear(output_dim, 1)  # Chord complexity
        self.sustained_head = nn.Linear(output_dim, 1)  # Sustained notes
        self.transitions_head = nn.Linear(output_dim, 1)  # Fret transitions
        
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, 
                memory: torch.Tensor,
                target: Optional[torch.Tensor] = None,
                memory_mask: Optional[torch.Tensor] = None,
                target_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            memory: Encoded audio features (batch_size, seq_len, hidden_dim)
            target: Target chart features for training (batch_size, seq_len, output_dim)
            memory_mask: Mask for memory
            target_mask: Mask for target
            
        Returns:
            Decoded chart features
        """
        batch_size, seq_len = memory.shape[0], memory.shape[1]
        
        if target is not None:
            # Training mode: use teacher forcing
            # Shift target right and prepend start token
            start_tokens = self.start_token.expand(batch_size, 1, -1)
            
            # Project target to hidden dimension for decoder input
            target_projected = self.input_projection(target)
            decoder_input = torch.cat([start_tokens, target_projected[:, :-1]], dim=1)
        else:
            # Inference mode: generate autoregressively
            decoder_input = self.start_token.expand(batch_size, seq_len, -1)
        
        # Add positional encoding
        decoder_input = decoder_input.transpose(0, 1)
        decoder_input = self.pos_encoding(decoder_input)
        decoder_input = decoder_input.transpose(0, 1)
        
        # Apply transformer decoder
        decoded = self.transformer_decoder(
            decoder_input, memory,
            tgt_mask=target_mask,
            memory_key_padding_mask=memory_mask
        )
        
        # Project to output dimension
        output = self.output_projection(decoded)
        
        return output
    
    def generate_chart_features(self, output: torch.Tensor) -> dict:
        """
        Generate specific chart features from decoder output.
        
        Args:
            output: Decoder output (batch_size, seq_len, output_dim)
            
        Returns:
            Dictionary of chart features
        """
        # Fret distribution (softmax over 6 frets: 5 colored + 1 open)
        fret_logits = self.fret_head(output)
        fret_probs = F.softmax(fret_logits, dim=-1)
        
        # Other features (sigmoid/relu activation)
        note_density = torch.relu(self.density_head(output))
        note_velocity = torch.relu(self.velocity_head(output))
        chord_complexity = torch.relu(self.complexity_head(output))
        sustained_notes = torch.sigmoid(self.sustained_head(output))
        fret_transitions = torch.relu(self.transitions_head(output))
        
        return {
            'fret_distribution': fret_probs,
            'note_density': note_density,
            'note_velocity': note_velocity,
            'chord_complexity': chord_complexity,
            'sustained_notes': sustained_notes,
            'fret_transitions': fret_transitions
        }


class AudioToChartModel(nn.Module):
    """Complete model for audio-to-chart generation."""
    
    def __init__(self,
                 audio_input_dim: int = 512,
                 chart_output_dim: int = 12,
                 hidden_dim: int = 256,
                 num_encoder_layers: int = 4,
                 num_decoder_layers: int = 4,
                 num_heads: int = 8,
                 dropout: float = 0.1):
        super().__init__()
        
        self.audio_encoder = AudioEncoder(
            input_dim=audio_input_dim,
            hidden_dim=hidden_dim,
            num_layers=num_encoder_layers,
            num_heads=num_heads,
            dropout=dropout
        )
        
        self.chart_decoder = ChartDecoder(
            hidden_dim=hidden_dim,
            output_dim=chart_output_dim,
            num_layers=num_decoder_layers,
            num_heads=num_heads,
            dropout=dropout
        )
    
    def forward(self, 
                audio_features: torch.Tensor,
                chart_features: Optional[torch.Tensor] = None,
                audio_mask: Optional[torch.Tensor] = None,
                chart_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            audio_features: Input audio features (batch_size, seq_len, audio_input_dim)
            chart_features: Target chart features for training (batch_size, seq_len, chart_output_dim)
            audio_mask: Mask for audio features
            chart_mask: Mask for chart features
            
        Returns:
            Predicted chart features
        """
        # Encode audio features
        encoded_audio = self.audio_encoder(audio_features, mask=audio_mask)
        
        # Decode to chart features
        decoded_chart = self.chart_decoder(
            memory=encoded_audio,
            target=chart_features,
            memory_mask=audio_mask,
            target_mask=chart_mask
        )
        
        return decoded_chart
    
    def generate(self, 
                 audio_features: torch.Tensor,
                 audio_mask: Optional[torch.Tensor] = None,
                 max_length: Optional[int] = None) -> dict:
        """
        Generate chart features from audio features.
        
        Args:
            audio_features: Input audio features
            audio_mask: Mask for audio features
            max_length: Maximum generation length
            
        Returns:
            Dictionary of generated chart features
        """
        self.eval()
        
        with torch.no_grad():
            # Encode audio
            encoded_audio = self.audio_encoder(audio_features, mask=audio_mask)
            
            # Generate chart features
            if max_length is None:
                max_length = audio_features.shape[1]
            
            # For now, use the decoder in non-autoregressive mode
            decoded_chart = self.chart_decoder(
                memory=encoded_audio,
                target=None,
                memory_mask=audio_mask
            )
            
            # Generate specific chart features
            chart_features = self.chart_decoder.generate_chart_features(decoded_chart)
            
            return chart_features


class ChartLoss(nn.Module):
    """Custom loss function for chart generation."""
    
    def __init__(self, 
                 fret_weight: float = 2.0,
                 density_weight: float = 1.0,
                 velocity_weight: float = 1.0,
                 complexity_weight: float = 1.0,
                 sustained_weight: float = 1.0,
                 transitions_weight: float = 1.0):
        super().__init__()
        
        self.fret_weight = fret_weight
        self.density_weight = density_weight
        self.velocity_weight = velocity_weight
        self.complexity_weight = complexity_weight
        self.sustained_weight = sustained_weight
        self.transitions_weight = transitions_weight
        
        self.mse_loss = nn.MSELoss()
        self.cross_entropy_loss = nn.CrossEntropyLoss()
        self.bce_loss = nn.BCELoss()
    
    def forward(self, predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Compute loss between predictions and targets.
        
        Args:
            predictions: Model predictions (batch_size, seq_len, output_dim)
            targets: Target chart features (batch_size, seq_len, output_dim)
            
        Returns:
            Combined loss
        """
        batch_size, seq_len, _ = predictions.shape
        
        # Split targets into components
        # Assuming target format: [note_density, fret_dist(6), velocity, complexity, sustained, transitions]
        target_density = targets[:, :, 0:1]
        target_fret_dist = targets[:, :, 1:7]
        target_velocity = targets[:, :, 7:8]
        target_complexity = targets[:, :, 8:9]
        target_sustained = targets[:, :, 9:10]
        target_transitions = targets[:, :, 10:11]
        
        # Split predictions similarly
        pred_density = predictions[:, :, 0:1]
        pred_fret_dist = predictions[:, :, 1:7]
        pred_velocity = predictions[:, :, 7:8]
        pred_complexity = predictions[:, :, 8:9]
        pred_sustained = predictions[:, :, 9:10]
        pred_transitions = predictions[:, :, 10:11]
        
        # Compute individual losses
        density_loss = self.mse_loss(pred_density, target_density)
        velocity_loss = self.mse_loss(pred_velocity, target_velocity)
        complexity_loss = self.mse_loss(pred_complexity, target_complexity)
        sustained_loss = self.bce_loss(torch.sigmoid(pred_sustained), target_sustained)
        transitions_loss = self.mse_loss(pred_transitions, target_transitions)
        
        # Fret distribution loss (treat as classification)
        # Convert target distribution to class indices for cross-entropy
        target_fret_classes = torch.argmax(target_fret_dist, dim=-1)
        fret_loss = self.cross_entropy_loss(
            pred_fret_dist.reshape(-1, 6),
            target_fret_classes.reshape(-1)
        )
        
        # Combine losses with weights
        total_loss = (
            self.density_weight * density_loss +
            self.fret_weight * fret_loss +
            self.velocity_weight * velocity_loss +
            self.complexity_weight * complexity_loss +
            self.sustained_weight * sustained_loss +
            self.transitions_weight * transitions_loss
        )
        
        return total_loss


def create_model(audio_input_dim: int = 512,
                chart_output_dim: int = 12,
                hidden_dim: int = 256,
                num_encoder_layers: int = 4,
                num_decoder_layers: int = 4,
                num_heads: int = 8,
                dropout: float = 0.1) -> AudioToChartModel:
    """
    Create an AudioToChartModel with specified parameters.
    
    Args:
        audio_input_dim: Dimension of audio features
        chart_output_dim: Dimension of chart features
        hidden_dim: Hidden dimension of the model
        num_encoder_layers: Number of encoder layers
        num_decoder_layers: Number of decoder layers
        num_heads: Number of attention heads
        dropout: Dropout rate
        
    Returns:
        Initialized model
    """
    model = AudioToChartModel(
        audio_input_dim=audio_input_dim,
        chart_output_dim=chart_output_dim,
        hidden_dim=hidden_dim,
        num_encoder_layers=num_encoder_layers,
        num_decoder_layers=num_decoder_layers,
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
    model = create_model()
    
    # Create dummy data
    batch_size, seq_len = 4, 100
    audio_features = torch.randn(batch_size, seq_len, 512)
    chart_features = torch.randn(batch_size, seq_len, 12)
    
    # Forward pass
    output = model(audio_features, chart_features)
    print(f"Model output shape: {output.shape}")
    
    # Test generation
    generated = model.generate(audio_features)
    print("Generated chart features:")
    for key, value in generated.items():
        print(f"  {key}: {value.shape}")
    
    # Test loss
    loss_fn = ChartLoss()
    loss = loss_fn(output, chart_features)
    print(f"Loss: {loss.item()}")
    
    print("Model test completed successfully!")
