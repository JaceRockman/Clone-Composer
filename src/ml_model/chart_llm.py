"""
Clone Hero Chart Generation LLM

This module implements a transformer-based model for generating Clone Hero charts
from audio features and musical analysis.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from transformers import GPT2LMHeadModel, GPT2Config, GPT2Tokenizer
from transformers import Trainer, TrainingArguments
import numpy as np
from typing import Dict, List, Tuple, Optional, Any
from dataclasses import dataclass
import json
import pickle
from pathlib import Path
from tqdm import tqdm
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


@dataclass
class ChartGenerationInput:
    """Input for chart generation."""
    audio_features: Dict[str, float]
    metadata: Dict[str, str]
    difficulty: str
    max_length: int = 1024


@dataclass
class ChartGenerationOutput:
    """Output from chart generation."""
    note_sequence: List[Tuple[int, int, int]]  # (tick, fret, sustain)
    confidence: float
    metadata: Dict[str, Any]


class ChartDataset(Dataset):
    """Dataset for training the chart generation model."""
    
    def __init__(self, data: List[Dict], tokenizer, max_length: int = 1024):
        self.data = data
        self.tokenizer = tokenizer
        self.max_length = max_length
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        item = self.data[idx]
        
        # Create input text from features
        input_text = self._create_input_text(item)
        
        # Create target text from note sequence
        target_text = self._create_target_text(item['note_sequence'])
        
        # Tokenize
        inputs = self.tokenizer(
            input_text,
            max_length=self.max_length,
            truncation=True,
            padding='max_length',
            return_tensors='pt'
        )
        
        targets = self.tokenizer(
            target_text,
            max_length=self.max_length,
            truncation=True,
            padding='max_length',
            return_tensors='pt'
        )
        
        return {
            'input_ids': inputs['input_ids'].squeeze(),
            'attention_mask': inputs['attention_mask'].squeeze(),
            'labels': targets['input_ids'].squeeze()
        }
    
    def _create_input_text(self, item: Dict) -> str:
        """Create input text from features."""
        features = item['features']
        metadata = item['metadata']
        
        # Format features as text
        feature_text = f"Tempo: {features.get('tempo', 120):.1f} BPM\n"
        feature_text += f"Duration: {features.get('duration', 180):.1f} seconds\n"
        feature_text += f"Genre: {metadata.get('genre', 'rock')}\n"
        feature_text += f"Difficulty: {item['difficulty']}\n"
        feature_text += f"Total notes: {features.get('total_notes', 0)}\n"
        feature_text += f"Average sustain: {features.get('avg_sustain', 0):.1f}\n"
        feature_text += f"Open notes ratio: {features.get('open_notes_ratio', 0):.2f}\n"
        
        # Add audio features if available
        if 'chroma_mean' in features:
            feature_text += f"Chroma mean: {features['chroma_mean']:.3f}\n"
            feature_text += f"MFCC mean: {features['mfcc_mean']:.3f}\n"
        
        return feature_text
    
    def _create_target_text(self, note_sequence: List[Tuple[int, int, int]]) -> str:
        """Create target text from note sequence."""
        # Convert note sequence to text format
        note_texts = []
        for tick, fret, sustain in note_sequence:
            note_texts.append(f"{tick}:{fret}:{sustain}")
        
        return " ".join(note_texts)


class ChartLLM(nn.Module):
    """Main LLM model for chart generation."""
    
    def __init__(self, model_name: str = "gpt2", max_length: int = 1024):
        super().__init__()
        
        # Load pre-trained GPT-2 model
        self.config = GPT2Config.from_pretrained(model_name)
        self.config.max_length = max_length
        self.config.pad_token_id = 50256  # GPT-2 pad token
        
        self.model = GPT2LMHeadModel.from_pretrained(model_name, config=self.config)
        self.tokenizer = GPT2Tokenizer.from_pretrained(model_name)
        self.tokenizer.pad_token = self.tokenizer.eos_token
        
        # Feature embedding layer
        self.feature_embedding = nn.Linear(50, self.config.n_embd)  # Adjust size as needed
        
        # Fusion layer to combine features with text
        self.fusion_layer = nn.Linear(self.config.n_embd * 2, self.config.n_embd)
        
    def forward(self, input_ids, attention_mask=None, labels=None, features=None):
        """Forward pass with optional feature fusion."""
        
        # Get text embeddings
        text_embeddings = self.model.transformer.wte(input_ids)
        
        if features is not None:
            # Get feature embeddings
            feature_embeddings = self.feature_embedding(features)
            
            # Expand feature embeddings to match sequence length
            batch_size, seq_len, _ = text_embeddings.shape
            feature_embeddings = feature_embeddings.unsqueeze(1).expand(-1, seq_len, -1)
            
            # Fuse text and feature embeddings
            combined_embeddings = torch.cat([text_embeddings, feature_embeddings], dim=-1)
            fused_embeddings = self.fusion_layer(combined_embeddings)
            
            # Replace text embeddings with fused embeddings
            text_embeddings = fused_embeddings
        
        # Get position embeddings
        position_embeddings = self.model.transformer.wpe(
            torch.arange(input_ids.size(1), device=input_ids.device).unsqueeze(0)
        )
        
        # Combine embeddings
        hidden_states = text_embeddings + position_embeddings
        
        # Pass through transformer layers
        for block in self.model.transformer.h:
            hidden_states = block(hidden_states, attention_mask=attention_mask)[0]
        
        # Get logits
        logits = self.model.lm_head(hidden_states)
        
        loss = None
        if labels is not None:
            # Calculate loss
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            loss_fct = nn.CrossEntropyLoss()
            loss = loss_fct(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1))
        
        return {
            'loss': loss,
            'logits': logits,
            'hidden_states': hidden_states
        }
    
    def generate_chart(self, input_features: ChartGenerationInput, 
                      max_new_tokens: int = 512) -> ChartGenerationOutput:
        """Generate a chart from input features."""
        self.eval()
        
        # Create input text
        input_text = self._create_input_text(input_features)
        
        # Tokenize input
        inputs = self.tokenizer(
            input_text,
            return_tensors='pt',
            max_length=input_features.max_length,
            truncation=True,
            padding=True
        )
        
        # Move to device
        device = next(self.parameters()).device
        input_ids = inputs['input_ids'].to(device)
        attention_mask = inputs['attention_mask'].to(device)
        
        # Prepare features tensor
        features_tensor = self._prepare_features_tensor(input_features.audio_features)
        if features_tensor is not None:
            features_tensor = features_tensor.to(device)
        
        # Generate
        with torch.no_grad():
            outputs = self.model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=0.8,
                top_p=0.9,
                pad_token_id=self.tokenizer.eos_token_id,
                eos_token_id=self.tokenizer.eos_token_id
            )
        
        # Decode output
        generated_text = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        # Parse generated text into note sequence
        note_sequence = self._parse_generated_text(generated_text)
        
        # Calculate confidence (simplified)
        confidence = self._calculate_confidence(outputs[0])
        
        return ChartGenerationOutput(
            note_sequence=note_sequence,
            confidence=confidence,
            metadata=input_features.metadata
        )
    
    def _create_input_text(self, input_features: ChartGenerationInput) -> str:
        """Create input text from features."""
        features = input_features.audio_features
        metadata = input_features.metadata
        
        text = f"Generate Clone Hero chart for {metadata.get('song_name', 'song')} by {metadata.get('artist', 'artist')}\n"
        text += f"Difficulty: {input_features.difficulty}\n"
        text += f"Genre: {metadata.get('genre', 'rock')}\n"
        text += f"Tempo: {features.get('tempo', 120):.1f} BPM\n"
        text += f"Duration: {features.get('duration', 180):.1f} seconds\n"
        text += f"Total notes: {features.get('total_notes', 0)}\n"
        text += f"Average sustain: {features.get('avg_sustain', 0):.1f}\n"
        text += f"Open notes ratio: {features.get('open_notes_ratio', 0):.2f}\n"
        
        return text
    
    def _prepare_features_tensor(self, features: Dict[str, float]) -> Optional[torch.Tensor]:
        """Prepare features as tensor."""
        # Define feature order
        feature_keys = [
            'tempo', 'duration', 'total_notes', 'avg_sustain', 'open_notes_ratio',
            'avg_spacing', 'min_spacing', 'max_spacing', 'chroma_mean', 'mfcc_mean'
        ]
        
        # Extract features in order
        feature_values = []
        for key in feature_keys:
            value = features.get(key, 0.0)
            feature_values.append(float(value))
        
        # Pad or truncate to fixed size
        target_size = 50
        if len(feature_values) < target_size:
            feature_values.extend([0.0] * (target_size - len(feature_values)))
        else:
            feature_values = feature_values[:target_size]
        
        return torch.tensor(feature_values, dtype=torch.float32).unsqueeze(0)
    
    def _parse_generated_text(self, text: str) -> List[Tuple[int, int, int]]:
        """Parse generated text into note sequence."""
        note_sequence = []
        
        # Split text into lines
        lines = text.split('\n')
        
        for line in lines:
            # Look for note patterns like "tick:fret:sustain"
            if ':' in line and line.strip():
                parts = line.strip().split(':')
                if len(parts) >= 3:
                    try:
                        tick = int(parts[0])
                        fret = int(parts[1])
                        sustain = int(parts[2])
                        note_sequence.append((tick, fret, sustain))
                    except ValueError:
                        continue
        
        return note_sequence
    
    def _calculate_confidence(self, generated_ids: torch.Tensor) -> float:
        """Calculate confidence in generated output."""
        # Simple confidence based on sequence length and token probabilities
        sequence_length = len(generated_ids)
        if sequence_length == 0:
            return 0.0
        
        # Normalize by expected length
        expected_length = 100  # Approximate expected note count
        length_confidence = min(sequence_length / expected_length, 1.0)
        
        return length_confidence


class ChartLLMTrainer:
    """Trainer for the Chart LLM model."""
    
    def __init__(self, model: ChartLLM, output_dir: str):
        self.model = model
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Initialize scaler for features
        self.feature_scaler = StandardScaler()
        
    def train(self, training_data: pd.DataFrame, 
              validation_split: float = 0.2,
              batch_size: int = 8,
              epochs: int = 10,
              learning_rate: float = 5e-5):
        """Train the model on the provided data."""
        
        # Prepare data
        train_data, val_data = train_test_split(training_data, test_size=validation_split)
        
        # Create datasets
        train_dataset = self._create_dataset(train_data)
        val_dataset = self._create_dataset(val_data)
        
        # Create data loaders
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
        
        # Setup optimizer
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=learning_rate)
        
        # Training loop
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model.to(device)
        
        best_val_loss = float('inf')
        
        for epoch in range(epochs):
            # Training phase
            self.model.train()
            train_loss = 0.0
            
            for batch in tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs} - Training"):
                optimizer.zero_grad()
                
                input_ids = batch['input_ids'].to(device)
                attention_mask = batch['attention_mask'].to(device)
                labels = batch['labels'].to(device)
                
                outputs = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels
                )
                
                loss = outputs['loss']
                loss.backward()
                optimizer.step()
                
                train_loss += loss.item()
            
            # Validation phase
            self.model.eval()
            val_loss = 0.0
            
            with torch.no_grad():
                for batch in tqdm(val_loader, desc=f"Epoch {epoch+1}/{epochs} - Validation"):
                    input_ids = batch['input_ids'].to(device)
                    attention_mask = batch['attention_mask'].to(device)
                    labels = batch['labels'].to(device)
                    
                    outputs = self.model(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        labels=labels
                    )
                    
                    val_loss += outputs['loss'].item()
            
            # Calculate average losses
            avg_train_loss = train_loss / len(train_loader)
            avg_val_loss = val_loss / len(val_loader)
            
            print(f"Epoch {epoch+1}: Train Loss: {avg_train_loss:.4f}, Val Loss: {avg_val_loss:.4f}")
            
            # Save best model
            if avg_val_loss < best_val_loss:
                best_val_loss = avg_val_loss
                self.save_model("best_model")
        
        # Save final model
        self.save_model("final_model")
        
        print("Training completed!")
    
    def _create_dataset(self, data: pd.DataFrame) -> ChartDataset:
        """Create dataset from DataFrame."""
        # Convert DataFrame to list of dictionaries
        data_list = []
        
        for _, row in data.iterrows():
            # Extract note sequence from string representation
            note_sequence = self._parse_note_sequence_string(row.get('note_sequence', '[]'))
            
            item = {
                'features': {
                    'tempo': row.get('tempo', 120),
                    'duration': row.get('duration', 180),
                    'total_notes': row.get('total_notes', 0),
                    'avg_sustain': row.get('avg_sustain', 0),
                    'open_notes_ratio': row.get('open_notes_ratio', 0),
                    'avg_spacing': row.get('avg_spacing', 0),
                    'min_spacing': row.get('min_spacing', 0),
                    'max_spacing': row.get('max_spacing', 0),
                    'chroma_mean': row.get('chroma_mean', 0),
                    'mfcc_mean': row.get('mfcc_mean', 0)
                },
                'metadata': {
                    'song_name': row.get('song_name', 'Unknown'),
                    'artist': row.get('artist', 'Unknown'),
                    'genre': row.get('genre', 'rock')
                },
                'difficulty': row.get('difficulty', 'ExpertSingle'),
                'note_sequence': note_sequence
            }
            
            data_list.append(item)
        
        return ChartDataset(data_list, self.model.tokenizer)
    
    def _parse_note_sequence_string(self, note_sequence_str: str) -> List[Tuple[int, int, int]]:
        """Parse note sequence from string representation."""
        try:
            # Handle different string formats
            if note_sequence_str.startswith('[') and note_sequence_str.endswith(']'):
                # List format
                import ast
                note_list = ast.literal_eval(note_sequence_str)
                return [(int(note[0]), int(note[1]), int(note[2])) for note in note_list]
            else:
                # Space-separated format
                notes = note_sequence_str.split()
                note_sequence = []
                for note in notes:
                    if ':' in note:
                        parts = note.split(':')
                        if len(parts) >= 3:
                            note_sequence.append((int(parts[0]), int(parts[1]), int(parts[2])))
                return note_sequence
        except:
            return []
    
    def save_model(self, name: str):
        """Save the trained model."""
        model_path = self.output_dir / name
        model_path.mkdir(exist_ok=True)
        
        # Save model state
        torch.save(self.model.state_dict(), model_path / "model.pt")
        
        # Save tokenizer
        self.model.tokenizer.save_pretrained(model_path)
        
        # Save scaler
        with open(model_path / "scaler.pkl", 'wb') as f:
            pickle.dump(self.feature_scaler, f)
        
        print(f"Model saved to {model_path}")
    
    def load_model(self, name: str):
        """Load a trained model."""
        model_path = self.output_dir / name
        
        # Load model state
        self.model.load_state_dict(torch.load(model_path / "model.pt"))
        
        # Load tokenizer
        self.model.tokenizer = self.model.tokenizer.from_pretrained(model_path)
        
        # Load scaler
        with open(model_path / "scaler.pkl", 'rb') as f:
            self.feature_scaler = pickle.load(f)
        
        print(f"Model loaded from {model_path}")


def train_chart_llm(training_data_path: str, output_dir: str, **kwargs):
    """Convenience function to train the Chart LLM."""
    
    # Load training data
    if training_data_path.endswith('.csv'):
        data = pd.read_csv(training_data_path)
    else:
        data = pd.read_pickle(training_data_path)
    
    # Initialize model
    model = ChartLLM()
    
    # Initialize trainer
    trainer = ChartLLMTrainer(model, output_dir)
    
    # Train model
    trainer.train(data, **kwargs)
    
    return trainer


if __name__ == "__main__":
    # Example usage
    training_data_path = "data/training_charts/training_dataset.csv"
    output_dir = "data/models"
    
    # Train the model
    trainer = train_chart_llm(
        training_data_path=training_data_path,
        output_dir=output_dir,
        epochs=5,
        batch_size=4,
        learning_rate=5e-5
    )
    
    print("Training completed!")