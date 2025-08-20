#!/usr/bin/env python3
"""
Model Export Utility for Clone Composer

This module exports trained models for deployment in non-Python applications.
"""

import json
import torch
import numpy as np
from pathlib import Path
from typing import Dict, Any, Optional
import pickle

from ..model.note_sequence_model import AudioToNoteSequenceModel
from ..audio_processing.feature_extractor import AudioFeatureExtractor


class ModelExporter:
    """Export trained models for deployment."""
    
    def __init__(self, model_dir: Path = Path("src/models")):
        self.model_dir = model_dir
        self.export_dir = model_dir / "exported"
        self.export_dir.mkdir(exist_ok=True)
    
    def export_model(self, 
                    model_path: Path,
                    config: Dict[str, Any],
                    feature_scaler: Optional[Any] = None,
                    preprocessing_config: Optional[Dict[str, Any]] = None) -> Path:
        """
        Export a trained model for deployment.
        
        Args:
            model_path: Path to the trained model checkpoint
            config: Model configuration dictionary
            feature_scaler: Optional feature scaler for preprocessing
            preprocessing_config: Optional preprocessing configuration
            
        Returns:
            Path to the exported model directory
        """
        # Load the trained model
        model = self._load_model(model_path, config)
        
        # Create export directory
        model_name = model_path.stem
        export_path = self.export_dir / model_name
        export_path.mkdir(exist_ok=True)
        
        # Export model weights
        self._export_weights(model, export_path)
        
        # Export configuration
        self._export_config(config, feature_scaler, preprocessing_config, export_path)
        
        # Export feature extraction parameters
        self._export_feature_config(export_path)
        
        print(f"✅ Model exported to: {export_path}")
        return export_path
    
    def _load_model(self, model_path: Path, config: Dict[str, Any]) -> AudioToNoteSequenceModel:
        """Load the trained model from checkpoint."""
        model = AudioToNoteSequenceModel(
            audio_input_dim=config.get('audio_input_dim', 6),
            hidden_dim=config.get('hidden_dim', 256),
            num_layers=config.get('num_layers', 6),
            num_heads=config.get('num_heads', 8),
            dropout=config.get('dropout', 0.1),
            note_output_dim=config.get('note_output_dim', 8)
        )
        
        checkpoint = torch.load(model_path, map_location='cpu')
        model.load_state_dict(checkpoint['model_state_dict'])
        model.eval()
        
        return model
    
    def _export_weights(self, model: AudioToNoteSequenceModel, export_path: Path):
        """Export model weights."""
        # Save PyTorch model
        torch.save(model.state_dict(), export_path / "model_weights.pt")
        
        # Save model architecture info
        model_info = {
            'audio_input_dim': model.audio_input_dim,
            'hidden_dim': model.hidden_dim,
            'note_output_dim': model.note_output_dim,
            'num_layers': model.transformer_encoder.num_layers,
            'num_heads': model.transformer_encoder.layers[0].self_attn.num_heads
        }
        
        with open(export_path / "model_architecture.json", 'w') as f:
            json.dump(model_info, f, indent=2)
    
    def _export_config(self, 
                      config: Dict[str, Any], 
                      feature_scaler: Optional[Any],
                      preprocessing_config: Optional[Dict[str, Any]],
                      export_path: Path):
        """Export model configuration."""
        export_config = {
            'model': {
                'input_features': 6,
                'output_classes': 8,
                'architecture': 'transformer',
                'config': config
            },
            'preprocessing': {
                'feature_scaler': feature_scaler,
                'config': preprocessing_config or {}
            },
            'inference': {
                'note_threshold': 0.5,
                'fret_threshold': 0.3,
                'max_time_tolerance': 0.1
            }
        }
        
        with open(export_path / "config.json", 'w') as f:
            json.dump(export_config, f, indent=2, default=str)
    
    def _export_feature_config(self, export_path: Path):
        """Export feature extraction configuration."""
        # Get default feature extractor parameters
        extractor = AudioFeatureExtractor()
        
        feature_config = {
            'audio_processing': {
                'sample_rate': extractor.sample_rate,
                'hop_length': extractor.hop_length,
                'n_fft': extractor.n_fft,
                'n_mels': extractor.n_mels
            },
            'onset_detection': {
                'pre_max': 20,
                'post_max': 20,
                'pre_avg': 100,
                'post_avg': 100,
                'delta': 0.2,
                'wait': 0
            },
            'pitch_detection': {
                'fmin': 50,
                'fmax': 8000,
                'hop_length': extractor.hop_length
            }
        }
        
        with open(export_path / "feature_config.json", 'w') as f:
            json.dump(feature_config, f, indent=2)
    
    def create_deployment_package(self, model_name: str) -> Path:
        """Create a complete deployment package."""
        model_path = self.export_dir / model_name
        
        if not model_path.exists():
            raise ValueError(f"Model {model_name} not found in {self.export_dir}")
        
        # Create deployment package
        package_path = self.model_dir / f"{model_name}_deployment"
        package_path.mkdir(exist_ok=True)
        
        # Copy model files
        import shutil
        shutil.copytree(model_path, package_path / "model", dirs_exist_ok=True)
        
        # Create deployment README
        self._create_deployment_readme(package_path, model_name)
        
        print(f"✅ Deployment package created: {package_path}")
        return package_path
    
    def _create_deployment_readme(self, package_path: Path, model_name: str):
        """Create a README for the deployment package."""
        readme_content = f"""# Clone Composer Model Deployment Package

## Model: {model_name}

This package contains the exported model for Clone Hero chart generation.

### Files:
- `model/model_weights.pt`: PyTorch model weights
- `model/model_architecture.json`: Model architecture specification
- `model/config.json`: Model configuration and parameters
- `model/feature_config.json`: Feature extraction parameters

### Usage:
1. Load the model weights using your preferred ML framework
2. Use the configuration files to set up preprocessing
3. Extract audio features using the specified parameters
4. Run inference to generate chart events

### Requirements:
- PyTorch (for model loading)
- Audio processing libraries (librosa, scipy, numpy)
- Feature extraction matching the configuration

### Integration:
The model expects 6-dimensional input features:
[onset_strength, f0, voiced_prob, pitch_class, rms_energy, spectral_centroid]

The model outputs 8-dimensional predictions:
[has_note, Blue, Green, Red, Yellow, Orange, Open, duration]
"""
        
        with open(package_path / "README.md", 'w') as f:
            f.write(readme_content)


def main():
    """Example usage of the model exporter."""
    exporter = ModelExporter()
    
    # Example: Export a trained model
    config = {
        'audio_input_dim': 6,
        'hidden_dim': 256,
        'num_layers': 6,
        'num_heads': 8,
        'dropout': 0.1,
        'note_output_dim': 8
    }
    
    # You would typically call this after training
    # export_path = exporter.export_model(
    #     model_path=Path("src/models/checkpoints/best_model.pt"),
    #     config=config
    # )
    
    print("Model exporter ready. Use after training to export models for deployment.")


if __name__ == "__main__":
    main()

