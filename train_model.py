#!/usr/bin/env python3
"""
Train the Clone Composer model on prepared training data.
"""

import argparse
import json
import sys
from pathlib import Path

import torch

from src.training.trainer import train_model


def main():
    parser = argparse.ArgumentParser(
        description="Train Clone Composer model",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python train_model.py data/quick_training_data
  python train_model.py data/quick_training_data --epochs 100 --batch-size 32
  python train_model.py data/quick_training_data --resume checkpoints/best_model.pt
  python train_model.py data/quick_training_data --config config.json
        """
    )
    
    parser.add_argument(
        "data_dir",
        help="Directory containing prepared training data"
    )
    
    parser.add_argument(
        "--save-dir",
        default="checkpoints",
        help="Directory to save model checkpoints (default: checkpoints)"
    )
    
    parser.add_argument(
        "--config",
        help="Path to JSON configuration file"
    )
    
    # Training parameters
    parser.add_argument(
        "--epochs",
        type=int,
        default=50,
        help="Number of training epochs (default: 50)"
    )
    
    parser.add_argument(
        "--batch-size",
        type=int,
        default=16,
        help="Batch size (default: 16)"
    )
    
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=1e-4,
        help="Learning rate (default: 1e-4)"
    )
    
    parser.add_argument(
        "--weight-decay",
        type=float,
        default=1e-5,
        help="Weight decay (default: 1e-5)"
    )
    
    parser.add_argument(
        "--sequence-length",
        type=int,
        default=100,
        help="Sequence length for training (default: 100)"
    )
    
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.2,
        help="Fraction of data for testing (default: 0.2)"
    )
    
    # Model parameters
    parser.add_argument(
        "--hidden-dim",
        type=int,
        default=256,
        help="Hidden dimension (default: 256)"
    )
    
    parser.add_argument(
        "--encoder-layers",
        type=int,
        default=4,
        help="Number of encoder layers (default: 4)"
    )
    
    parser.add_argument(
        "--decoder-layers",
        type=int,
        default=4,
        help="Number of decoder layers (default: 4)"
    )
    
    parser.add_argument(
        "--num-heads",
        type=int,
        default=8,
        help="Number of attention heads (default: 8)"
    )
    
    parser.add_argument(
        "--dropout",
        type=float,
        default=0.1,
        help="Dropout rate (default: 0.1)"
    )
    
    # Training control
    parser.add_argument(
        "--validate-every",
        type=int,
        default=1,
        help="Validate every N epochs (default: 1)"
    )
    
    parser.add_argument(
        "--save-every",
        type=int,
        default=5,
        help="Save checkpoint every N epochs (default: 5)"
    )
    
    parser.add_argument(
        "--early-stopping",
        type=int,
        default=10,
        help="Early stopping patience (default: 10)"
    )
    
    parser.add_argument(
        "--resume",
        help="Path to checkpoint to resume training from"
    )
    
    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "cuda"],
        default="auto",
        help="Device to use for training (default: auto)"
    )
    
    args = parser.parse_args()
    
    # Check data directory
    data_dir = Path(args.data_dir)
    if not data_dir.exists():
        print(f"Error: Data directory does not exist: {data_dir}")
        sys.exit(1)
    
    # Load configuration from file if provided
    config = {}
    if args.config:
        config_path = Path(args.config)
        if not config_path.exists():
            print(f"Error: Configuration file does not exist: {config_path}")
            sys.exit(1)
        
        with open(config_path, 'r') as f:
            config = json.load(f)
        print(f"Loaded configuration from: {config_path}")
    
    # Set device
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    
    print(f"Using device: {device}")
    
    # Model configuration (command line args override config file)
    model_config_from_file = config.get('model_config', {})
    model_config = {
        'audio_input_dim': model_config_from_file.get('audio_input_dim', 512),
        'chart_output_dim': model_config_from_file.get('chart_output_dim', 12),
        'hidden_dim': model_config_from_file.get('hidden_dim', args.hidden_dim),
        'num_encoder_layers': model_config_from_file.get('num_encoder_layers', args.encoder_layers),
        'num_decoder_layers': model_config_from_file.get('num_decoder_layers', args.decoder_layers),
        'num_heads': model_config_from_file.get('num_heads', args.num_heads),
        'dropout': model_config_from_file.get('dropout', args.dropout)
    }
    
    # Training configuration
    training_config_from_file = config.get('training_config', {})
    training_config = {
        'num_epochs': training_config_from_file.get('num_epochs', args.epochs),
        'batch_size': training_config_from_file.get('batch_size', args.batch_size),
        'learning_rate': training_config_from_file.get('learning_rate', args.learning_rate),
        'weight_decay': training_config_from_file.get('weight_decay', args.weight_decay),
        'sequence_length': training_config_from_file.get('sequence_length', args.sequence_length),
        'test_size': training_config_from_file.get('test_size', args.test_size),
        'validate_every': training_config_from_file.get('validate_every', args.validate_every),
        'save_every': training_config_from_file.get('save_every', args.save_every),
        'early_stopping_patience': training_config_from_file.get('early_stopping_patience', args.early_stopping)
    }
    
    print("Training Configuration:")
    print(f"  Data directory: {data_dir}")
    print(f"  Save directory: {args.save_dir}")
    print(f"  Epochs: {training_config['num_epochs']}")
    print(f"  Batch size: {training_config['batch_size']}")
    print(f"  Learning rate: {training_config['learning_rate']}")
    print(f"  Sequence length: {training_config['sequence_length']}")
    print(f"  Hidden dimension: {model_config['hidden_dim']}")
    print()
    
    try:
        # Train model
        trainer = train_model(
            data_dir=data_dir,
            model_config=model_config,
            training_config=training_config,
            save_dir=args.save_dir
        )
        
        # Resume from checkpoint if specified
        if args.resume:
            print(f"Resuming training from: {args.resume}")
            trainer.load_checkpoint(args.resume)
        
        print("Training completed successfully!")
        
        # Save final configuration
        final_config = {
            'model_config': model_config,
            'training_config': training_config,
            'device': str(device)
        }
        
        config_save_path = Path(args.save_dir) / "training_config.json"
        with open(config_save_path, 'w') as f:
            json.dump(final_config, f, indent=2)
        
        print(f"Training configuration saved to: {config_save_path}")
        
    except KeyboardInterrupt:
        print("\nTraining interrupted by user")
        sys.exit(1)
    except Exception as e:
        print(f"Training failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
