#!/usr/bin/env python3
"""
Main Training Script for Clone Composer

This script orchestrates the complete training pipeline:
1. Prepare training data
2. Train the model
3. Export the model for deployment
"""

import argparse
import sys
from pathlib import Path

# Add src to path for imports
sys.path.append(str(Path(__file__).parent.parent.parent))

from src.training.prepare_training_data import process_training_data
from src.training.train_model import train_model
from src.training.export_model import ModelExporter


def main():
    """Main training pipeline."""
    parser = argparse.ArgumentParser(description="Train Clone Composer model")
    parser.add_argument("--data-dir", type=str, default="data/training",
                       help="Directory containing training data")
    parser.add_argument("--output-dir", type=str, default="src/models/checkpoints",
                       help="Directory to save model checkpoints")
    parser.add_argument("--epochs", type=int, default=50,
                       help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=32,
                       help="Training batch size")
    parser.add_argument("--learning-rate", type=float, default=0.001,
                       help="Learning rate")
    parser.add_argument("--export", action="store_true",
                       help="Export model after training")
    
    args = parser.parse_args()
    
    print("🎸 CLONE COMPOSER TRAINING PIPELINE")
    print("=" * 50)
    
    # Step 1: Prepare training data
    print("\n📊 Step 1: Preparing training data...")
    try:
        data_loader = process_training_data(
            data_dir=Path(args.data_dir),
            output_dir=Path("processed_data")
        )
        print("✅ Training data prepared successfully")
    except Exception as e:
        print(f"❌ Failed to prepare training data: {e}")
        return 1
    
    # Step 2: Train the model
    print("\n🤖 Step 2: Training model...")
    try:
        model_config = {
            'audio_input_dim': 6,
            'hidden_dim': 256,
            'num_layers': 6,
            'num_heads': 8,
            'dropout': 0.1,
            'note_output_dim': 8
        }
        
        best_model_path = train_model(
            data_loader=data_loader,
            model_config=model_config,
            num_epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.learning_rate,
            save_dir=Path(args.output_dir)
        )
        print(f"✅ Model training completed. Best model: {best_model_path}")
    except Exception as e:
        print(f"❌ Failed to train model: {e}")
        return 1
    
    # Step 3: Export model (optional)
    if args.export:
        print("\n📦 Step 3: Exporting model for deployment...")
        try:
            exporter = ModelExporter()
            export_path = exporter.export_model(
                model_path=best_model_path,
                config=model_config
            )
            print(f"✅ Model exported to: {export_path}")
            
            # Create deployment package
            package_path = exporter.create_deployment_package(best_model_path.stem)
            print(f"✅ Deployment package created: {package_path}")
        except Exception as e:
            print(f"❌ Failed to export model: {e}")
            return 1
    
    print("\n🎉 Training pipeline completed successfully!")
    return 0


if __name__ == "__main__":
    sys.exit(main())

