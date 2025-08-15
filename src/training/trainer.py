"""
Training pipeline for the audio-to-chart model.
"""

import os
import time
from pathlib import Path
from typing import Dict, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
import numpy as np
from tqdm import tqdm

from ..model.chart_model import AudioToChartModel, ChartLoss, create_model
from ..model.data_processor import prepare_training_data


class ModelTrainer:
    """Trainer for the audio-to-chart model."""
    
    def __init__(self,
                 model: AudioToChartModel,
                 train_loader: DataLoader,
                 val_loader: DataLoader,
                 device: torch.device,
                 learning_rate: float = 1e-4,
                 weight_decay: float = 1e-5,
                 warmup_steps: int = 1000,
                 max_grad_norm: float = 1.0,
                 save_dir: Union[str, Path] = "checkpoints"):
        """
        Initialize trainer.
        
        Args:
            model: Model to train
            train_loader: Training data loader
            val_loader: Validation data loader
            device: Device to train on
            learning_rate: Learning rate
            weight_decay: Weight decay for optimizer
            warmup_steps: Number of warmup steps
            max_grad_norm: Maximum gradient norm for clipping
            save_dir: Directory to save checkpoints
        """
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)
        
        # Loss function
        self.criterion = ChartLoss()
        
        # Optimizer with warmup
        self.optimizer = optim.AdamW(
            model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay,
            betas=(0.9, 0.98),
            eps=1e-9
        )
        
        # Learning rate scheduler
        self.scheduler = optim.lr_scheduler.OneCycleLR(
            self.optimizer,
            max_lr=learning_rate,
            total_steps=len(train_loader) * 100,  # Assume 100 epochs max
            pct_start=0.1,
            anneal_strategy='cos'
        )
        
        self.warmup_steps = warmup_steps
        self.max_grad_norm = max_grad_norm
        
        # Training state
        self.current_epoch = 0
        self.global_step = 0
        self.best_val_loss = float('inf')
        
        # Logging
        self.writer = SummaryWriter(log_dir=self.save_dir / "logs")
        
        # Metrics tracking
        self.train_losses = []
        self.val_losses = []
    
    def train_epoch(self) -> Dict[str, float]:
        """Train for one epoch."""
        self.model.train()
        
        total_loss = 0.0
        num_batches = len(self.train_loader)
        
        progress_bar = tqdm(self.train_loader, desc=f"Epoch {self.current_epoch}")
        
        for batch_idx, (audio_features, chart_features) in enumerate(progress_bar):
            # Move data to device
            audio_features = audio_features.to(self.device)
            chart_features = chart_features.to(self.device)
            
            # Forward pass
            self.optimizer.zero_grad()
            
            predictions = self.model(audio_features, chart_features)
            loss = self.criterion(predictions, chart_features)
            
            # Backward pass
            loss.backward()
            
            # Gradient clipping
            if self.max_grad_norm > 0:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
            
            # Optimizer step
            self.optimizer.step()
            
            # Learning rate warmup
            if self.global_step < self.warmup_steps:
                lr_scale = min(1.0, float(self.global_step + 1) / self.warmup_steps)
                for pg in self.optimizer.param_groups:
                    pg['lr'] = lr_scale * self.scheduler.get_last_lr()[0]
            else:
                self.scheduler.step()
            
            # Update metrics
            total_loss += loss.item()
            self.global_step += 1
            
            # Update progress bar
            progress_bar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'lr': f'{self.optimizer.param_groups[0]["lr"]:.2e}'
            })
            
            # Log to tensorboard
            if self.global_step % 100 == 0:
                self.writer.add_scalar('train/loss', loss.item(), self.global_step)
                self.writer.add_scalar('train/lr', self.optimizer.param_groups[0]['lr'], self.global_step)
        
        avg_loss = total_loss / num_batches
        self.train_losses.append(avg_loss)
        
        return {'train_loss': avg_loss}
    
    def validate(self) -> Dict[str, float]:
        """Validate the model."""
        self.model.eval()
        
        total_loss = 0.0
        num_batches = len(self.val_loader)
        
        with torch.no_grad():
            for audio_features, chart_features in tqdm(self.val_loader, desc="Validation"):
                # Move data to device
                audio_features = audio_features.to(self.device)
                chart_features = chart_features.to(self.device)
                
                # Forward pass
                predictions = self.model(audio_features, chart_features)
                loss = self.criterion(predictions, chart_features)
                
                total_loss += loss.item()
        
        avg_loss = total_loss / num_batches
        self.val_losses.append(avg_loss)
        
        # Log to tensorboard
        self.writer.add_scalar('val/loss', avg_loss, self.current_epoch)
        
        return {'val_loss': avg_loss}
    
    def save_checkpoint(self, metrics: Dict[str, float], is_best: bool = False) -> None:
        """Save model checkpoint."""
        checkpoint = {
            'epoch': self.current_epoch,
            'global_step': self.global_step,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'best_val_loss': self.best_val_loss,
            'metrics': metrics,
            'train_losses': self.train_losses,
            'val_losses': self.val_losses
        }
        
        # Save regular checkpoint
        checkpoint_path = self.save_dir / f"checkpoint_epoch_{self.current_epoch}.pt"
        torch.save(checkpoint, checkpoint_path)
        
        # Save best model
        if is_best:
            best_path = self.save_dir / "best_model.pt"
            torch.save(checkpoint, best_path)
            print(f"New best model saved with validation loss: {metrics['val_loss']:.4f}")
        
        # Keep only last 3 checkpoints
        checkpoints = list(self.save_dir.glob("checkpoint_epoch_*.pt"))
        if len(checkpoints) > 3:
            checkpoints.sort(key=lambda x: x.stat().st_mtime)
            for old_checkpoint in checkpoints[:-3]:
                old_checkpoint.unlink()
    
    def load_checkpoint(self, checkpoint_path: Union[str, Path]) -> None:
        """Load model checkpoint."""
        checkpoint_path = Path(checkpoint_path)
        if not checkpoint_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
        
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        
        self.current_epoch = checkpoint['epoch']
        self.global_step = checkpoint['global_step']
        self.best_val_loss = checkpoint['best_val_loss']
        self.train_losses = checkpoint.get('train_losses', [])
        self.val_losses = checkpoint.get('val_losses', [])
        
        print(f"Loaded checkpoint from epoch {self.current_epoch}")
    
    def train(self, 
              num_epochs: int,
              validate_every: int = 1,
              save_every: int = 5,
              early_stopping_patience: int = 10) -> None:
        """
        Train the model.
        
        Args:
            num_epochs: Number of epochs to train
            validate_every: Validate every N epochs
            save_every: Save checkpoint every N epochs
            early_stopping_patience: Stop training if no improvement for N epochs
        """
        print(f"Starting training for {num_epochs} epochs")
        print(f"Device: {self.device}")
        print(f"Model parameters: {sum(p.numel() for p in self.model.parameters()):,}")
        
        patience_counter = 0
        start_time = time.time()
        
        for epoch in range(self.current_epoch, num_epochs):
            self.current_epoch = epoch
            
            # Train epoch
            train_metrics = self.train_epoch()
            
            # Validate
            val_metrics = {}
            if epoch % validate_every == 0:
                val_metrics = self.validate()
                
                # Check for improvement
                val_loss = val_metrics['val_loss']
                is_best = val_loss < self.best_val_loss
                
                if is_best:
                    self.best_val_loss = val_loss
                    patience_counter = 0
                else:
                    patience_counter += 1
                
                # Early stopping
                if patience_counter >= early_stopping_patience:
                    print(f"Early stopping triggered after {patience_counter} epochs without improvement")
                    break
            
            # Save checkpoint
            if epoch % save_every == 0 or epoch == num_epochs - 1:
                all_metrics = {**train_metrics, **val_metrics}
                is_best = val_metrics.get('val_loss', float('inf')) == self.best_val_loss
                self.save_checkpoint(all_metrics, is_best)
            
            # Print progress
            elapsed_time = time.time() - start_time
            print(f"Epoch {epoch}: Train Loss: {train_metrics['train_loss']:.4f}")
            if val_metrics:
                print(f"           Val Loss: {val_metrics['val_loss']:.4f}")
            print(f"           Time: {elapsed_time:.1f}s")
        
        print("Training completed!")
        self.writer.close()
    
    def generate_sample(self, audio_features: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Generate a sample chart from audio features."""
        self.model.eval()
        
        with torch.no_grad():
            audio_features = audio_features.to(self.device)
            generated = self.model.generate(audio_features)
        
        return generated


def train_model(data_dir: Union[str, Path],
                model_config: Optional[Dict] = None,
                training_config: Optional[Dict] = None,
                save_dir: Union[str, Path] = "checkpoints") -> ModelTrainer:
    """
    Train the audio-to-chart model.
    
    Args:
        data_dir: Directory containing training data
        model_config: Model configuration
        training_config: Training configuration
        save_dir: Directory to save checkpoints
        
    Returns:
        Trained model trainer
    """
    # Default configurations
    if model_config is None:
        model_config = {
            'audio_input_dim': 512,
            'chart_output_dim': 11,
            'hidden_dim': 256,
            'num_encoder_layers': 4,
            'num_decoder_layers': 4,
            'num_heads': 8,
            'dropout': 0.1
        }
    
    if training_config is None:
        training_config = {
            'num_epochs': 50,
            'batch_size': 16,
            'learning_rate': 1e-4,
            'weight_decay': 1e-5,
            'sequence_length': 100,
            'test_size': 0.2,
            'validate_every': 1,
            'save_every': 5,
            'early_stopping_patience': 10
        }
    
    # Setup device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Prepare data
    print("Preparing training data...")
    train_loader, val_loader = prepare_training_data(
        data_dir=data_dir,
        sequence_length=training_config['sequence_length'],
        batch_size=training_config['batch_size'],
        test_size=training_config['test_size']
    )
    
    # Create model
    print("Creating model...")
    model = create_model(**model_config)
    
    # Create trainer
    trainer = ModelTrainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        learning_rate=training_config['learning_rate'],
        weight_decay=training_config['weight_decay'],
        save_dir=save_dir
    )
    
    # Train model
    trainer.train(
        num_epochs=training_config['num_epochs'],
        validate_every=training_config['validate_every'],
        save_every=training_config['save_every'],
        early_stopping_patience=training_config['early_stopping_patience']
    )
    
    return trainer


if __name__ == "__main__":
    import sys
    import argparse
    
    parser = argparse.ArgumentParser(description="Train audio-to-chart model")
    parser.add_argument("data_dir", help="Directory containing training data")
    parser.add_argument("--save_dir", default="checkpoints", help="Directory to save checkpoints")
    parser.add_argument("--epochs", type=int, default=50, help="Number of epochs")
    parser.add_argument("--batch_size", type=int, default=16, help="Batch size")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate")
    parser.add_argument("--hidden_dim", type=int, default=256, help="Hidden dimension")
    parser.add_argument("--resume", help="Path to checkpoint to resume from")
    
    args = parser.parse_args()
    
    # Model configuration
    model_config = {
        'hidden_dim': args.hidden_dim,
    }
    
    # Training configuration
    training_config = {
        'num_epochs': args.epochs,
        'batch_size': args.batch_size,
        'learning_rate': args.lr,
    }
    
    try:
        trainer = train_model(
            data_dir=args.data_dir,
            model_config=model_config,
            training_config=training_config,
            save_dir=args.save_dir
        )
        
        # Resume from checkpoint if specified
        if args.resume:
            trainer.load_checkpoint(args.resume)
        
        print("Training completed successfully!")
        
    except Exception as e:
        print(f"Training failed: {e}")
        sys.exit(1)
