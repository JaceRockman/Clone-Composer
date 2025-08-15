# Clone Composer

An AI-powered system for generating Clone Hero charts from audio files using deep learning.

## Overview

Clone Composer uses a transformer-based neural network to analyze audio features and generate Clone Hero charts automatically. The system processes audio files through source separation, feature extraction, and chart generation to create playable guitar charts.

## Features

- **Audio Source Separation**: Uses Demucs to isolate guitar tracks from full songs
- **Advanced Feature Extraction**: Extracts comprehensive audio features using librosa
- **Deep Learning Model**: Transformer-based architecture for audio-to-chart mapping
- **Multiple Difficulties**: Generate charts for Easy, Medium, Hard, and Expert difficulties
- **Batch Processing**: Process multiple songs at once
- **Customizable**: Configurable model parameters and training settings

## Installation

1. Clone the repository:
```bash
git clone <repository-url>
cd Clone-Composer
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. (Optional) Install CUDA support for GPU acceleration:
```bash
# Follow PyTorch installation guide for your system
# https://pytorch.org/get-started/locally/
```

## Quick Start

### 1. Prepare Training Data

Organize your training data in the following structure:
```
data/
├── quick_training_data/
│   ├── Song1/
│   │   ├── song1.mp3
│   │   └── notes.chart
│   ├── Song2/
│   │   ├── song2.mp3
│   │   └── notes.chart
│   └── ...
```

Process the training data:
```bash
python prepare_training_data.py data/quick_training_data
```

This will:
- Extract guitar stems using Demucs
- Extract audio features from guitar stems
- Parse chart files and extract chart features

### 2. Train the Model

Train the model on your prepared data:
```bash
python train_model.py data/quick_training_data
```

Training options:
```bash
# Custom training parameters
python train_model.py data/quick_training_data --epochs 100 --batch-size 32 --learning-rate 1e-4

# Resume from checkpoint
python train_model.py data/quick_training_data --resume checkpoints/best_model.pt

# Use configuration file
python train_model.py data/quick_training_data --config config.json
```

### 3. Generate Charts

Generate charts from new audio files:
```bash
python generate_chart.py song.mp3 checkpoints/best_model.pt
```

Advanced generation options:
```bash
# Specify output and difficulty
python generate_chart.py song.mp3 model.pt --output song.chart --difficulty hard

# Add metadata
python generate_chart.py song.mp3 model.pt --song-name "My Song" --artist "Artist" --bpm 140

# Skip source separation (use original audio)
python generate_chart.py song.mp3 model.pt --no-demucs

# Batch processing
python generate_chart.py audio_folder/ model.pt --batch --output-dir generated_charts/
```

## Architecture

### Audio Processing Pipeline
1. **Source Separation**: Demucs isolates guitar tracks from full mix
2. **Feature Extraction**: Librosa extracts spectral, rhythmic, and harmonic features
3. **Preprocessing**: Features are aligned and normalized for model input

### Model Architecture
- **Encoder**: Transformer encoder processes audio features
- **Decoder**: Transformer decoder generates chart features
- **Output Heads**: Specialized heads for different chart elements (frets, density, etc.)

### Chart Generation
- **Feature Mapping**: Model outputs are converted to chart features
- **Note Placement**: Algorithm places notes based on predicted features
- **Format Conversion**: Generated charts are saved in Clone Hero .chart format

## Training Data Format

### Audio Files
- Supported formats: MP3, WAV, FLAC, M4A, OGG
- Recommended: High-quality audio (44.1kHz, 16-bit minimum)

### Chart Files
- Standard Clone Hero .chart format
- Must contain note data for at least one difficulty
- Timing information (BPM, time signatures) is extracted automatically

## Configuration

### Model Configuration
```json
{
  "audio_input_dim": 512,
  "chart_output_dim": 11,
  "hidden_dim": 256,
  "num_encoder_layers": 4,
  "num_decoder_layers": 4,
  "num_heads": 8,
  "dropout": 0.1
}
```

### Training Configuration
```json
{
  "num_epochs": 50,
  "batch_size": 16,
  "learning_rate": 1e-4,
  "weight_decay": 1e-5,
  "sequence_length": 100,
  "test_size": 0.2,
  "validate_every": 1,
  "save_every": 5,
  "early_stopping_patience": 10
}
```

## Performance Tips

### Training
- Use GPU acceleration for faster training
- Increase batch size if you have sufficient memory
- Monitor validation loss to avoid overfitting
- Use early stopping to prevent overtraining

### Generation
- Enable Demucs for better guitar isolation (slower but more accurate)
- Disable Demucs for faster generation if audio is already guitar-focused
- Use batch processing for multiple files

## Troubleshooting

### Common Issues

**CUDA out of memory**
- Reduce batch size
- Use CPU instead of GPU
- Reduce sequence length

**No training data found**
- Check directory structure
- Ensure MP3 and .chart files are in the same subdirectories
- Run data preparation script

**Poor chart quality**
- Increase training data
- Adjust model parameters
- Fine-tune generation thresholds

### Debug Mode
Enable verbose output for debugging:
```bash
python generate_chart.py song.mp3 model.pt --verbose
```

## Advanced Usage

### Custom Model Architecture
Modify model parameters in the training script or configuration file:
- `hidden_dim`: Model capacity
- `num_encoder_layers`/`num_decoder_layers`: Model depth
- `num_heads`: Attention heads
- `dropout`: Regularization

### Feature Engineering
Customize audio features in `src/audio_processing/feature_extractor.py`:
- Add new spectral features
- Modify time resolution
- Include additional rhythm features

### Chart Post-processing
Modify chart generation logic in `src/inference/chart_generator.py`:
- Adjust note placement thresholds
- Customize difficulty scaling
- Add pattern recognition

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Acknowledgments

- **Demucs**: Music source separation
- **Librosa**: Audio feature extraction
- **PyTorch**: Deep learning framework
- **Clone Hero**: Inspiration and chart format

## Citation

If you use Clone Composer in your research, please cite:

```bibtex
@software{clone_composer,
  title={Clone Composer: AI-Powered Clone Hero Chart Generation},
  author={Your Name},
  year={2024},
  url={https://github.com/your-username/clone-composer}
}
```
