# Clone Hero Chart Generator LLM

An AI-powered system that generates Clone Hero charts from audio files using machine learning and music analysis.

## Overview

This project creates a tailored Large Language Model (LLM) that can analyze songs and generate playable Clone Hero charts. The system combines:

- **Audio Analysis**: Extracting musical features like tempo, beat detection, and note patterns
- **Music Theory**: Understanding chord progressions, scales, and musical structure
- **Chart Generation**: Converting musical analysis into Clone Hero's `.chart` format
- **Machine Learning**: Training on existing Clone Hero charts to learn charting patterns

## Features

- 🎵 **Audio Input**: Accepts various audio formats (MP3, WAV, OGG, etc.)
- 🎸 **Multi-Difficulty**: Generates charts for multiple difficulty levels
- 🎯 **Beat Detection**: Advanced beat and tempo analysis
- 🎼 **Music Theory**: Chord and scale recognition
- 📊 **Chart Validation**: Ensures generated charts are playable
- 🎮 **Clone Hero Compatible**: Outputs standard `.chart` and `.ini` files

## Project Structure

```
Clone-Composer/
├── src/
│   ├── audio_analysis/     # Audio processing and feature extraction
│   ├── chart_generator/    # Chart format generation
│   ├── ml_model/          # Machine learning components
│   ├── music_theory/      # Music theory analysis
│   └── utils/             # Utility functions
├── data/
│   ├── training_charts/   # Training data from Clone Hero charts
│   ├── audio_samples/     # Sample audio files for testing
│   └── models/           # Trained model files
├── notebooks/            # Jupyter notebooks for experimentation
├── tests/               # Unit tests
└── examples/            # Example usage and outputs
```

## Installation

```bash
# Clone the repository
git clone <repository-url>
cd Clone-Composer

# Install dependencies
pip install -r requirements.txt

# Install additional audio processing libraries
pip install librosa essentia-tensorflow
```

## Usage

### Basic Usage

```python
from clone_composer import ChartGenerator

# Initialize the chart generator
generator = ChartGenerator()

# Generate a chart from an audio file
chart_data = generator.generate_chart("path/to/song.mp3")

# Save the chart
generator.save_chart(chart_data, "output_directory")
```

### Advanced Usage

```python
# Customize generation parameters
chart_data = generator.generate_chart(
    "path/to/song.mp3",
    difficulty="expert",
    genre="rock",
    custom_tempo=120,
    chart_style="technical"
)
```

## Training Data

The system is trained on Clone Hero charts from your local collection at:
`C:\Users\JaceM\AppData\Roaming\Clone Hero Songs`

## Chart Format

Clone Hero charts use a specific format with sections:

- `[Song]`: Song metadata and settings
- `[SyncTrack]`: Tempo and time signature changes
- `[Events]`: Section markers and events
- `[ExpertSingle]`, `[HardSingle]`, etc.: Note tracks for different difficulties

### Note Format
```
tick = N fret sustain
```
- `tick`: Timing in MIDI ticks
- `fret`: Fret position (0-6, where 0=open, 1-5=frets, 6=star power)
- `sustain`: Note duration in ticks

## Development

### Setting up the development environment

```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install development dependencies
pip install -r requirements-dev.txt

# Run tests
pytest tests/
```

### Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests for new functionality
5. Submit a pull request

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Acknowledgments

- Clone Hero community for chart format documentation
- Librosa for audio analysis capabilities
- The music theory and machine learning communities