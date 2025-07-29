# Quick Start Guide

Get up and running with the Clone Hero Chart Generator in minutes!

## 🚀 Installation

### Prerequisites
- Python 3.8 or higher
- Git

### Install the Package

```bash
# Clone the repository
git clone <repository-url>
cd Clone-Composer

# Create a virtual environment (recommended)
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Install the package in development mode
pip install -e .
```

## 🎵 Quick Usage

### 1. Generate a Chart from Audio

```bash
# Basic chart generation
python -m src.main generate "path/to/song.mp3" "output_directory"

# With custom options
python -m src.main generate "song.mp3" "output" \
    --difficulty expert \
    --genre rock \
    --style technical \
    --name "My Song" \
    --artist "My Band"
```

### 2. Analyze an Audio File

```bash
# Analyze audio features
python -m src.main analyze "song.mp3"

# Save visualization
python -m src.main analyze "song.mp3" --output "analysis.png"
```

### 3. Parse Existing Charts

```bash
# Parse and display chart information
python -m src.main parse-chart "path/to/notes.chart"
```

## 🤖 Training Your Own Model

### 1. Process Your Clone Hero Charts

```bash
# Process all charts in your Clone Hero directory
python -m src.main process-charts \
    "C:\Users\JaceM\AppData\Roaming\Clone Hero Songs" \
    "data/training_charts"

# Limit to first 100 charts for testing
python -m src.main process-charts \
    "C:\Users\JaceM\AppData\Roaming\Clone Hero Songs" \
    "data/training_charts" \
    --max-charts 100
```

### 2. Train the LLM Model

```bash
# Train the model
python -m src.main train \
    "data/training_charts/training_dataset.csv" \
    "data/models" \
    --epochs 10 \
    --batch-size 8 \
    --learning-rate 5e-5
```

### 3. Generate Charts with Your Trained Model

```bash
# Generate using trained model
python -m src.main generate-with-llm \
    "song.mp3" \
    "data/models" \
    "output" \
    --difficulty ExpertSingle
```

## 📝 Python API Usage

```python
from src import analyze_song, generate_chart_from_audio, ChartGenerationConfig

# Analyze a song
analysis = analyze_song("song.mp3")
print(f"Tempo: {analysis['beat_analysis'].tempo:.1f} BPM")

# Generate a chart
config = ChartGenerationConfig(difficulty="expert", genre="rock")
chart_data = generate_chart_from_audio("song.mp3", "output", config)
print(f"Generated {len(chart_data['notes']['ExpertSingle'])} expert notes")
```

## 🎯 Example Workflow

1. **Analyze your song** to understand its musical features
2. **Generate a basic chart** using the rule-based generator
3. **Process your existing charts** to create training data
4. **Train the LLM model** on your chart collection
5. **Generate improved charts** using the trained model

## 📁 Output Structure

Generated charts are saved in the following structure:
```
output_directory/
├── notes.chart          # Clone Hero chart file
└── song.ini            # Song metadata file
```

## 🔧 Configuration

You can customize chart generation by modifying the `ChartGenerationConfig`:

```python
config = ChartGenerationConfig(
    difficulty="expert",           # easy, medium, hard, expert
    genre="rock",                  # rock, metal, pop, etc.
    chart_style="technical",       # standard, technical, rhythm
    note_density_multiplier=1.0,   # Adjust note density
    chord_probability=0.3,         # Probability of chord notes
    open_note_probability=0.2,     # Probability of open notes
    star_power_probability=0.05    # Probability of star power notes
)
```

## 🐛 Troubleshooting

### Common Issues

1. **Audio file not found**: Ensure the file path is correct and the file exists
2. **Import errors**: Make sure you've installed all dependencies with `pip install -r requirements.txt`
3. **Memory issues**: Reduce batch size or process fewer charts at once
4. **CUDA errors**: The system will automatically fall back to CPU if GPU is not available

### Getting Help

- Check the full documentation in `README.md`
- Run `python -m src.main --help` for command-line help
- Look at examples in the `examples/` directory

## 🎉 Next Steps

- Try generating charts for different genres and difficulties
- Experiment with the training parameters
- Share your generated charts with the Clone Hero community
- Contribute to the project by reporting bugs or suggesting features

Happy charting! 🎸