# Clone Composer Analyzers

This directory contains step-by-step analyzers for all Clone Composer components. Each analyzer takes a folder path and filename as input, checks if output already exists, prompts for override if needed, and saves both `.pkl` and `.txt` files for review.

## Components Analyzed

1. **Demucs Analyzer** - Audio source separation using Demucs
2. **Audio Feature Extractor Analyzer** - Extracts chart-relevant features from audio
3. **Audio Feature Preprocessor Analyzer** - Preprocesses extracted audio features
4. **Chart Feature Extractor Analyzer** - Extracts features from Clone Hero chart files
5. **Chart Feature Preprocessor Analyzer** - Preprocesses extracted chart features

## Usage

### Individual Component Analysis

Each analyzer can be used independently:

```python
from utils.analyzers import (
    DemucsAnalyzer,
    AudioFeatureExtractorAnalyzer,
    AudioFeaturePreprocessorAnalyzer,
    ChartFeatureExtractorAnalyzer,
    ChartFeaturePreprocessorAnalyzer
)

# Demucs analysis
demucs_analyzer = DemucsAnalyzer(model_name="htdemucs")
success = demucs_analyzer.analyze(
    folder_path="output_folder",
    filename="demucs_results",
    input_file_path="path/to/audio.mp3"
)

# Audio feature extraction
audio_extractor = AudioFeatureExtractorAnalyzer(
    sample_rate=48000,
    hop_length=256,
    hop_seconds=256/48000
)
success = audio_extractor.analyze(
    folder_path="output_folder",
    filename="audio_features",
    input_file_path="path/to/audio.mp3"
)

# Audio feature preprocessing
audio_preprocessor = AudioFeaturePreprocessorAnalyzer(
    onset_threshold=0.5,
    min_onset_distance=0.1
)
success = audio_preprocessor.analyze(
    folder_path="output_folder",
    filename="audio_preprocessed",
    input_file_path="path/to/audio_features.pkl"
)

# Chart feature extraction
chart_extractor = ChartFeatureExtractorAnalyzer()
success = chart_extractor.analyze(
    folder_path="output_folder",
    filename="chart_features",
    input_file_path="path/to/chart.chart"
)

# Chart feature preprocessing
chart_preprocessor = ChartFeaturePreprocessorAnalyzer(difficulty="expert")
success = chart_preprocessor.analyze(
    folder_path="output_folder",
    filename="chart_preprocessed",
    input_file_path="path/to/chart.chart"
)
```

### Complete Pipeline Analysis

Use the main script to run the complete analysis pipeline:

```python
from utils.analyzers.run_analyzers import run_full_pipeline

success = run_full_pipeline(
    audio_file="path/to/audio.mp3",
    chart_file="path/to/chart.chart",
    output_folder="analysis_output",
    difficulty="expert"
)
```

### Command Line Usage

Run the main script directly:

```bash
cd utils/analyzers
python run_analyzers.py
```

Then modify the file paths in the script and uncomment the desired function calls.

## Output Files

Each analyzer creates two output files:

1. **`.pkl` file** - Contains the full analysis data in pickle format for programmatic access
2. **`.txt` file** - Contains a human-readable summary of the analysis results

### File Naming Convention

- `{filename}.pkl` - Pickle file with full data
- `{filename}.txt` - Text file with summary

## Analyzer Details

### DemucsAnalyzer

**Purpose**: Separates guitar and drum tracks from audio using Demucs

**Input**: Audio file (mp3, wav, etc.)
**Output**: Guitar and drum stem files + analysis results

**Parameters**:
- `model_name`: Demucs model to use (default: "htdemucs")

**Stems Extracted**:
- Guitar stem (from 'other' source)
- Drum stem (from 'drums' source)

### AudioFeatureExtractorAnalyzer

**Purpose**: Extracts chart-relevant features from audio

**Input**: Audio file
**Output**: Dictionary of extracted features

**Parameters**:
- `sample_rate`: Target sample rate (default: 48000)
- `hop_length`: Samples between frames (default: 256)
- `hop_seconds`: Time resolution (default: 256/48000)

**Features Extracted**:
- Timing features (onsets, beats, tempo)
- Pitch features (F0, chroma, harmonics)
- Duration features
- Structure features (MFCC, spectral, energy)

### AudioFeaturePreprocessorAnalyzer

**Purpose**: Preprocesses extracted audio features into onset-aligned format

**Input**: Audio features pickle file
**Output**: Preprocessed feature matrix

**Parameters**:
- `onset_threshold`: Onset detection threshold (default: 0.5)
- `min_onset_distance`: Minimum distance between onsets (default: 0.1)

### ChartFeatureExtractorAnalyzer

**Purpose**: Extracts features from Clone Hero chart files

**Input**: .chart file
**Output**: Structured chart data

**Features Extracted**:
- Song information (name, artist, album, etc.)
- Sync track events (BPM, time signatures)
- Notes for all difficulties (expert, hard, medium, easy)
- Star power events

### ChartFeaturePreprocessorAnalyzer

**Purpose**: Preprocesses chart features into onset-aligned format

**Input**: .chart file
**Output**: Preprocessed feature matrix

**Parameters**:
- `difficulty`: Difficulty level to process (default: "expert")

## Error Handling

All analyzers include comprehensive error handling:

- **File existence checks**: Warns if output files already exist
- **User prompts**: Asks for confirmation before overwriting
- **Exception handling**: Catches and reports errors gracefully
- **Progress reporting**: Shows current operation status

## Dependencies

The analyzers require the following dependencies (already included in the main project):

- `numpy`
- `librosa`
- `torch`
- `torchaudio`
- `demucs`
- `soundfile`
- `pandas`

## Example Output Structure

```
analysis_output/
├── demucs_analysis.pkl
├── demucs_analysis.txt
├── audio_features.pkl
├── audio_features.txt
├── audio_preprocessed.pkl
├── audio_preprocessed.txt
├── chart_features.pkl
├── chart_features.txt
├── chart_preprocessed.pkl
├── chart_preprocessed.txt
├── song_guitar_stem.wav
└── song_drums_stem.wav
```

## Troubleshooting

### Common Issues

1. **Import errors**: Make sure you're running from the project root directory
2. **File not found**: Check that input file paths are correct
3. **Permission errors**: Ensure write permissions for output directory
4. **Memory issues**: Large audio files may require more RAM

### Debug Mode

To enable debug output, modify the analyzer parameters or check the `.txt` output files for detailed information about the analysis process.
