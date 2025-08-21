# Clone Composer Pipeline - Generation & Training Flows

---

## 🎓 Training Pipeline

### Step 1: Guitar Isolation
**Input**: Song audio file (.wav, .mp3)
**Output**: Guitar stem audio
```python
from src.processing.audio.demucs_separator import DemucsSeparator

separator = DemucsSeparator()
guitar_audio = separator.isolate_guitar_stem(song_audio_path)
# Returns: Guitar stem saved as *_guitar_stem.wav
```

### Step 2: Audio Feature Extraction  
**Input**: Guitar stem audio
**Output**: Raw audio features
```python
from src.processing.audio.feature_extractor import AudioFeatureExtractor

extractor = AudioFeatureExtractor()
raw_features = extractor.extract_all_features(guitar_audio_path)
# Returns: {
#   'onset_times': np.array([0.5, 1.0, 1.5, ...]),
#   'onset_frames': np.array([22050, 44100, 66150, ...]),
#   'onset_strength': np.array([0.8, 0.9, 0.7, ...]),
#   'f0': np.array([440.0, 330.0, 550.0, ...]),
#   'chroma': np.array(shape: (12, time_steps)),
#   'mfcc': np.array(shape: (13, time_steps)),
#   'rms_energy': np.array([0.8, 0.9, 0.7, ...]),
#   'voiced_probabilities': np.array([0.9, 0.8, 0.7, ...]),
#   'duration': 180.5,
#   'sample_rate': 44100
# }
```

### Step 3: Audio Feature Preprocessing
**Input**: Raw audio features
**Output**: Onset-aligned feature matrix
```python
from src.processing.audio.feature_preprocessor import FeaturePreprocessor

preprocessor = FeaturePreprocessor()
processed_features = preprocessor.preprocess_features(raw_features)
# Returns: {
#   'feature_matrix': np.array(shape: (num_onsets, 28)),
#     # Columns: [onset_time, f0, duration, chroma_0-11, mfcc_0-12]
#   'metadata': {
#     'n_onsets': 150,
#     'feature_names': ['onset_time', 'f0', 'duration', 'chroma_0', ...],
#     'duration_method': 'rms_energy',
#     'pitch_method': 'f0'
#   }
# }
```

### Step 4: Chart Feature Extraction
**Input**: Clone Hero chart file
**Output**: Structured chart data
```python
from src.processing.charts.chart_parser import ChartFeatureExtractor
# Returns:
#   ChartFile(
#     song_info=song_info,
#     sync_track=sync_track,
#     expert_single=expert_single,
#     hard_single=hard_single,
#     medium_single=medium_single,
#     easy_single=easy_single
# )
```

### Step 5: Chart Feature Preprocessing
**Input**: Structured chart data
**Output**: Note-based feature matrix
```python
from src.processing.charts.chart_feature_preprocessor import ChartFeaturePreprocessor

chart_preprocessor = ChartFeaturePreprocessor(difficulty='expert')
chart_features = chart_preprocessor.preprocess_features(chart_file)
# Returns: {
#   'feature_matrix': np.array(shape: (num_onsets, 17)),
#     # Columns: [onset_time, note_0-7, duration_0-7]
#     # note_0-7: Binary array indicating which note types are present
#     # duration_0-7: Array of duration values in seconds (0.0=no duration, >0.0=duration in seconds)
#   'metadata': {
#     'n_onsets': 150,
#     'difficulty': 'expert',
#     'feature_names': ['onset_time', 'note_0', 'note_1', ..., 'duration_0', 'duration_1', ...],
#     'note_value_mapping': {0: 'Green', 1: 'Red', ...}
#   }
# }
```

### Step 6: Sequence Creation
**Input**: Audio feature matrix + Chart feature matrix
**Output**: Aligned training sequences
```python
# This step aligns audio onset features with chart note features
# Audio features: onset-based (28 features per onset)
# Chart features: onset-based (17 features per onset: [onset_time, note_0-7, duration_0-7])
# Alignment: Map onset times to corresponding note times

training_data = process_training_data(data_dir)
# Returns: DataLoader with aligned (audio_features, chart_targets) pairs
```

### Step 7: Training
**Input**: Aligned training sequences
**Output**: Fine-tuned model
```python
from src.training.train_model import train_model

model = train_model(
    training_data,
    model_config={
        'input_size': 28,  # Audio features
        'output_size': 17,  # Chart features: [onset_time, note_0-7, duration_0-7]
        'hidden_size': 128,
        'num_layers': 3
    }
)
# Returns: Trained model saved to src/models/checkpoints/
```

---

## 🎵 Generation Pipeline

### Step 1-3: Same as Training
**Input**: Song audio file
**Output**: Audio feature matrix
```python
# Same guitar isolation, feature extraction, and preprocessing steps
# as in training pipeline Steps 1-3
```

### Step 4: Chart Generation
**Input**: Audio feature matrix
**Output**: Clone Hero chart file
```python
from src.generation.note_sequence_chart_generator import NoteSequenceChartGenerator

generator = NoteSequenceChartGenerator(trained_model)
chart_events = generator.generate_chart(audio_features)
# Returns: ChartFile object with:
#   - song_info: ChartSongInfo
#   - sync_track: ChartSyncTrackSection  
#   - expert_single: ChartNotesSection
#   - hard_single: ChartNotesSection
#   - medium_single: ChartNotesSection
#   - easy_single: ChartNotesSection

# Write to .chart file
chart_file.write_to_file(output_path)
```

---

## 🎯 Current Implementation Status

### ✅ Completed Components
1. **Audio Processing Pipeline**
   - Demucs guitar isolation (`src/processing/audio/demucs_separator.py`)
   - Audio feature extraction (`src/processing/audio/feature_extractor.py`)
   - Feature preprocessing (`src/processing/audio/feature_preprocessor.py`)

2. **Chart Processing Pipeline**
   - Chart parsing (`src/processing/charts/chart_feature_extractor.py`)
   - Chart data structures (`src/processing/charts/chart_data_structures.py`)
   - Chart feature extraction (`ChartFeatureExtractor` class)
   - Chart feature preprocessing (`src/processing/charts/chart_feature_preprocessor.py`)

3. **Training Infrastructure**
   - Training data preparation (`src/training/prepare_training_data.py`)
   - Model training (`src/training/train_model.py`)
   - Model export (`src/training/export_model.py`)

4. **Generation Infrastructure**
   - Chart generation (`src/generation/note_sequence_chart_generator.py`)

### 🔄 In Progress
1. **Data Alignment**: Fine-tuning the alignment between audio onset features and chart time-window features
2. **Model Architecture**: Optimizing the neural network architecture for the specific feature dimensions
3. **Training Pipeline**: End-to-end training with the current data structures

### 📋 Next Steps
1. **Sequence Synchronization**: Implement robust time-based alignment between audio onset features and chart note features
2. **Model Validation**: Test the complete pipeline with real training data
3. **Performance Optimization**: Optimize feature extraction and preprocessing for speed
4. **Training Pipeline Integration**: Integrate the new chart feature preprocessor into the training pipeline