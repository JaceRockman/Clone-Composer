# Clone Composer Pipeline - Generation & Training Flows

---

## 🎓 Training Pipeline

### Step 1: Guitar Isolation
**Input**: Song audio file (.wav, .mp3)
**Output**: Guitar stem audio
```python
guitar_audio = guitar_isolator.extract_guitar(song_audio)
```

### Step 2: Feature Extraction  
**Input**: Guitar stem audio
**Output**: Raw audio features
```python
raw_features = feature_extractor.extract_features(guitar_audio)
# Returns: {
#   'onset_times': [0.5, 1.0, 1.5, ...],
#   'onset_strength': [0.8, 0.9, 0.7, ...],
#   'f0': [440.0, 330.0, 550.0, ...],
#   'voiced_probs': [0.9, 0.8, 0.7, ...],
#   'chroma': np.array(12, time_steps),
#   'rms_energy': [0.8, 0.9, 0.7, ...],
#   'spectral_centroid': [2000, 3000, 2500, ...],
#   'duration': 180.5
# }
```

### Step 3: Feature Preprocessing
**Input**: Raw audio features
**Output**: Note features by onset start times with durations
```python
note_features = feature_preprocessor.process(raw_features)
# Returns: np.array([
#   [onset_strength, f0, voiced_prob, pitch_class, rms_energy, spectral_centroid],  # Time 0
#   [onset_strength, f0, voiced_prob, pitch_class, rms_energy, spectral_centroid],  # Time 1
#   # ... more onset times
# ])  # Shape: (num_onsets, 6)
```

### Step 4: Chart Parsing
**Input**: Clone Hero chart file
**Output**: Merged note events (notes on same tick become one)
```python
chart_events = chart_parser.parse_chart(chart_file)
merged_events = chart_parser.merge_events(chart_events)
# Returns: [
#   ChartEvent(position=192, track_code=TrackCode.NOTE, type_value=1, length=154),
#   ChartEvent(position=384, track_code=TrackCode.NOTE, type_value=2, length=0),
#   # ... more notes
# ]
```

### Step 5: Sequence Creation
**Input**: Preprocessed audio features + merged note events
**Output**: Aligned training sequences
```python
# Synchronization mechanism:
# - Audio features: onset times in seconds
# - Note events: tick positions converted to seconds
# - Align based on time proximity within tolerance

aligned_sequences = sequence_creator.create_sequences(
    note_features,      # Shape: (num_onsets, 6)
    merged_events,      # List of ChartEvent objects
    sync_tolerance=0.1  # seconds
)
# Returns: {
#   'audio_features': np.array(shape: (time_steps, 6)),
#   'note_targets': np.array(shape: (time_steps, 8)),  # [has_note, Blue, Green, Red, Yellow, Orange, Open, duration]
#   'sync_quality': 0.85  # 0.0-1.0 alignment quality
# }
```

### Step 6: Training
**Input**: Aligned training sequences
**Output**: Fine-tuned model
```python
model = trainer.train(aligned_sequences)
# Returns: Trained model ready for generation
```
---

## 🎵 Generation Pipeline


### Step 1-3: Same as Training
**Input**: Song audio file
**Output**: Note features by onset times
```python
guitar_audio = guitar_isolator.extract_guitar(song_audio)
raw_features = feature_extractor.extract_features(guitar_audio)
note_features = feature_preprocessor.process(raw_features)
```

### Step 4: Generation
**Input**: Note features by onset times
**Output**: Clone Hero chart
```python
chart_events = generator.generate(note_features)
# Returns: [
#   ChartEvent(position=192, track_code=TrackCode.NOTE, type_value=1, length=154),
#   ChartEvent(position=384, track_code=TrackCode.NOTE, type_value=2, length=0),
#   # ... more notes
# ]

chart_file = chart_writer.write_chart(chart_events)
```

---


## 🎯 Implementation Priorities

1. **Chart Parser Updates** - Parse to ChartEvent format, merge overlapping notes
2. **Feature Preprocessor** - Convert raw features to onset-aligned format  
3. **Sequence Creator Integration** - Use OnsetNoteSynchronizer in training
4. **Generator Development** - Model that outputs ChartEvent objects
5. **Training Pipeline** - End-to-end training with new data structures