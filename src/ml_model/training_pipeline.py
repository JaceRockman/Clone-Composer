"""
Training Data Pipeline

This module processes existing Clone Hero charts to create training data
for the machine learning model that generates new charts.
"""

import os
import json
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Any
from pathlib import Path
from tqdm import tqdm
import pickle
from ..chart_generator.chart_parser import ChartParser, parse_chart_file
from ..audio_analysis.audio_processor import AudioProcessor
from dataclasses import dataclass


@dataclass
class TrainingExample:
    """A single training example for the ML model."""
    chart_id: str
    song_name: str
    artist: str
    difficulty: str
    features: Dict[str, Any]
    note_sequence: List[Tuple[int, int, int]]  # (tick, fret, sustain)
    metadata: Dict[str, Any]


class TrainingDataPipeline:
    """Pipeline for processing Clone Hero charts into training data."""
    
    def __init__(self, clone_hero_path: str, output_path: str):
        self.clone_hero_path = Path(clone_hero_path)
        self.output_path = Path(output_path)
        self.chart_parser = ChartParser()
        self.audio_processor = AudioProcessor()
        
        # Create output directories
        self.output_path.mkdir(parents=True, exist_ok=True)
        (self.output_path / "processed_charts").mkdir(exist_ok=True)
        (self.output_path / "features").mkdir(exist_ok=True)
        (self.output_path / "metadata").mkdir(exist_ok=True)
    
    def process_all_charts(self, max_charts: Optional[int] = None) -> Dict[str, Any]:
        """Process all charts in the Clone Hero directory."""
        print(f"Scanning Clone Hero directory: {self.clone_hero_path}")
        
        # Find all chart files
        chart_files = self._find_chart_files()
        
        if max_charts:
            chart_files = chart_files[:max_charts]
        
        print(f"Found {len(chart_files)} charts to process")
        
        # Process each chart
        processed_charts = []
        failed_charts = []
        
        for chart_file in tqdm(chart_files, desc="Processing charts"):
            try:
                chart_data = self._process_single_chart(chart_file)
                if chart_data:
                    processed_charts.append(chart_data)
            except Exception as e:
                print(f"Failed to process {chart_file}: {e}")
                failed_charts.append(str(chart_file))
        
        # Save processing results
        self._save_processing_results(processed_charts, failed_charts)
        
        return {
            'processed': processed_charts,
            'failed': failed_charts,
            'total_processed': len(processed_charts),
            'total_failed': len(failed_charts)
        }
    
    def _find_chart_files(self) -> List[Path]:
        """Find all .chart files in the Clone Hero directory."""
        chart_files = []
        
        for root, dirs, files in os.walk(self.clone_hero_path):
            for file in files:
                if file == "notes.chart":
                    chart_path = Path(root) / file
                    chart_files.append(chart_path)
        
        return chart_files
    
    def _process_single_chart(self, chart_file: Path) -> Optional[Dict[str, Any]]:
        """Process a single chart file."""
        # Parse the chart
        chart_data = self.chart_parser.parse_file(str(chart_file))
        
        # Extract song directory and metadata
        song_dir = chart_file.parent
        song_name = song_dir.name
        
        # Look for audio file
        audio_file = self._find_audio_file(song_dir)
        
        # Extract features if audio is available
        audio_features = None
        if audio_file:
            try:
                audio_features = self.audio_processor.extract_features(str(audio_file))
            except Exception as e:
                print(f"Failed to extract audio features for {song_name}: {e}")
        
        # Create training examples for each difficulty
        training_examples = []
        
        for difficulty in ["EasySingle", "MediumSingle", "HardSingle", "ExpertSingle"]:
            if difficulty in chart_data['notes'] and chart_data['notes'][difficulty]:
                example = self._create_training_example(
                    chart_data, audio_features, difficulty, song_name
                )
                if example:
                    training_examples.append(example)
        
        if not training_examples:
            return None
        
        return {
            'song_name': song_name,
            'chart_data': chart_data,
            'audio_features': audio_features,
            'training_examples': training_examples,
            'chart_file': str(chart_file)
        }
    
    def _find_audio_file(self, song_dir: Path) -> Optional[Path]:
        """Find the audio file in a song directory."""
        audio_extensions = ['.ogg', '.mp3', '.wav', '.flac', '.opus']
        
        for ext in audio_extensions:
            for file in song_dir.glob(f"*{ext}"):
                return file
        
        return None
    
    def _create_training_example(self, chart_data: Dict[str, Any], 
                               audio_features: Optional[Any],
                               difficulty: str, song_name: str) -> Optional[TrainingExample]:
        """Create a training example from chart data."""
        notes = chart_data['notes'][difficulty]
        
        if not notes:
            return None
        
        # Extract note sequence
        note_sequence = [(note.tick, note.fret, note.sustain) for note in notes]
        
        # Create features dictionary
        features = self._extract_chart_features(chart_data, audio_features, difficulty)
        
        # Create metadata
        metadata = {
            'song_name': song_name,
            'artist': chart_data['metadata'].artist,
            'charter': chart_data['metadata'].charter,
            'genre': chart_data['metadata'].genre,
            'tempo': chart_data['metadata'].resolution,
            'difficulty': difficulty,
            'total_notes': len(notes)
        }
        
        return TrainingExample(
            chart_id=f"{song_name}_{difficulty}",
            song_name=song_name,
            artist=chart_data['metadata'].artist,
            difficulty=difficulty,
            features=features,
            note_sequence=note_sequence,
            metadata=metadata
        )
    
    def _extract_chart_features(self, chart_data: Dict[str, Any], 
                              audio_features: Optional[Any],
                              difficulty: str) -> Dict[str, Any]:
        """Extract features from chart data for ML training."""
        features = {}
        
        # Chart-based features
        notes = chart_data['notes'][difficulty]
        
        if notes:
            # Basic note statistics
            features['total_notes'] = len(notes)
            features['avg_sustain'] = np.mean([note.sustain for note in notes])
            features['max_sustain'] = np.max([note.sustain for note in notes])
            features['open_notes_ratio'] = sum(1 for note in notes if note.fret == 0) / len(notes)
            
            # Fret distribution
            fret_counts = {}
            for fret in range(6):  # 0-5
                fret_counts[f'fret_{fret}_count'] = sum(1 for note in notes if note.fret == fret)
            
            features.update(fret_counts)
            
            # Note spacing analysis
            if len(notes) > 1:
                sorted_notes = sorted(notes, key=lambda x: x.tick)
                spacings = [sorted_notes[i+1].tick - sorted_notes[i].tick 
                           for i in range(len(sorted_notes)-1)]
                features['avg_spacing'] = np.mean(spacings)
                features['min_spacing'] = np.min(spacings)
                features['max_spacing'] = np.max(spacings)
            else:
                features['avg_spacing'] = 0
                features['min_spacing'] = 0
                features['max_spacing'] = 0
            
            # Difficulty metrics
            difficulty_metrics = self.chart_parser.get_difficulty_metrics(difficulty)
            features.update(difficulty_metrics)
        
        # Audio-based features (if available)
        if audio_features:
            features['tempo'] = audio_features.tempo
            features['duration'] = audio_features.duration
            features['avg_spectral_centroid'] = np.mean(audio_features.spectral_centroid)
            features['avg_spectral_rolloff'] = np.mean(audio_features.spectral_rolloff)
            features['avg_zero_crossing_rate'] = np.mean(audio_features.zero_crossing_rate)
            
            # Chromagram statistics
            features['chroma_mean'] = np.mean(audio_features.chromagram)
            features['chroma_std'] = np.std(audio_features.chromagram)
            
            # MFCC statistics
            features['mfcc_mean'] = np.mean(audio_features.mfcc)
            features['mfcc_std'] = np.std(audio_features.mfcc)
        
        return features
    
    def _save_processing_results(self, processed_charts: List[Dict], 
                               failed_charts: List[str]):
        """Save processing results to files."""
        
        # Save processed charts
        with open(self.output_path / "processed_charts" / "charts.pkl", 'wb') as f:
            pickle.dump(processed_charts, f)
        
        # Save failed charts list
        with open(self.output_path / "failed_charts.json", 'w') as f:
            json.dump(failed_charts, f, indent=2)
        
        # Create summary statistics
        summary = self._create_summary_statistics(processed_charts)
        
        with open(self.output_path / "processing_summary.json", 'w') as f:
            json.dump(summary, f, indent=2)
        
        print(f"Processing complete!")
        print(f"Successfully processed: {len(processed_charts)} charts")
        print(f"Failed to process: {len(failed_charts)} charts")
        print(f"Results saved to: {self.output_path}")
    
    def _create_summary_statistics(self, processed_charts: List[Dict]) -> Dict[str, Any]:
        """Create summary statistics from processed charts."""
        total_examples = 0
        difficulty_counts = {'EasySingle': 0, 'MediumSingle': 0, 'HardSingle': 0, 'ExpertSingle': 0}
        genre_counts = {}
        artist_counts = {}
        
        for chart in processed_charts:
            for example in chart['training_examples']:
                total_examples += 1
                difficulty_counts[example.difficulty] += 1
                
                genre = example.metadata['genre']
                genre_counts[genre] = genre_counts.get(genre, 0) + 1
                
                artist = example.artist
                artist_counts[artist] = artist_counts.get(artist, 0) + 1
        
        return {
            'total_charts': len(processed_charts),
            'total_training_examples': total_examples,
            'difficulty_distribution': difficulty_counts,
            'genre_distribution': genre_counts,
            'top_artists': dict(sorted(artist_counts.items(), key=lambda x: x[1], reverse=True)[:20])
        }
    
    def create_training_dataset(self) -> pd.DataFrame:
        """Create a pandas DataFrame for ML training."""
        # Load processed charts
        with open(self.output_path / "processed_charts" / "charts.pkl", 'rb') as f:
            processed_charts = pickle.load(f)
        
        # Convert to DataFrame
        rows = []
        
        for chart in processed_charts:
            for example in chart['training_examples']:
                row = {
                    'chart_id': example.chart_id,
                    'song_name': example.song_name,
                    'artist': example.artist,
                    'difficulty': example.difficulty,
                    **example.features,
                    **example.metadata
                }
                rows.append(row)
        
        df = pd.DataFrame(rows)
        
        # Save DataFrame
        df.to_csv(self.output_path / "training_dataset.csv", index=False)
        df.to_pickle(self.output_path / "training_dataset.pkl")
        
        print(f"Training dataset created with {len(df)} examples")
        print(f"Dataset saved to: {self.output_path}")
        
        return df


def process_clone_hero_charts(clone_hero_path: str, output_path: str, 
                            max_charts: Optional[int] = None) -> pd.DataFrame:
    """Convenience function to process Clone Hero charts."""
    pipeline = TrainingDataPipeline(clone_hero_path, output_path)
    
    # Process charts
    results = pipeline.process_all_charts(max_charts)
    
    # Create training dataset
    dataset = pipeline.create_training_dataset()
    
    return dataset


if __name__ == "__main__":
    # Example usage
    clone_hero_path = r"C:\Users\JaceM\AppData\Roaming\Clone Hero Songs"
    output_path = "data/training_charts"
    
    # Process charts (limit to 100 for testing)
    dataset = process_clone_hero_charts(clone_hero_path, output_path, max_charts=100)
    
    print("Dataset shape:", dataset.shape)
    print("Columns:", dataset.columns.tolist())
    print("Sample data:")
    print(dataset.head())