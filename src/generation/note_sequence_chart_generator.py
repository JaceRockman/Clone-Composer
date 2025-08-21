"""
Chart generation pipeline using note sequence model.
"""

import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union
import re

import torch
import numpy as np

from ..audio_processing.demucs_separator import DemucsGuitarSeparator
from ..audio_processing.feature_extractor import AudioFeatureExtractor
from ..model.note_sequence_model import AudioToNoteSequenceModel, create_note_sequence_model


class NoteSequenceChartGenerator:
    """Generate Clone Hero charts using note sequence model."""
    
    def __init__(self, 
                 model_path: Union[str, Path],
                 device: Optional[torch.device] = None,
                 use_demucs: bool = True):
        """
        Initialize chart generator.
        
        Args:
            model_path: Path to trained model checkpoint
            device: Device to run inference on
            use_demucs: Whether to use Demucs for source separation
        """
        self.model_path = Path(model_path)
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.use_demucs = use_demucs
        
        # Initialize components
        if self.use_demucs:
            self.separator = DemucsGuitarSeparator()
        
        self.feature_extractor = AudioFeatureExtractor()
        
        # Load model
        self.model = self._load_model()
        
    def _load_model(self) -> AudioToNoteSequenceModel:
        """Load trained model from checkpoint."""
        if not self.model_path.exists():
            raise FileNotFoundError(f"Model checkpoint not found: {self.model_path}")
        
        print(f"Loading model from: {self.model_path}")
        checkpoint = torch.load(self.model_path, map_location=self.device)
        
        # Get model config
        if 'model_config' in checkpoint:
            model_config = checkpoint['model_config']
        else:
            # Default config if not found
            model_config = {
                'audio_input_dim': 512,
                'hidden_dim': 256,
                'num_layers': 6,
                'num_heads': 8,
                'dropout': 0.1
            }
            print("Warning: Model config not found in checkpoint, using defaults")
        
        # Create model
        model = create_note_sequence_model(
            audio_input_dim=model_config['audio_input_dim'],
            hidden_dim=model_config['hidden_dim'],
            num_layers=model_config.get('num_layers', 6),
            num_heads=model_config['num_heads'],
            dropout=model_config['dropout']
        )
        
        # Load state dict
        model.load_state_dict(checkpoint['model_state_dict'])
        model.to(self.device)
        model.eval()
        
        print(f"Model loaded successfully on {self.device}")
        return model
    
    def generate_chart_from_audio(self,
                                audio_path: Union[str, Path],
                                output_path: Optional[Union[str, Path]] = None,
                                difficulty: str = "expert",
                                bpm: float = 120.0,
                                song_metadata: Optional[Dict[str, str]] = None,
                                save_intermediates: bool = False) -> Path:
        """
        Generate a Clone Hero chart from an audio file.
        
        Args:
            audio_path: Path to input audio file
            output_path: Path for output chart file
            difficulty: Difficulty level
            bpm: Beats per minute
            song_metadata: Song metadata dict
            save_intermediates: Whether to save intermediate files
            
        Returns:
            Path to generated chart file
        """
        audio_path = Path(audio_path)
        
        if output_path is None:
            output_path = audio_path.parent / f"{audio_path.stem}_generated.chart"
        else:
            output_path = Path(output_path)
        
        print(f"Generating chart for: {audio_path.name}")
        
        # Step 1: Extract guitar stem (if using Demucs)
        audio_path_obj = Path(audio_path)
        if self.use_demucs:
            expected_stem_path = audio_path_obj.parent / f"{audio_path_obj.stem}_guitar_stem.wav"
            if expected_stem_path.exists():
                print(f"Using existing guitar stem: {expected_stem_path}")
                guitar_stem_path = expected_stem_path
            else:
                print("Separating guitar track...")
                # Always save to the same directory as the original audio for consistency
                output_dir = audio_path_obj.parent
                guitar_stem_path = self.separator.separate_audio(audio_path, output_dir)
        else:
            guitar_stem_path = audio_path
        
        # Step 2: Extract audio features
        expected_features_path = audio_path_obj.parent / f"{audio_path_obj.stem}_guitar_stem_features.pkl"
        if not self.use_demucs:
            expected_features_path = audio_path_obj.parent / f"{audio_path_obj.stem}_audio_features.pkl"
            
        if expected_features_path.exists():
            print(f"Using existing audio features: {expected_features_path}")
            import pickle
            with open(expected_features_path, 'rb') as f:
                audio_features = pickle.load(f)
        else:
            print("Extracting audio features...")
            audio_features = self.feature_extractor.extract_all_features(guitar_stem_path)
            
            if save_intermediates:
                import pickle
                with open(expected_features_path, 'wb') as f:
                    pickle.dump(audio_features, f)
                print(f"Saved audio features: {expected_features_path}")
        
        # Step 3: Generate notes using model
        print("Generating notes...")
        notes = self._generate_notes_from_audio_features(audio_features, bpm)
        
        print(f"Generated {len(notes)} notes")
        
        # Step 4: Create chart file
        print("Creating chart file...")
        self._create_chart_file(
            notes=notes,
            output_path=output_path,
            difficulty=difficulty,
            bpm=bpm,
            song_metadata=song_metadata or {}
        )
        
        return output_path
    
    def _generate_notes_from_audio_features(self, 
                                          audio_features: Dict[str, np.ndarray],
                                          bpm: float = 120.0) -> List[Tuple[int, int, int]]:
        """
        Generate note events from audio features using model predictions.
        
        Args:
            audio_features: Audio features dictionary
            bpm: Beats per minute for tick conversion
            
        Returns:
            List of (tick_position, fret, duration) tuples
        """
        # Prepare audio features for model
        model_input = self._prepare_audio_features_for_model(audio_features)
        
        # Get model predictions
        with torch.no_grad():
            predictions = self.model(model_input)
        
        # Convert predictions to note events
        notes = self._predictions_to_notes(
            predictions, audio_features, bpm,
            note_threshold=0.5,
            fret_threshold=0.3
        )
        
        return notes
    
    def _predictions_to_notes(self, predictions: Dict[str, torch.Tensor], 
                            audio_features: Dict[str, np.ndarray],
                            bpm: float = 120.0,
                            note_threshold: float = 0.5,
                            fret_threshold: float = 0.3) -> List[Tuple[int, int, int]]:
        """
        Convert model predictions to note events.
        
        Args:
            predictions: Model predictions dictionary
            audio_features: Audio features dictionary
            bpm: Beats per minute for tick conversion
            note_threshold: Threshold for note detection
            fret_threshold: Threshold for fret detection
            
        Returns:
            List of (tick_position, fret, duration) tuples
        """
        notes = []
        
        # Get onset times from audio features
        onset_times = audio_features.get('chart_features', {}).get('onset_times', [])
        if not onset_times:
            return notes
        
        # Get predictions
        has_note = predictions['has_note'].squeeze(0).cpu().numpy()  # (seq_len,)
        fret_selection = predictions['fret_selection'].squeeze(0).cpu().numpy()  # (seq_len, 6)
        duration = predictions['duration'].squeeze(0).cpu().numpy()  # (seq_len,)
        
        # Convert onset times to ticks
        ticks_per_beat = 192  # Standard Clone Hero resolution
        
        for i, onset_time in enumerate(onset_times):
            if i >= len(has_note):
                break
                
            # Check if there's a note at this onset
            if has_note[i] > note_threshold:
                # Find which fret is selected
                fret_probs = fret_selection[i]
                selected_fret = np.argmax(fret_probs)
                
                # Only create note if fret probability is above threshold
                if fret_probs[selected_fret] > fret_threshold:
                    # Convert time to ticks
                    beats = onset_time * bpm / 60.0
                    tick_position = int(beats * ticks_per_beat)
                    
                    # Get note duration
                    note_duration = duration[i] * 2.0  # Scale from 0-1 to 0-2 seconds
                    duration_beats = note_duration * bpm / 60.0
                    duration_ticks = int(duration_beats * ticks_per_beat)
                    
                    # Map fret selection to actual fret values
                    if selected_fret == 5:  # Open string
                        fret_value = 7
                    else:
                        fret_value = selected_fret
                    
                    notes.append((tick_position, fret_value, duration_ticks))
        
        return notes
    
    def _prepare_audio_features_for_model(self, 
                                        audio_features: Dict[str, np.ndarray]) -> torch.Tensor:
        """Prepare audio features for model input using onset-based features."""
        
        # Use the feature preprocessor to create the feature matrix
        from src.processing.audio.feature_preprocessor import FeaturePreprocessor
        
        preprocessor = FeaturePreprocessor()
        processed = preprocessor.preprocess_features(audio_features)
        
        feature_matrix = processed['feature_matrix']
        
        # Convert to tensor and add batch dimension
        model_input = torch.FloatTensor(feature_matrix).unsqueeze(0).to(self.device)
        
        return model_input
    
    def _create_chart_file(self,
                          notes: List[Tuple[int, int, int]],
                          output_path: Path,
                          difficulty: str = "expert",
                          bpm: float = 120.0,
                          song_metadata: Dict[str, str] = None) -> None:
        """Create Clone Hero chart file."""
        
        if song_metadata is None:
            song_metadata = {}
        
        # Chart header
        chart_content = ["[Song]", "{"]
        
        # Add metadata
        chart_content.append(f'  Name = "{song_metadata.get("name", "Generated Song")}"')
        chart_content.append(f'  Artist = "{song_metadata.get("artist", "Unknown Artist")}"')
        chart_content.append(f'  Charter = "{song_metadata.get("charter", "Clone Composer AI")}"')
        chart_content.append(f'  Genre = "{song_metadata.get("genre", "Rock")}"')
        chart_content.append(f'  Year = ", {song_metadata.get("year", "2024")}"')
        chart_content.append('  Resolution = 192')
        chart_content.append('  Player2 = bass')
        chart_content.append('  Difficulty = 0')
        chart_content.append('  PreviewStart = 0')
        chart_content.append('  PreviewEnd = 0')
        chart_content.append('  Genre = "rock"')
        chart_content.append('}')
        chart_content.append('')
        
        # Sync track (BPM)
        chart_content.extend([
            '[SyncTrack]',
            '{',
            '  0 = TS 4',
            f'  0 = B {int(bpm * 1000)}',  # BPM in micro-beats
            '}',
            ''
        ])
        
        # Events track
        chart_content.extend([
            '[Events]',
            '{',
            '}',
            ''
        ])
        
        # Difficulty section
        difficulty_map = {
            'easy': 'EasySingle',
            'medium': 'MediumSingle', 
            'hard': 'HardSingle',
            'expert': 'ExpertSingle'
        }
        
        section_name = difficulty_map.get(difficulty, 'ExpertSingle')
        chart_content.extend([
            f'[{section_name}]',
            '{'
        ])
        
        # Sort notes by tick
        notes_sorted = sorted(notes, key=lambda x: x[0])
        
        # Add notes
        for tick, fret, duration in notes_sorted:
            # Note format: tick = N fret duration
            chart_content.append(f'  {tick} = N {fret} {duration}')
        
        chart_content.extend(['}', ''])
        
        # Write chart file
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write('\n'.join(chart_content))
        
        print(f"Chart saved: {output_path}")
    
    def generate_batch(self,
                      audio_paths: List[Path],
                      output_dir: Path,
                      difficulty: str = "expert",
                      bpm: float = 120.0) -> List[Optional[Path]]:
        """
        Generate charts for multiple audio files.
        
        Args:
            audio_paths: List of audio file paths
            output_dir: Output directory for charts
            difficulty: Difficulty level
            bpm: Beats per minute
            
        Returns:
            List of generated chart paths (None for failed files)
        """
        generated_charts = []
        
        for i, audio_path in enumerate(audio_paths):
            try:
                print(f"\\nProcessing {i+1}/{len(audio_paths)}: {audio_path.name}")
                
                # Auto-detect song metadata from filename
                song_metadata = {
                    'name': audio_path.stem,
                    'artist': 'Unknown Artist',
                    'charter': 'Clone Composer AI'
                }
                
                # Generate output path
                output_path = output_dir / f"{audio_path.stem}_generated.chart"
                
                # Generate chart
                chart_path = self.generate_chart_from_audio(
                    audio_path=audio_path,
                    output_path=output_path,
                    difficulty=difficulty,
                    bpm=bpm,
                    song_metadata=song_metadata
                )
                
                generated_charts.append(chart_path)
                print(f"✓ Generated: {chart_path}")
                
            except Exception as e:
                print(f"✗ Failed to process {audio_path}: {e}")
                generated_charts.append(None)
        
        return generated_charts


# Convenience function for backward compatibility
def generate_chart_from_audio(audio_path: Union[str, Path],
                            model_path: Union[str, Path],
                            output_path: Optional[Union[str, Path]] = None,
                            difficulty: str = "expert",
                            use_demucs: bool = True,
                            song_metadata: Optional[Dict[str, str]] = None,
                            save_intermediates: bool = False) -> Path:
    """
    Generate a Clone Hero chart from an audio file.
    
    Args:
        audio_path: Path to input audio file
        model_path: Path to trained model checkpoint
        output_path: Path for output chart file
        difficulty: Difficulty level
        use_demucs: Whether to use Demucs for source separation
        song_metadata: Song metadata dict
        save_intermediates: Whether to save intermediate files
        
    Returns:
        Path to generated chart file
    """
    generator = NoteSequenceChartGenerator(
        model_path=model_path,
        use_demucs=use_demucs
    )
    
    return generator.generate_chart_from_audio(
        audio_path=audio_path,
        output_path=output_path,
        difficulty=difficulty,
        song_metadata=song_metadata,
        save_intermediates=save_intermediates
    )
