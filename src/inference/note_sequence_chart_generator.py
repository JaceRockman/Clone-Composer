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
                if save_intermediates:
                    output_dir = audio_path_obj.parent
                    guitar_stem_path = self.separator.separate_audio(audio_path, output_dir)
                else:
                    with tempfile.TemporaryDirectory() as temp_dir:
                        guitar_stem_path = self.separator.separate_audio(audio_path, temp_dir)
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
            audio_features = self.feature_extractor.extract_features(guitar_stem_path)
            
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
                                          bpm: float = 120.0,
                                          sequence_length: int = 100) -> List[Tuple[int, int, int]]:
        """Generate notes from audio features using the model."""
        
        # Prepare audio features for model
        model_input = self._prepare_audio_features_for_model(audio_features, sequence_length)
        
        # Get duration
        duration = audio_features.get('duration', 60.0)
        time_steps = np.linspace(0, duration, sequence_length)
        
        # Generate notes using pure LLM predictions
        notes = self.model.generate_notes(
            audio_features=model_input,
            time_steps=time_steps,
            bpm=bpm,
            note_threshold=0.5,
            fret_threshold=0.3
        )
        
        return notes
    
    def _prepare_audio_features_for_model(self, 
                                        audio_features: Dict[str, np.ndarray],
                                        sequence_length: int) -> torch.Tensor:
        """Prepare audio features for model input."""
        
        # Get duration and frame count
        duration = audio_features.get('duration', 60.0)
        n_frames = audio_features.get('n_frames', len(audio_features.get('spectral_centroid', [])))
        
        if n_frames == 0:
            # Create zero features if no audio
            return torch.zeros(1, sequence_length, 512, device=self.device)
        
        # Create time grids
        original_times = np.linspace(0, duration, n_frames)
        target_times = np.linspace(0, duration, sequence_length)
        
        feature_arrays = []
        
        # Process 1D features
        for key in ['spectral_centroid', 'spectral_rolloff', 'spectral_bandwidth', 'zero_crossing_rate']:
            if key in audio_features:
                feat = audio_features[key]
                if feat.ndim == 1 and len(feat) > 0:
                    min_len = min(len(original_times), len(feat))
                    if min_len > 0:
                        times_to_use = original_times[:min_len]
                        feat_to_use = feat[:min_len]
                        interp_feat = np.interp(target_times, times_to_use, feat_to_use)
                        feature_arrays.append(interp_feat.reshape(-1, 1))
        
        # Process MFCC features (2D)
        if 'mfcc' in audio_features:
            mfcc = audio_features['mfcc']
            if mfcc.ndim == 2:
                min_len = min(len(original_times), mfcc.shape[1])
                if min_len > 0:
                    times_to_use = original_times[:min_len]
                    interp_mfcc = []
                    for i in range(mfcc.shape[0]):
                        mfcc_coeff = mfcc[i][:min_len]
                        interp_coeff = np.interp(target_times, times_to_use, mfcc_coeff)
                        interp_mfcc.append(interp_coeff)
                    feature_arrays.append(np.array(interp_mfcc).T)
        
        # Process Chroma features (2D)
        if 'chroma' in audio_features:
            chroma = audio_features['chroma']
            if chroma.ndim == 2:
                min_len = min(len(original_times), chroma.shape[1])
                if min_len > 0:
                    times_to_use = original_times[:min_len]
                    interp_chroma = []
                    for i in range(chroma.shape[0]):
                        chroma_coeff = chroma[i][:min_len]
                        interp_coeff = np.interp(target_times, times_to_use, chroma_coeff)
                        interp_chroma.append(interp_coeff)
                    feature_arrays.append(np.array(interp_chroma).T)
        
        # Process onset strength (1D)
        if 'onset_strength' in audio_features:
            onset = audio_features['onset_strength']
            if onset.ndim == 1:
                min_len = min(len(original_times), len(onset))
                if min_len > 0:
                    times_to_use = original_times[:min_len]
                    onset_to_use = onset[:min_len]
                    interp_onset = np.interp(target_times, times_to_use, onset_to_use)
                    feature_arrays.append(interp_onset.reshape(-1, 1))
        
        # Combine all features
        if feature_arrays:
            combined_features = np.concatenate(feature_arrays, axis=1)
            
            # Pad or truncate to target dimension (512)
            target_dim = 512
            current_dim = combined_features.shape[1]
            if current_dim < target_dim:
                padding = np.zeros((combined_features.shape[0], target_dim - current_dim))
                combined_features = np.concatenate([combined_features, padding], axis=1)
            elif current_dim > target_dim:
                combined_features = combined_features[:, :target_dim]
        else:
            combined_features = np.zeros((sequence_length, 512))
        
        # Convert to tensor and add batch dimension
        model_input = torch.FloatTensor(combined_features).unsqueeze(0).to(self.device)
        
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
            f.write('\\n'.join(chart_content))
        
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
