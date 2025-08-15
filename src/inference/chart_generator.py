"""
Chart generation pipeline for creating Clone Hero charts from audio files.
"""

import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import torch
import numpy as np
import pandas as pd

from ..audio_processing.demucs_separator import DemucsGuitarSeparator
from ..audio_processing.feature_extractor import AudioFeatureExtractor
from ..chart_processing.chart_parser import ChartFeatureExtractor
from ..model.chart_model import AudioToChartModel, create_model


class ChartGenerator:
    """Generate Clone Hero charts from audio files."""
    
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
        self.chart_feature_extractor = ChartFeatureExtractor()
        
        # Load model
        self.model = self._load_model()
        
    def _load_model(self) -> AudioToChartModel:
        """Load trained model from checkpoint."""
        if not self.model_path.exists():
            raise FileNotFoundError(f"Model checkpoint not found: {self.model_path}")
        
        print(f"Loading model from {self.model_path}")
        checkpoint = torch.load(self.model_path, map_location=self.device)
        
        # Create model with same architecture
        model = create_model()
        model.load_state_dict(checkpoint['model_state_dict'])
        model.to(self.device)
        model.eval()
        
        print(f"Model loaded successfully (epoch {checkpoint.get('epoch', 'unknown')})")
        return model
    
    def generate_chart(self, 
                      audio_path: Union[str, Path],
                      output_path: Optional[Union[str, Path]] = None,
                      difficulty: str = "expert",
                      song_metadata: Optional[Dict] = None) -> Path:
        """
        Generate a Clone Hero chart from an audio file.
        
        Args:
            audio_path: Path to input audio file
            output_path: Path for output chart file
            difficulty: Difficulty level for the chart
            song_metadata: Optional metadata for the chart
            
        Returns:
            Path to generated chart file
        """
        audio_path = Path(audio_path)
        
        if output_path is None:
            output_path = audio_path.parent / f"{audio_path.stem}_generated.chart"
        else:
            output_path = Path(output_path)
        
        print(f"Generating chart for: {audio_path}")
        
        # Step 1: Extract guitar stem (if using Demucs)
        if self.use_demucs:
            print("Separating guitar track...")
            with tempfile.TemporaryDirectory() as temp_dir:
                guitar_stem_path = self.separator.separate_audio(audio_path, temp_dir)
                
                # Step 2: Extract audio features from guitar stem
                print("Extracting audio features...")
                audio_features = self.feature_extractor.extract_all_features(guitar_stem_path)
        else:
            # Use original audio file directly
            print("Extracting audio features from original audio...")
            audio_features = self.feature_extractor.extract_all_features(audio_path)
        
        # Step 3: Convert audio features to model input format
        print("Preparing features for model...")
        model_input = self._prepare_model_input(audio_features)
        
        # Step 4: Generate chart features using the model
        print("Generating chart features...")
        chart_features = self._generate_chart_features(model_input)
        
        # Step 5: Convert chart features to Clone Hero format
        print("Converting to Clone Hero format...")
        chart_content = self._convert_to_chart_format(
            chart_features, audio_features, difficulty, song_metadata
        )
        
        # Step 6: Save chart file
        print(f"Saving chart to: {output_path}")
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(chart_content)
        
        print("Chart generation completed!")
        return output_path
    
    def _prepare_model_input(self, audio_features: Dict[str, np.ndarray]) -> torch.Tensor:
        """Prepare audio features for model input."""
        # Get time steps
        hop_length = 512
        sample_rate = audio_features.get('sample_rate', 22050)
        n_frames = audio_features.get('n_frames', 0)
        
        if n_frames > 0:
            time_steps = np.arange(n_frames) * hop_length / sample_rate
        else:
            # Fallback: use length of first feature array
            for key, value in audio_features.items():
                if isinstance(value, np.ndarray) and value.ndim >= 1:
                    time_steps = np.arange(len(value)) * hop_length / sample_rate
                    break
            else:
                time_steps = np.array([0.0])
        
        # Combine features similar to data processor
        feature_arrays = []
        
        # Spectral features (1D)
        for key in ['spectral_centroid', 'spectral_rolloff', 'spectral_bandwidth', 'zero_crossing_rate']:
            if key in audio_features:
                feat = audio_features[key]
                if feat.ndim == 1:
                    feature_arrays.append(feat.reshape(-1, 1))
        
        # MFCC features (2D)
        if 'mfcc' in audio_features:
            mfcc = audio_features['mfcc']
            if mfcc.ndim == 2:
                feature_arrays.append(mfcc.T)  # Transpose to (time, features)
        
        # Chroma features (2D)
        if 'chroma' in audio_features:
            chroma = audio_features['chroma']
            if chroma.ndim == 2:
                feature_arrays.append(chroma.T)
        
        # Spectral contrast (2D)
        if 'spectral_contrast' in audio_features:
            contrast = audio_features['spectral_contrast']
            if contrast.ndim == 2:
                feature_arrays.append(contrast.T)
        
        # Onset strength (1D)
        if 'onset_strength' in audio_features:
            onset = audio_features['onset_strength']
            if onset.ndim == 1:
                feature_arrays.append(onset.reshape(-1, 1))
        
        # Combine all features
        if feature_arrays:
            # Find minimum length to align all features
            min_length = min(arr.shape[0] for arr in feature_arrays)
            aligned_features = []
            
            for arr in feature_arrays:
                if arr.shape[0] > min_length:
                    arr = arr[:min_length]
                aligned_features.append(arr)
            
            combined_features = np.concatenate(aligned_features, axis=1)
            
            # Pad or truncate to target dimension (512)
            target_dim = 512
            if combined_features.shape[1] < target_dim:
                padding = np.zeros((combined_features.shape[0], target_dim - combined_features.shape[1]))
                combined_features = np.concatenate([combined_features, padding], axis=1)
            elif combined_features.shape[1] > target_dim:
                combined_features = combined_features[:, :target_dim]
        else:
            # Return zeros if no features found
            combined_features = np.zeros((len(time_steps), 512))
        
        # Convert to tensor and add batch dimension
        tensor_features = torch.FloatTensor(combined_features).unsqueeze(0)  # (1, seq_len, features)
        
        return tensor_features
    
    def _generate_chart_features(self, model_input: torch.Tensor) -> Dict[str, np.ndarray]:
        """Generate chart features using the trained model."""
        model_input = model_input.to(self.device)
        
        with torch.no_grad():
            generated = self.model.generate(model_input)
        
        # Convert tensors to numpy arrays
        chart_features = {}
        for key, value in generated.items():
            chart_features[key] = value.cpu().numpy().squeeze(0)  # Remove batch dimension
        
        return chart_features
    
    def _convert_to_chart_format(self, 
                                chart_features: Dict[str, np.ndarray],
                                audio_features: Dict[str, np.ndarray],
                                difficulty: str = "expert",
                                song_metadata: Optional[Dict] = None) -> str:
        """Convert chart features to Clone Hero .chart format."""
        # Get timing information
        duration = audio_features.get('duration', 120.0)  # Default 2 minutes
        time_window = 0.1  # Same as ChartFeatureExtractor
        time_steps = np.arange(0, duration, time_window)
        
        # Default song metadata
        if song_metadata is None:
            song_metadata = {}
        
        song_name = song_metadata.get('name', 'Generated Song')
        artist = song_metadata.get('artist', 'AI Generated')
        charter = song_metadata.get('charter', 'Clone Composer AI')
        
        # Start building chart content
        chart_lines = []
        
        # [Song] section
        chart_lines.extend([
            "[Song]",
            "{",
            f'  Name = "{song_name}"',
            f'  Artist = "{artist}"',
            f'  Charter = "{charter}"',
            "  Offset = 0",
            "  Resolution = 480",
            "  Player2 = bass",
            "  Difficulty = 0",
            "  PreviewStart = 0",
            "  PreviewEnd = 0",
            '  Genre = "rock"',
            '  MediaType = "cd"',
            "}"
        ])
        
        # [SyncTrack] section with basic BPM
        estimated_bpm = song_metadata.get('bpm', 120)
        bpm_microseconds = int(60000000 / estimated_bpm)
        
        chart_lines.extend([
            "[SyncTrack]",
            "{",
            "  0 = TS 4",
            f"  0 = B {bpm_microseconds}",
            "}"
        ])
        
        # [Events] section
        end_tick = int((duration * estimated_bpm * 480) / 60)  # Convert to ticks
        chart_lines.extend([
            "[Events]",
            "{",
            f'  {end_tick} = E "end"',
            "}"
        ])
        
        # Generate notes for the specified difficulty
        difficulty_section = self._get_difficulty_section_name(difficulty)
        notes = self._generate_notes_from_features(chart_features, time_steps, estimated_bpm)
        
        chart_lines.extend([
            f"[{difficulty_section}]",
            "{"
        ])
        
        # Add notes
        for tick, fret, duration in notes:
            chart_lines.append(f"  {tick} = N {fret} {duration}")
        
        chart_lines.append("}")
        
        return "\n".join(chart_lines)
    
    def _get_difficulty_section_name(self, difficulty: str) -> str:
        """Get the section name for a difficulty level."""
        difficulty_map = {
            'easy': 'EasySingle',
            'medium': 'MediumSingle',
            'hard': 'HardSingle',
            'expert': 'ExpertSingle'
        }
        return difficulty_map.get(difficulty.lower(), 'ExpertSingle')
    
    def _generate_notes_from_features(self, 
                                    chart_features: Dict[str, np.ndarray],
                                    time_steps: np.ndarray,
                                    bpm: float) -> List[Tuple[int, int, int]]:
        """Generate note events from chart features."""
        notes = []
        
        # Get features
        fret_distribution = chart_features.get('fret_distribution', np.zeros((len(time_steps), 6)))
        note_density = chart_features.get('note_density', np.zeros(len(time_steps)))
        chord_complexity = chart_features.get('chord_complexity', np.zeros(len(time_steps)))
        sustained_notes = chart_features.get('sustained_notes', np.zeros(len(time_steps)))
        
        # Parameters for note generation
        resolution = 480  # Ticks per quarter note
        density_threshold = 0.1  # Minimum density to place a note
        chord_threshold = 1.5  # Threshold for placing chords
        sustained_threshold = 0.3  # Threshold for sustained notes
        
        for i, time_sec in enumerate(time_steps):
            # Convert time to ticks
            tick = int((time_sec * bpm * resolution) / 60)
            
            # Check if we should place notes at this time
            current_density = note_density[i] if i < len(note_density) else 0
            current_complexity = chord_complexity[i] if i < len(chord_complexity) else 0
            current_sustained = sustained_notes[i] if i < len(sustained_notes) else 0
            
            if current_density > density_threshold:
                # Determine which frets to activate
                current_fret_dist = fret_distribution[i] if i < len(fret_distribution) else np.zeros(6)
                
                # Single note or chord?
                if current_complexity > chord_threshold:
                    # Place a chord - select top 2-3 frets
                    top_frets = np.argsort(current_fret_dist)[-3:]
                    selected_frets = [f for f in top_frets if current_fret_dist[f] > 0.2]
                else:
                    # Place single note - select highest probability fret
                    selected_frets = [np.argmax(current_fret_dist)]
                
                # Determine note duration
                if current_sustained > sustained_threshold:
                    # Sustained note - duration based on time window
                    duration = int(resolution * 0.5)  # Half beat
                else:
                    duration = 0  # Tap note
                
                # Add notes (map fret index 5 back to fret 7 for open string)
                for fret_idx in selected_frets:
                    if 0 <= fret_idx <= 4:  # Colored frets
                        notes.append((tick, fret_idx, duration))
                    elif fret_idx == 5:  # Open string (index 5 maps to fret 7)
                        notes.append((tick, 7, duration))
        
        # Sort notes by tick and remove duplicates
        notes = list(set(notes))
        notes.sort(key=lambda x: (x[0], x[1]))
        
        # Ensure minimum spacing between notes (avoid too dense patterns)
        filtered_notes = []
        last_tick = -1
        min_spacing = resolution // 8  # Minimum 32nd note spacing
        
        for tick, fret, duration in notes:
            if tick - last_tick >= min_spacing:
                filtered_notes.append((tick, fret, duration))
                last_tick = tick
        
        return filtered_notes
    
    def generate_batch(self, 
                      audio_paths: List[Union[str, Path]],
                      output_dir: Union[str, Path],
                      difficulty: str = "expert") -> List[Path]:
        """
        Generate charts for multiple audio files.
        
        Args:
            audio_paths: List of audio file paths
            output_dir: Directory to save generated charts
            difficulty: Difficulty level
            
        Returns:
            List of generated chart file paths
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        generated_charts = []
        
        for audio_path in audio_paths:
            audio_path = Path(audio_path)
            output_path = output_dir / f"{audio_path.stem}_generated.chart"
            
            try:
                chart_path = self.generate_chart(
                    audio_path=audio_path,
                    output_path=output_path,
                    difficulty=difficulty
                )
                generated_charts.append(chart_path)
                
            except Exception as e:
                print(f"Error generating chart for {audio_path}: {e}")
                generated_charts.append(None)
        
        return generated_charts


def generate_chart_from_audio(audio_path: Union[str, Path],
                            model_path: Union[str, Path],
                            output_path: Optional[Union[str, Path]] = None,
                            difficulty: str = "expert",
                            use_demucs: bool = True,
                            song_metadata: Optional[Dict] = None) -> Path:
    """
    Generate a Clone Hero chart from an audio file.
    
    Args:
        audio_path: Path to input audio file
        model_path: Path to trained model checkpoint
        output_path: Path for output chart file
        difficulty: Difficulty level
        use_demucs: Whether to use Demucs for source separation
        song_metadata: Optional metadata for the chart
        
    Returns:
        Path to generated chart file
    """
    generator = ChartGenerator(model_path=model_path, use_demucs=use_demucs)
    
    return generator.generate_chart(
        audio_path=audio_path,
        output_path=output_path,
        difficulty=difficulty,
        song_metadata=song_metadata
    )


if __name__ == "__main__":
    import sys
    import argparse
    
    parser = argparse.ArgumentParser(description="Generate Clone Hero chart from audio")
    parser.add_argument("audio_path", help="Path to input audio file")
    parser.add_argument("model_path", help="Path to trained model checkpoint")
    parser.add_argument("--output", help="Output chart file path")
    parser.add_argument("--difficulty", default="expert", 
                       choices=["easy", "medium", "hard", "expert"],
                       help="Chart difficulty level")
    parser.add_argument("--no-demucs", action="store_true",
                       help="Skip Demucs source separation")
    parser.add_argument("--song-name", help="Song name for metadata")
    parser.add_argument("--artist", help="Artist name for metadata")
    parser.add_argument("--bpm", type=float, help="Song BPM for metadata")
    
    args = parser.parse_args()
    
    # Prepare metadata
    song_metadata = {}
    if args.song_name:
        song_metadata['name'] = args.song_name
    if args.artist:
        song_metadata['artist'] = args.artist
    if args.bpm:
        song_metadata['bpm'] = args.bpm
    
    try:
        chart_path = generate_chart_from_audio(
            audio_path=args.audio_path,
            model_path=args.model_path,
            output_path=args.output,
            difficulty=args.difficulty,
            use_demucs=not args.no_demucs,
            song_metadata=song_metadata if song_metadata else None
        )
        
        print(f"Chart generated successfully: {chart_path}")
        
    except Exception as e:
        print(f"Chart generation failed: {e}")
        sys.exit(1)
