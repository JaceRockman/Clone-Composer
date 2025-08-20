"""
Audio source separation using Demucs to extract guitar stems.
"""

import os
import subprocess
import tempfile
from pathlib import Path
from typing import Optional, Union

import torch
import torchaudio
from demucs.pretrained import get_model
from demucs.apply import apply_model
import numpy as np


class DemucsGuitarSeparator:
    """Separates guitar tracks from audio using Demucs."""
    
    def __init__(self, model_name: str = "htdemucs"):
        """
        Initialize the Demucs separator.
        
        Args:
            model_name: Name of the Demucs model to use
        """
        self.model_name = model_name
        self.model = None
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
    def load_model(self):
        """Load the Demucs model."""
        if self.model is None:
            print(f"Loading Demucs model: {self.model_name}")
            self.model = get_model(self.model_name)
            self.model.to(self.device)
            self.model.eval()
    
    def separate_audio(self, audio_path: Union[str, Path], output_dir: Optional[Union[str, Path]] = None) -> Path:
        """
        Separate audio into stems and return path to guitar stem.
        
        Args:
            audio_path: Path to input audio file
            output_dir: Directory to save separated stems (defaults to same as input)
            
        Returns:
            Path to the separated guitar stem
        """
        audio_path = Path(audio_path)
        if output_dir is None:
            output_dir = audio_path.parent
        else:
            output_dir = Path(output_dir)
        
        # Load model if not already loaded
        self.load_model()
        
        # Load audio with fallback for problematic OPUS files
        print(f"Loading audio: {audio_path}")
        try:
            waveform, sample_rate = torchaudio.load(str(audio_path))
        except Exception as e:
            if "malformed" in str(e) and str(audio_path).endswith('.opus'):
                print(f"Trying alternative loader for OPUS file...")
                # Use librosa as fallback for problematic OPUS files
                import librosa
                audio_data, sr = librosa.load(str(audio_path), sr=None, mono=False)
                
                # Convert to torch tensor format
                if audio_data.ndim == 1:
                    waveform = torch.FloatTensor(audio_data).unsqueeze(0)
                else:
                    waveform = torch.FloatTensor(audio_data)
                sample_rate = sr
                print(f"Successfully loaded with librosa: {sample_rate}Hz")
            else:
                raise e
        
        # Convert to the expected format (stereo, float32)
        if waveform.shape[0] == 1:  # mono to stereo
            waveform = waveform.repeat(2, 1)
        elif waveform.shape[0] > 2:  # multi-channel to stereo
            waveform = waveform[:2]
            
        # Resample if necessary (Demucs expects 44.1kHz)
        if sample_rate != 44100:
            resampler = torchaudio.transforms.Resample(sample_rate, 44100)
            waveform = resampler(waveform)
            sample_rate = 44100
        
        # Move to device
        waveform = waveform.to(self.device)
        
        # Apply model
        print("Separating audio sources...")
        with torch.no_grad():
            sources = apply_model(self.model, waveform.unsqueeze(0), device=self.device)[0]
        
        # Get source names (typically: drums, bass, other, vocals)
        source_names = self.model.sources
        
        # Find the 'other' source (which contains guitar)
        guitar_idx = None
        for i, name in enumerate(source_names):
            if name == 'other':
                guitar_idx = i
                break
        
        if guitar_idx is None:
            raise ValueError("Could not find 'other' source in separated audio")
        
        # Extract guitar stem
        guitar_stem = sources[guitar_idx].cpu()
        
        # Save guitar stem
        stem_filename = f"{audio_path.stem}_guitar_stem.wav"
        guitar_path = output_dir / stem_filename
        
        print(f"Saving guitar stem: {guitar_path}")
        torchaudio.save(str(guitar_path), guitar_stem, sample_rate)
        
        return guitar_path
    
    def separate_batch(self, audio_paths: list, output_dir: Optional[Union[str, Path]] = None) -> list:
        """
        Separate multiple audio files.
        
        Args:
            audio_paths: List of paths to audio files
            output_dir: Directory to save all separated stems
            
        Returns:
            List of paths to guitar stems
        """
        guitar_paths = []
        
        for audio_path in audio_paths:
            try:
                guitar_path = self.separate_audio(audio_path, output_dir)
                guitar_paths.append(guitar_path)
            except Exception as e:
                print(f"Error processing {audio_path}: {e}")
                guitar_paths.append(None)
        
        return guitar_paths


def isolate_guitar_stem(data_dir: Union[str, Path]) -> None:
    """
    Process all MP3 files in training data directory to extract guitar stems.
    
    Args:
        data_dir: Path to training data directory containing subdirectories with audio files
    """
    data_dir = Path(data_dir)
    separator = DemucsGuitarSeparator()
    
    # Find all audio files (mp3, opus, wav, etc.) but exclude guitar stems
    audio_extensions = ['*.mp3', '*.opus', '*.wav', '*.flac', '*.m4a', '*.ogg']
    audio_files = []
    for ext in audio_extensions:
        for file_path in data_dir.rglob(ext):
            # Skip guitar stem files
            if not file_path.name.endswith('_guitar_stem.wav'):
                audio_files.append(file_path)
    
    mp3_files = audio_files  # Keep variable name for compatibility
    
    if not mp3_files:
        print(f"No audio files found in {data_dir}")
        return
    
    print(f"Found {len(mp3_files)} audio files to process")
    
    for mp3_file in mp3_files:
        print(f"\nProcessing: {mp3_file}")
        
        # Check if guitar stem already exists and delete it to force regeneration
        stem_path = mp3_file.parent / f"{mp3_file.stem}_guitar_stem.wav"
        if stem_path.exists():
            print(f"Deleting existing guitar stem: {stem_path}")
            stem_path.unlink()
        
        try:
            guitar_path = separator.separate_audio(mp3_file)
            print(f"Successfully created: {guitar_path}")
        except Exception as e:
            print(f"Error processing {mp3_file}: {e}")


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) != 2:
        print("Usage: python demucs_separator.py <data_directory>")
        sys.exit(1)
    
    data_directory = sys.argv[1]
    isolate_guitar_stem(data_directory)
