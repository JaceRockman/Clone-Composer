"""
Audio source separation using Demucs to extract guitar and drum stems.
"""

import os
import subprocess
import tempfile
from pathlib import Path
from typing import Optional, Union, Dict, Tuple

import torch
import torchaudio
from demucs.pretrained import get_model
from demucs.apply import apply_model
import numpy as np


class DemucsStemSeparator:
    """Separates guitar and drum tracks from audio using Demucs."""
    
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
    
    def separate_audio(self, audio_path: Union[str, Path], output_dir: Optional[Union[str, Path]] = None) -> Dict[str, Path]:
        """
        Separate audio into stems and return paths to guitar and drum stems.
        
        Args:
            audio_path: Path to input audio file
            output_dir: Directory to save separated stems (defaults to same as input)
            
        Returns:
            Dictionary containing paths to guitar and drum stems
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
        
        # Find the 'other' source (which contains guitar) and 'drums' source
        guitar_idx = None
        drums_idx = None
        for i, name in enumerate(source_names):
            if name == 'other':
                guitar_idx = i
            elif name == 'drums':
                drums_idx = i
        
        if guitar_idx is None:
            raise ValueError("Could not find 'other' source in separated audio")
        if drums_idx is None:
            raise ValueError("Could not find 'drums' source in separated audio")
        
        # Extract guitar and drum stems
        guitar_stem = sources[guitar_idx].cpu()
        drums_stem = sources[drums_idx].cpu()
        
        # Save guitar stem
        guitar_filename = f"{audio_path.stem}_guitar_stem.wav"
        guitar_path = output_dir / guitar_filename
        
        # Save drum stem
        drums_filename = f"{audio_path.stem}_drums_stem.wav"
        drums_path = output_dir / drums_filename
        
        print(f"Saving guitar stem: {guitar_path}")
        torchaudio.save(str(guitar_path), guitar_stem, sample_rate)
        
        print(f"Saving drum stem: {drums_path}")
        torchaudio.save(str(drums_path), drums_stem, sample_rate)
        
        return {
            'guitar': guitar_path,
            'drums': drums_path
        }
    
    def separate_batch(self, audio_paths: list, output_dir: Optional[Union[str, Path]] = None) -> list:
        """
        Separate multiple audio files.
        
        Args:
            audio_paths: List of paths to audio files
            output_dir: Directory to save all separated stems
            
        Returns:
            List of dictionaries containing paths to guitar and drum stems
        """
        stem_paths = []
        
        for audio_path in audio_paths:
            try:
                stems = self.separate_audio(audio_path, output_dir)
                stem_paths.append(stems)
            except Exception as e:
                print(f"Error processing {audio_path}: {e}")
                stem_paths.append(None)
        
        return stem_paths


def isolate_stems(data_dir: Union[str, Path]) -> None:
    """
    Process all audio files in training data directory to extract guitar and drum stems.
    
    Args:
        data_dir: Path to training data directory containing subdirectories with audio files
    """
    data_dir = Path(data_dir)
    separator = DemucsStemSeparator()
    
    # Find all audio files (mp3, opus, wav, etc.) but exclude stem files
    audio_extensions = ['*.mp3', '*.opus', '*.wav', '*.flac', '*.m4a', '*.ogg']
    audio_files = []
    for ext in audio_extensions:
        for file_path in data_dir.rglob(ext):
            # Skip stem files
            if not (file_path.name.endswith('_guitar_stem.wav') or 
                   file_path.name.endswith('_drums_stem.wav')):
                audio_files.append(file_path)
    
    if not audio_files:
        print(f"No audio files found in {data_dir}")
        return
    
    print(f"Found {len(audio_files)} audio files to process")
    
    for audio_file in audio_files:
        print(f"\nProcessing: {audio_file}")
        
        # Check if stems already exist and delete them to force regeneration
        guitar_stem_path = audio_file.parent / f"{audio_file.stem}_guitar_stem.wav"
        drums_stem_path = audio_file.parent / f"{audio_file.stem}_drums_stem.wav"
        
        if guitar_stem_path.exists():
            print(f"Deleting existing guitar stem: {guitar_stem_path}")
            guitar_stem_path.unlink()
        
        if drums_stem_path.exists():
            print(f"Deleting existing drum stem: {drums_stem_path}")
            drums_stem_path.unlink()
        
        try:
            stems = separator.separate_audio(audio_file)
            print(f"Successfully created guitar stem: {stems['guitar']}")
            print(f"Successfully created drum stem: {stems['drums']}")
        except Exception as e:
            print(f"Error processing {audio_file}: {e}")


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) != 2:
        print("Usage: python demucs_separator.py <data_directory>")
        sys.exit(1)
    
    data_directory = sys.argv[1]
    isolate_stems(data_directory)
