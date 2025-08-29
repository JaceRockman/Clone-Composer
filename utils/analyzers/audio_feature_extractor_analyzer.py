"""
Audio feature extractor analyzer.
"""

import sys
import numpy as np
from pathlib import Path

# Add src to path to import processing modules
sys.path.append(str(Path(__file__).parent.parent.parent / 'src'))

from processing.audio.audio_feature_extractor import AudioFeatureExtractor
from .base_analyzer import BaseAnalyzer


class AudioFeatureExtractorAnalyzer(BaseAnalyzer):
    """Analyzer for audio feature extraction."""
    
    def __init__(self, sample_rate: int = 48000, hop_length: int = 256, hop_seconds: float = 256/48000):
        """
        Initialize the audio feature extractor analyzer.
        
        Args:
            sample_rate: Target sample rate for audio
            hop_length: Number of samples between successive frames
            hop_seconds: Desired hop duration in seconds
        """
        super().__init__()
        self.extractor = AudioFeatureExtractor(
            sample_rate=sample_rate,
            hop_length=hop_length,
            hop_seconds=hop_seconds
        )
    
    def analyze(self, folder_path: str, filename: str, input_file_path: str) -> bool:
        """
        Analyze audio file by extracting features.
        
        Args:
            folder_path: Directory to save output files
            filename: Base filename for output files
            input_file_path: Path to input audio file
            
        Returns:
            True if analysis completed successfully, False otherwise
        """
        folder_path = Path(folder_path)
        input_file_path = Path(input_file_path)
        
        # Check if output files already exist
        output_extensions = ['.pkl', '.txt']
        if self.check_output_exists(folder_path, filename, output_extensions):
            if not self.prompt_override():
                print("Analysis cancelled by user.")
                return False
        
        try:
            print(f"Starting audio feature extraction for: {input_file_path}")
            
            # Extract features
            features = self.extractor.extract_all_features(input_file_path)
            
            # Prepare metadata
            metadata = {
                'analyzer_type': 'AudioFeatureExtractorAnalyzer',
                'input_file': str(input_file_path),
                'sample_rate': self.extractor.sample_rate,
                'hop_length': self.extractor.hop_length,
                'hop_seconds': self.extractor.hop_seconds,
                'feature_count': len(features),
                'duration': features.get('duration', 'N/A'),
                'n_frames': features.get('n_frames', 'N/A')
            }
            
            # Save results
            self.save_outputs(folder_path, filename, features, metadata)
            
            print(f"Audio feature extraction completed successfully!")
            print(f"Extracted {len(features)} features")
            
            return True
            
        except Exception as e:
            print(f"Error during audio feature extraction: {e}")
            return False
    
    def _write_data_summary(self, file, data: dict) -> None:
        """Write audio feature-specific data summary."""
        file.write(f"Total features extracted: {len(data)}\n\n")
        
        # Group features by type
        timing_features = [k for k in data.keys() if any(x in k.lower() for x in ['onset', 'beat', 'tempo', 'rhythm'])]
        pitch_features = [k for k in data.keys() if any(x in k.lower() for x in ['pitch', 'f0', 'chroma', 'harmonic'])]
        duration_features = [k for k in data.keys() if any(x in k.lower() for x in ['duration', 'length'])]
        structure_features = [k for k in data.keys() if any(x in k.lower() for x in ['mfcc', 'spectral', 'energy'])]
        metadata_features = [k for k in data.keys() if k in ['duration', 'sample_rate', 'n_frames']]
        
        file.write("FEATURE BREAKDOWN:\n")
        file.write("-" * 20 + "\n")
        
        if timing_features:
            file.write(f"Timing features ({len(timing_features)}):\n")
            for feature in timing_features:
                value = data[feature]
                if isinstance(value, np.ndarray):
                    file.write(f"  {feature}: array shape {value.shape}\n")
                else:
                    file.write(f"  {feature}: {value}\n")
            file.write("\n")
        
        if pitch_features:
            file.write(f"Pitch features ({len(pitch_features)}):\n")
            for feature in pitch_features:
                value = data[feature]
                if isinstance(value, np.ndarray):
                    file.write(f"  {feature}: array shape {value.shape}\n")
                else:
                    file.write(f"  {feature}: {value}\n")
            file.write("\n")
        
        if duration_features:
            file.write(f"Duration features ({len(duration_features)}):\n")
            for feature in duration_features:
                value = data[feature]
                if isinstance(value, np.ndarray):
                    file.write(f"  {feature}: array shape {value.shape}\n")
                else:
                    file.write(f"  {feature}: {value}\n")
            file.write("\n")
        
        if structure_features:
            file.write(f"Structure features ({len(structure_features)}):\n")
            for feature in structure_features:
                value = data[feature]
                if isinstance(value, np.ndarray):
                    file.write(f"  {feature}: array shape {value.shape}\n")
                else:
                    file.write(f"  {feature}: {value}\n")
            file.write("\n")
        
        if metadata_features:
            file.write(f"Metadata ({len(metadata_features)}):\n")
            for feature in metadata_features:
                file.write(f"  {feature}: {data[feature]}\n")
            file.write("\n")
        
        # Show some sample values for key features
        file.write("SAMPLE VALUES:\n")
        file.write("-" * 20 + "\n")
        
        key_features = ['onset_frames', 'onset_times', 'f0', 'chroma', 'mfcc']
        for feature in key_features:
            if feature in data:
                value = data[feature]
                if isinstance(value, np.ndarray):
                    if value.size > 0:
                        file.write(f"{feature}: first 5 values = {value[:5]}\n")
                    else:
                        file.write(f"{feature}: empty array\n")
                else:
                    file.write(f"{feature}: {value}\n")
