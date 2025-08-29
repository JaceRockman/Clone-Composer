"""
Audio feature preprocessor analyzer.
"""

import sys
import numpy as np
from pathlib import Path

# Add src to path to import processing modules
sys.path.append(str(Path(__file__).parent.parent.parent / 'src'))

from processing.audio.audio_feature_preprocessor import AudioFeaturePreprocessor
from .base_analyzer import BaseAnalyzer


class AudioFeaturePreprocessorAnalyzer(BaseAnalyzer):
    """Analyzer for audio feature preprocessing."""
    
    def __init__(self, onset_threshold: float = 0.5, min_onset_distance: float = 0.1):
        """
        Initialize the audio feature preprocessor analyzer.
        
        Args:
            onset_threshold: Threshold for onset detection
            min_onset_distance: Minimum distance between onsets in seconds
        """
        super().__init__()
        self.preprocessor = AudioFeaturePreprocessor(
            onset_threshold=onset_threshold,
            min_onset_distance=min_onset_distance
        )
    
    def analyze(self, folder_path: str, filename: str, input_file_path: str) -> bool:
        """
        Analyze audio features by preprocessing them.
        
        Args:
            folder_path: Directory to save output files
            filename: Base filename for output files
            input_file_path: Path to input audio features file (.pkl)
            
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
            print(f"Starting audio feature preprocessing for: {input_file_path}")
            
            # Load input features
            import pickle
            with open(input_file_path, 'rb') as f:
                input_features = pickle.load(f)
            
            # Preprocess features
            preprocessed_features = self.preprocessor.preprocess_features(input_features)
            
            # Prepare metadata
            metadata = {
                'analyzer_type': 'AudioFeaturePreprocessorAnalyzer',
                'input_file': str(input_file_path),
                'onset_threshold': self.preprocessor.onset_threshold,
                'min_onset_distance': self.preprocessor.min_onset_distance,
                'input_feature_count': len(input_features),
                'output_feature_count': len(preprocessed_features)
            }
            
            # Add preprocessing statistics
            if 'feature_matrix' in preprocessed_features:
                matrix = preprocessed_features['feature_matrix']
                metadata['matrix_shape'] = matrix.shape if hasattr(matrix, 'shape') else 'N/A'
                metadata['n_onsets'] = matrix.shape[0] if hasattr(matrix, 'shape') and len(matrix.shape) > 0 else 'N/A'
            
            if 'metadata' in preprocessed_features:
                metadata.update(preprocessed_features['metadata'])
            
            # Save results
            self.save_outputs(folder_path, filename, preprocessed_features, metadata)
            
            print(f"Audio feature preprocessing completed successfully!")
            print(f"Preprocessed {len(preprocessed_features)} features")
            
            return True
            
        except Exception as e:
            print(f"Error during audio feature preprocessing: {e}")
            return False
    
    def _write_data_summary(self, file, data: dict) -> None:
        """Write audio feature preprocessing-specific data summary."""
        file.write(f"Preprocessed features: {len(data)}\n\n")
        
        # Show main feature matrix info
        if 'feature_matrix' in data:
            matrix = data['feature_matrix']
            if isinstance(matrix, np.ndarray):
                file.write(f"Feature matrix shape: {matrix.shape}\n")
                file.write(f"Number of onsets: {matrix.shape[0] if len(matrix.shape) > 0 else 0}\n")
                file.write(f"Number of features per onset: {matrix.shape[1] if len(matrix.shape) > 1 else 0}\n")
                
                # Show sample values
                if matrix.size > 0:
                    file.write(f"First 3 onsets:\n")
                    for i in range(min(3, matrix.shape[0])):
                        file.write(f"  Onset {i}: {matrix[i][:5]}...\n")
                file.write("\n")
        
        # Show metadata
        if 'metadata' in data:
            file.write("PREPROCESSING METADATA:\n")
            file.write("-" * 25 + "\n")
            for key, value in data['metadata'].items():
                file.write(f"{key}: {value}\n")
            file.write("\n")
        
        # Show other keys
        other_keys = [k for k in data.keys() if k not in ['feature_matrix', 'metadata']]
        if other_keys:
            file.write("OTHER FEATURES:\n")
            file.write("-" * 15 + "\n")
            for key in other_keys:
                value = data[key]
                if isinstance(value, np.ndarray):
                    file.write(f"{key}: array shape {value.shape}\n")
                else:
                    file.write(f"{key}: {value}\n")
            file.write("\n")
        
        # Show preprocessing parameters
        file.write("PREPROCESSING PARAMETERS:\n")
        file.write("-" * 25 + "\n")
        file.write(f"Onset threshold: {self.preprocessor.onset_threshold}\n")
        file.write(f"Min onset distance: {self.preprocessor.min_onset_distance} seconds\n")
