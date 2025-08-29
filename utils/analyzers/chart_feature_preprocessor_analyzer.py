"""
Chart feature preprocessor analyzer.
"""

import sys
import numpy as np
from pathlib import Path

# Add src to path to import processing modules
sys.path.append(str(Path(__file__).parent.parent.parent / 'src'))

from processing.charts.chart_feature_preprocessor import ChartFeatureRhythmPreprocessor
from processing.charts.chart_feature_extractor import ChartFeatureExtractor
from .base_analyzer import BaseAnalyzer


class ChartFeaturePreprocessorAnalyzer(BaseAnalyzer):
    """Analyzer for chart feature preprocessing."""
    
    def __init__(self, difficulty: str = 'expert'):
        """
        Initialize the chart feature preprocessor analyzer.
        
        Args:
            difficulty: Difficulty level to preprocess ('expert', 'hard', 'medium', 'easy')
        """
        super().__init__()
        self.difficulty = difficulty
        self.preprocessor = ChartFeatureRhythmPreprocessor(difficulty=difficulty)
        self.extractor = ChartFeatureExtractor()
    
    def analyze(self, folder_path: str, filename: str, input_file_path: str) -> bool:
        """
        Analyze chart file by preprocessing features.
        
        Args:
            folder_path: Directory to save output files
            filename: Base filename for output files
            input_file_path: Path to input chart file
            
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
            print(f"Starting chart feature preprocessing for: {input_file_path}")
            print(f"Difficulty: {self.difficulty}")
            
            # Extract chart features first
            chart_file = self.extractor.extract_all_features(input_file_path)
            
            # Preprocess features
            preprocessed_features = self.preprocessor.preprocess_features(chart_file)
            
            # Prepare metadata
            metadata = {
                'analyzer_type': 'ChartFeaturePreprocessorAnalyzer',
                'input_file': str(input_file_path),
                'difficulty': self.difficulty,
                'song_name': chart_file.song_info.name if chart_file.song_info else 'Unknown',
                'artist': chart_file.song_info.artist if chart_file.song_info else 'Unknown',
                'resolution': chart_file.song_info.metadata.get('Resolution', 'Unknown') if chart_file.song_info else 'Unknown'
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
            
            print(f"Chart feature preprocessing completed successfully!")
            print(f"Preprocessed features for {self.difficulty} difficulty")
            
            return True
            
        except Exception as e:
            print(f"Error during chart feature preprocessing: {e}")
            return False
    
    def _write_data_summary(self, file, data: dict) -> None:
        """Write chart feature preprocessing-specific data summary."""
        file.write(f"Chart preprocessing results for {self.difficulty} difficulty:\n\n")
        
        # Show main feature matrix info
        if 'feature_matrix' in data:
            matrix = data['feature_matrix']
            if isinstance(matrix, np.ndarray):
                file.write(f"Feature matrix shape: {matrix.shape}\n")
                file.write(f"Number of onsets: {matrix.shape[0] if len(matrix.shape) > 0 else 0}\n")
                file.write(f"Number of features per onset: {matrix.shape[1] if len(matrix.shape) > 1 else 0}\n")
                
                # Show feature names if available
                if 'metadata' in data and 'feature_names' in data['metadata']:
                    feature_names = data['metadata']['feature_names']
                    file.write(f"Feature names: {feature_names}\n")
                
                # Show sample values
                if matrix.size > 0:
                    file.write(f"First 3 onsets:\n")
                    for i in range(min(3, matrix.shape[0])):
                        file.write(f"  Onset {i}: {matrix[i]}\n")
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
        file.write(f"Difficulty: {self.difficulty}\n")
        
        # Show feature matrix statistics if available
        if 'feature_matrix' in data and isinstance(data['feature_matrix'], np.ndarray):
            matrix = data['feature_matrix']
            if matrix.size > 0:
                file.write(f"Feature matrix statistics:\n")
                file.write(f"  Min values: {np.min(matrix, axis=0)}\n")
                file.write(f"  Max values: {np.max(matrix, axis=0)}\n")
                file.write(f"  Mean values: {np.mean(matrix, axis=0)}\n")
                file.write(f"  Std values: {np.std(matrix, axis=0)}\n")
