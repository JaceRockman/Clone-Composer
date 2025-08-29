"""
Demucs audio separation analyzer.
"""

import sys
import argparse
from pathlib import Path

# Add src to path to import processing modules
sys.path.append(str(Path(__file__).parent.parent.parent / 'src'))

from processing.audio.demucs_separator import DemucsStemSeparator
from base_analyzer import BaseAnalyzer


class DemucsAnalyzer(BaseAnalyzer):
    """Analyzer for Demucs audio separation."""
    
    def __init__(self, model_name: str = "htdemucs"):
        """
        Initialize the Demucs analyzer.
        
        Args:
            model_name: Name of the Demucs model to use
        """
        super().__init__()
        self.separator = DemucsStemSeparator(model_name)
    
    def analyze(self, folder_path: str, filename: str, input_file_path: str) -> bool:
        """
        Analyze audio file using Demucs separation.
        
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
            print(f"Starting Demucs analysis for: {input_file_path}")
            
            # Run Demucs separation
            stems = self.separator.separate_audio(input_file_path, folder_path)
            
            # Prepare data for saving
            analysis_data = {
                'input_file': str(input_file_path),
                'guitar_stem_path': str(stems['guitar']),
                'drums_stem_path': str(stems['drums']),
                'model_name': self.separator.model_name,
                'output_directory': str(folder_path)
            }
            
            # Add metadata
            metadata = {
                'analyzer_type': 'DemucsAnalyzer',
                'model_name': self.separator.model_name,
                'input_file': str(input_file_path),
                'guitar_stem_path': str(stems['guitar']),
                'drums_stem_path': str(stems['drums'])
            }
            
            # Save results
            self.save_outputs(folder_path, filename, analysis_data, metadata)
            
            print(f"Demucs analysis completed successfully!")
            print(f"Guitar stem saved to: {stems['guitar']}")
            print(f"Drum stem saved to: {stems['drums']}")
            
            return True
            
        except Exception as e:
            print(f"Error during Demucs analysis: {e}")
            return False
    
    def _write_data_summary(self, file, data: dict) -> None:
        """Write Demucs-specific data summary."""
        file.write(f"Input file: {data.get('input_file', 'N/A')}\n")
        file.write(f"Guitar stem path: {data.get('guitar_stem_path', 'N/A')}\n")
        file.write(f"Drum stem path: {data.get('drums_stem_path', 'N/A')}\n")
        file.write(f"Model name: {data.get('model_name', 'N/A')}\n")
        file.write(f"Output directory: {data.get('output_directory', 'N/A')}\n")
        
        # Check if guitar stem file exists
        guitar_stem_path = data.get('guitar_stem_path')
        if guitar_stem_path and Path(guitar_stem_path).exists():
            file_size = Path(guitar_stem_path).stat().st_size
            file.write(f"Guitar stem file size: {file_size} bytes\n")
        else:
            file.write("Guitar stem file: Not found\n")
        
        # Check if drum stem file exists
        drums_stem_path = data.get('drums_stem_path')
        if drums_stem_path and Path(drums_stem_path).exists():
            file_size = Path(drums_stem_path).stat().st_size
            file.write(f"Drum stem file size: {file_size} bytes\n")
        else:
            file.write("Drum stem file: Not found\n")


def main():
    """Command-line interface for Demucs analyzer."""
    parser = argparse.ArgumentParser(
        description="Demucs audio separation analyzer for Clone Composer",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
 Examples:
   python demucs_analyzer.py input.mp3
   python demucs_analyzer.py input.mp3 output_folder
   python demucs_analyzer.py input.mp3 --filename my_analysis
   python demucs_analyzer.py input.mp3 --model htdemucs
        """
    )
    
    parser.add_argument(
        'input_file',
        help='Path to input audio file (mp3, wav, etc.)'
    )
    
    parser.add_argument(
        'output_folder',
        nargs='?',
        default=None,
        help='Directory to save output files (defaults to same directory as input file)'
    )
    
    parser.add_argument(
        '--filename',
        default='demucs_analysis',
        help='Base filename for output files (default: demucs_analysis)'
    )
    
    parser.add_argument(
        '--model',
        default='htdemucs',
        help='Demucs model to use (default: htdemucs)'
    )
    
    parser.add_argument(
        '--force',
        action='store_true',
        help='Force overwrite existing output files without prompting'
    )
    
    args = parser.parse_args()
    
    # Validate input file
    input_path = Path(args.input_file)
    if not input_path.exists():
        print(f"Error: Input file not found: {input_path}")
        sys.exit(1)
    
    # Set output directory (default to input file directory if not specified)
    if args.output_folder is None:
        output_path = input_path.parent
    else:
        output_path = Path(args.output_folder)
        output_path.mkdir(parents=True, exist_ok=True)
    
    print("=" * 60)
    print("DEMUCS AUDIO SEPARATION ANALYZER")
    print("=" * 60)
    print(f"Input file: {input_path}")
    print(f"Output folder: {output_path}")
    print(f"Analysis filename: {args.filename}")
    print(f"Model: {args.model}")
    print()
    
    # Initialize analyzer
    analyzer = DemucsAnalyzer(model_name=args.model)
    
    # Override prompt if force flag is used
    if args.force:
        original_prompt = analyzer.prompt_override
        analyzer.prompt_override = lambda: True
    
    # Run analysis
    success = analyzer.analyze(
        folder_path=str(output_path),
        filename=args.filename,
        input_file_path=str(input_path)
    )
    
    if success:
        print("\n" + "=" * 60)
        print("✓ DEMUCS ANALYSIS COMPLETED SUCCESSFULLY!")
        print("=" * 60)
        print("Output files created:")
        for file_path in analyzer.get_output_files():
            print(f"  - {file_path}")
    else:
        print("\n" + "=" * 60)
        print("✗ DEMUCS ANALYSIS FAILED!")
        print("=" * 60)
        sys.exit(1)


if __name__ == "__main__":
    main()
