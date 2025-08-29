"""
Main script to run all analyzers for Clone Composer components.
"""

import sys
from pathlib import Path

# Add current directory to path to import analyzers
sys.path.append(str(Path(__file__).parent))

from analyzers import (
    DemucsAnalyzer,
    AudioFeatureExtractorAnalyzer,
    AudioFeaturePreprocessorAnalyzer,
    ChartFeatureExtractorAnalyzer,
    ChartFeaturePreprocessorAnalyzer
)


def run_demucs_analysis(audio_file: str, output_folder: str, filename: str = "demucs_analysis"):
    """Run Demucs audio separation analysis."""
    print("=" * 60)
    print("RUNNING DEMUCS ANALYSIS")
    print("=" * 60)
    
    analyzer = DemucsAnalyzer(model_name="htdemucs")
    success = analyzer.analyze(output_folder, filename, audio_file)
    
    if success:
        print("✓ Demucs analysis completed successfully!")
        print(f"Output files: {analyzer.get_output_files()}")
    else:
        print("✗ Demucs analysis failed!")
    
    return success


def run_audio_feature_extraction(audio_file: str, output_folder: str, filename: str = "audio_features"):
    """Run audio feature extraction analysis."""
    print("=" * 60)
    print("RUNNING AUDIO FEATURE EXTRACTION")
    print("=" * 60)
    
    analyzer = AudioFeatureExtractorAnalyzer(
        sample_rate=48000,
        hop_length=256,
        hop_seconds=256/48000
    )
    success = analyzer.analyze(output_folder, filename, audio_file)
    
    if success:
        print("✓ Audio feature extraction completed successfully!")
        print(f"Output files: {analyzer.get_output_files()}")
    else:
        print("✗ Audio feature extraction failed!")
    
    return success


def run_audio_feature_preprocessing(features_file: str, output_folder: str, filename: str = "audio_preprocessed"):
    """Run audio feature preprocessing analysis."""
    print("=" * 60)
    print("RUNNING AUDIO FEATURE PREPROCESSING")
    print("=" * 60)
    
    analyzer = AudioFeaturePreprocessorAnalyzer(
        onset_threshold=0.5,
        min_onset_distance=0.1
    )
    success = analyzer.analyze(output_folder, filename, features_file)
    
    if success:
        print("✓ Audio feature preprocessing completed successfully!")
        print(f"Output files: {analyzer.get_output_files()}")
    else:
        print("✗ Audio feature preprocessing failed!")
    
    return success


def run_chart_feature_extraction(chart_file: str, output_folder: str, filename: str = "chart_features"):
    """Run chart feature extraction analysis."""
    print("=" * 60)
    print("RUNNING CHART FEATURE EXTRACTION")
    print("=" * 60)
    
    analyzer = ChartFeatureExtractorAnalyzer()
    success = analyzer.analyze(output_folder, filename, chart_file)
    
    if success:
        print("✓ Chart feature extraction completed successfully!")
        print(f"Output files: {analyzer.get_output_files()}")
    else:
        print("✗ Chart feature extraction failed!")
    
    return success


def run_chart_feature_preprocessing(chart_file: str, output_folder: str, difficulty: str = "expert", filename: str = "chart_preprocessed"):
    """Run chart feature preprocessing analysis."""
    print("=" * 60)
    print("RUNNING CHART FEATURE PREPROCESSING")
    print("=" * 60)
    
    analyzer = ChartFeaturePreprocessorAnalyzer(difficulty=difficulty)
    success = analyzer.analyze(output_folder, filename, chart_file)
    
    if success:
        print("✓ Chart feature preprocessing completed successfully!")
        print(f"Output files: {analyzer.get_output_files()}")
    else:
        print("✗ Chart feature preprocessing failed!")
    
    return success


def run_full_pipeline(audio_file: str, chart_file: str, output_folder: str, difficulty: str = "expert"):
    """Run the complete analysis pipeline."""
    print("=" * 80)
    print("RUNNING COMPLETE ANALYSIS PIPELINE")
    print("=" * 80)
    
    # Create output folder
    output_path = Path(output_folder)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Step 1: Demucs separation
    demucs_success = run_demucs_analysis(audio_file, output_folder, "demucs_analysis")
    
    # Step 2: Audio feature extraction
    audio_extraction_success = run_audio_feature_extraction(audio_file, output_folder, "audio_features")
    
    # Step 3: Audio feature preprocessing (if extraction was successful)
    audio_preprocessing_success = False
    if audio_extraction_success:
        features_file = output_path / "audio_features.pkl"
        if features_file.exists():
            audio_preprocessing_success = run_audio_feature_preprocessing(
                str(features_file), output_folder, "audio_preprocessed"
            )
    
    # Step 4: Chart feature extraction
    chart_extraction_success = run_chart_feature_extraction(chart_file, output_folder, "chart_features")
    
    # Step 5: Chart feature preprocessing (if extraction was successful)
    chart_preprocessing_success = False
    if chart_extraction_success:
        chart_preprocessing_success = run_chart_feature_preprocessing(
            chart_file, output_folder, difficulty, "chart_preprocessed"
        )
    
    # Summary
    print("=" * 80)
    print("PIPELINE SUMMARY")
    print("=" * 80)
    print(f"Demucs separation: {'✓' if demucs_success else '✗'}")
    print(f"Audio feature extraction: {'✓' if audio_extraction_success else '✗'}")
    print(f"Audio feature preprocessing: {'✓' if audio_preprocessing_success else '✗'}")
    print(f"Chart feature extraction: {'✓' if chart_extraction_success else '✗'}")
    print(f"Chart feature preprocessing: {'✓' if chart_preprocessing_success else '✗'}")
    
    return all([demucs_success, audio_extraction_success, audio_preprocessing_success, 
                chart_extraction_success, chart_preprocessing_success])


def main():
    """Main function with example usage."""
    print("Clone Composer Analyzers")
    print("=" * 50)
    print()
    
    # Example usage - modify these paths as needed
    audio_file = "path/to/your/audio/file.mp3"
    chart_file = "path/to/your/chart/file.chart"
    output_folder = "analysis_output"
    difficulty = "expert"
    
    print("Example usage:")
    print(f"Audio file: {audio_file}")
    print(f"Chart file: {chart_file}")
    print(f"Output folder: {output_folder}")
    print(f"Difficulty: {difficulty}")
    print()
    
    # Uncomment the following lines to run the analysis:
    
    # Run individual components:
    # run_demucs_analysis(audio_file, output_folder)
    # run_audio_feature_extraction(audio_file, output_folder)
    # run_chart_feature_extraction(chart_file, output_folder)
    # run_chart_feature_preprocessing(chart_file, output_folder, difficulty)
    
    # Or run the complete pipeline:
    # run_full_pipeline(audio_file, chart_file, output_folder, difficulty)
    
    print("To run the analysis, modify the file paths above and uncomment the desired function calls.")


if __name__ == "__main__":
    main()
