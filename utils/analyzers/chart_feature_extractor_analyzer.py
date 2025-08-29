"""
Chart feature extractor analyzer.
"""

import sys
import numpy as np
from pathlib import Path

# Add src to path to import processing modules
sys.path.append(str(Path(__file__).parent.parent.parent / 'src'))

from processing.charts.chart_feature_extractor import ChartFeatureExtractor
from .base_analyzer import BaseAnalyzer


class ChartFeatureExtractorAnalyzer(BaseAnalyzer):
    """Analyzer for chart feature extraction."""
    
    def __init__(self):
        """Initialize the chart feature extractor analyzer."""
        super().__init__()
        self.extractor = ChartFeatureExtractor()
    
    def analyze(self, folder_path: str, filename: str, input_file_path: str) -> bool:
        """
        Analyze chart file by extracting features.
        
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
            print(f"Starting chart feature extraction for: {input_file_path}")
            
            # Extract features
            chart_file = self.extractor.extract_all_features(input_file_path)
            
            # Convert to dictionary for easier handling
            chart_data = {
                'song_info': chart_file.song_info.__dict__ if chart_file.song_info else {},
                'sync_track': {
                    'events': [event.__dict__ for event in chart_file.sync_track.events] if chart_file.sync_track else []
                },
                'expert_single': self._notes_section_to_dict(chart_file.expert_single),
                'hard_single': self._notes_section_to_dict(chart_file.hard_single),
                'medium_single': self._notes_section_to_dict(chart_file.medium_single),
                'easy_single': self._notes_section_to_dict(chart_file.easy_single)
            }
            
            # Prepare metadata
            metadata = {
                'analyzer_type': 'ChartFeatureExtractorAnalyzer',
                'input_file': str(input_file_path),
                'song_name': chart_file.song_info.name if chart_file.song_info else 'Unknown',
                'artist': chart_file.song_info.artist if chart_file.song_info else 'Unknown',
                'sync_events': len(chart_file.sync_track.events) if chart_file.sync_track else 0,
                'difficulties_found': self._count_difficulties(chart_file)
            }
            
            # Save results
            self.save_outputs(folder_path, filename, chart_data, metadata)
            
            print(f"Chart feature extraction completed successfully!")
            print(f"Extracted chart data for {metadata['difficulties_found']} difficulties")
            
            return True
            
        except Exception as e:
            print(f"Error during chart feature extraction: {e}")
            return False
    
    def _notes_section_to_dict(self, notes_section):
        """Convert notes section to dictionary format."""
        if not notes_section:
            return {'notes': [], 'star_power': []}
        
        return {
            'notes': [note.__dict__ for note in notes_section.get_notes()],
            'star_power': [sp.__dict__ for sp in notes_section.get_star_power()]
        }
    
    def _count_difficulties(self, chart_file):
        """Count how many difficulties are present in the chart."""
        count = 0
        if chart_file.expert_single and chart_file.expert_single.get_notes():
            count += 1
        if chart_file.hard_single and chart_file.hard_single.get_notes():
            count += 1
        if chart_file.medium_single and chart_file.medium_single.get_notes():
            count += 1
        if chart_file.easy_single and chart_file.easy_single.get_notes():
            count += 1
        return count
    
    def _write_data_summary(self, file, data: dict) -> None:
        """Write chart feature-specific data summary."""
        file.write("CHART DATA SUMMARY:\n")
        file.write("-" * 20 + "\n")
        
        # Song info
        if 'song_info' in data and data['song_info']:
            song_info = data['song_info']
            file.write(f"Song: {song_info.get('name', 'Unknown')}\n")
            file.write(f"Artist: {song_info.get('artist', 'Unknown')}\n")
            file.write(f"Album: {song_info.get('album', 'Unknown')}\n")
            file.write(f"Year: {song_info.get('year', 'Unknown')}\n")
            file.write(f"Genre: {song_info.get('genre', 'Unknown')}\n")
            file.write(f"Charter: {song_info.get('charter', 'Unknown')}\n")
            file.write(f"Resolution: {song_info.get('metadata', {}).get('Resolution', 'Unknown')}\n")
            file.write("\n")
        
        # Sync track
        if 'sync_track' in data and data['sync_track']['events']:
            sync_events = data['sync_track']['events']
            file.write(f"Sync track events: {len(sync_events)}\n")
            
            # Count by type
            time_sigs = [e for e in sync_events if e.get('code') == 'TS']
            bpm_events = [e for e in sync_events if e.get('code') == 'B']
            file.write(f"  Time signatures: {len(time_sigs)}\n")
            file.write(f"  BPM events: {len(bpm_events)}\n")
            
            # Show first few events
            if sync_events:
                file.write("  First 5 sync events:\n")
                for i, event in enumerate(sync_events[:5]):
                    file.write(f"    {i+1}. {event}\n")
            file.write("\n")
        
        # Difficulties
        difficulties = ['expert_single', 'hard_single', 'medium_single', 'easy_single']
        for diff in difficulties:
            if diff in data and data[diff]['notes']:
                notes = data[diff]['notes']
                star_power = data[diff]['star_power']
                file.write(f"{diff.replace('_', ' ').title()}:\n")
                file.write(f"  Notes: {len(notes)}\n")
                file.write(f"  Star Power: {len(star_power)}\n")
                
                # Show first few notes
                if notes:
                    file.write("  First 5 notes:\n")
                    for i, note in enumerate(notes[:5]):
                        file.write(f"    {i+1}. Tick: {note.get('tick', 'N/A')}, "
                                 f"Duration: {note.get('duration', 'N/A')}, "
                                 f"Note: {note.get('note', 'N/A')}\n")
                file.write("\n")
        
        # Summary statistics
        total_notes = sum(len(data.get(diff, {}).get('notes', [])) for diff in difficulties)
        total_star_power = sum(len(data.get(diff, {}).get('star_power', [])) for diff in difficulties)
        file.write(f"TOTAL STATISTICS:\n")
        file.write(f"  Total notes across all difficulties: {total_notes}\n")
        file.write(f"  Total star power across all difficulties: {total_star_power}\n")
