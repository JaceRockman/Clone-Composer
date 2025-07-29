"""
Clone Hero Chart Generator

This module generates Clone Hero charts from audio analysis results.
It converts musical features into playable note patterns and chart structure.
"""

import numpy as np
from typing import Dict, List, Tuple, Optional, Any
from dataclasses import dataclass
from pathlib import Path
import random
from ..audio_analysis.audio_processor import AudioFeatures, BeatAnalysis, OnsetAnalysis
from .chart_parser import Note, ChartMetadata, TempoChange, TimeSignature, ChartSection


@dataclass
class ChartGenerationConfig:
    """Configuration for chart generation."""
    difficulty: str = "expert"  # easy, medium, hard, expert
    genre: str = "rock"
    chart_style: str = "standard"  # standard, technical, rhythm
    note_density_multiplier: float = 1.0
    chord_probability: float = 0.3
    open_note_probability: float = 0.2
    star_power_probability: float = 0.05
    min_note_spacing: int = 48  # ticks
    max_sustain_length: int = 768  # ticks


class ChartGenerator:
    """Main chart generator class."""
    
    def __init__(self, config: Optional[ChartGenerationConfig] = None):
        self.config = config or ChartGenerationConfig()
        self.resolution = 192  # MIDI ticks per beat
        
    def generate_chart(self, audio_features: AudioFeatures, 
                      beat_analysis: BeatAnalysis,
                      onset_analysis: OnsetAnalysis,
                      metadata: Dict[str, str]) -> Dict[str, Any]:
        """Generate a complete Clone Hero chart from audio analysis."""
        
        # Generate chart metadata
        chart_metadata = self._create_metadata(metadata)
        
        # Generate sync track (tempo and time signatures)
        sync_track = self._generate_sync_track(beat_analysis)
        
        # Generate events (section markers)
        events = self._generate_events(audio_features, beat_analysis)
        
        # Generate note tracks for different difficulties
        note_tracks = {}
        difficulties = ["EasySingle", "MediumSingle", "HardSingle", "ExpertSingle"]
        
        for difficulty in difficulties:
            difficulty_config = self._get_difficulty_config(difficulty)
            notes = self._generate_notes(
                audio_features, beat_analysis, onset_analysis, difficulty_config
            )
            note_tracks[difficulty] = notes
        
        return {
            'metadata': chart_metadata,
            'sync_track': sync_track,
            'events': events,
            'notes': note_tracks
        }
    
    def _create_metadata(self, metadata: Dict[str, str]) -> ChartMetadata:
        """Create chart metadata from song information."""
        return ChartMetadata(
            name=metadata.get('name', 'Generated Song'),
            artist=metadata.get('artist', 'Unknown Artist'),
            charter=metadata.get('charter', 'Clone Composer AI'),
            offset=0,
            resolution=self.resolution,
            player2="bass",
            difficulty=0,
            preview_start=0,
            preview_end=0,
            genre=self.config.genre,
            media_type="cd",
            music_stream="guitar.ogg"
        )
    
    def _generate_sync_track(self, beat_analysis: BeatAnalysis) -> List[TempoChange]:
        """Generate sync track with tempo changes."""
        sync_track = []
        
        # Add initial tempo
        sync_track.append(TempoChange(0, beat_analysis.tempo))
        
        # Add tempo changes if detected
        for time, tempo in beat_analysis.tempo_changes:
            tick = int(time * beat_analysis.tempo * self.resolution / 60)
            sync_track.append(TempoChange(tick, tempo))
        
        return sync_track
    
    def _generate_events(self, audio_features: AudioFeatures, 
                        beat_analysis: BeatAnalysis) -> List[ChartSection]:
        """Generate section events based on song structure."""
        events = []
        
        # Add initial section
        events.append(ChartSection(0, "Intro"))
        
        # Add sections based on intensity changes
        intensity = self._get_intensity_profile(audio_features)
        section_times = self._detect_section_boundaries(intensity, audio_features.duration)
        
        section_names = ["Intro", "Verse", "Chorus", "Bridge", "Solo", "Outro"]
        for i, time in enumerate(section_times[1:], 1):  # Skip first (already added)
            tick = int(time * beat_analysis.tempo * self.resolution / 60)
            section_name = section_names[min(i, len(section_names) - 1)]
            events.append(ChartSection(tick, section_name))
        
        # Add end event
        end_tick = int(audio_features.duration * beat_analysis.tempo * self.resolution / 60)
        events.append(ChartSection(end_tick, "end"))
        
        return events
    
    def _generate_notes(self, audio_features: AudioFeatures,
                       beat_analysis: BeatAnalysis,
                       onset_analysis: OnsetAnalysis,
                       difficulty_config: Dict[str, Any]) -> List[Note]:
        """Generate notes for a specific difficulty level."""
        notes = []
        
        # Get note placement times
        note_times = self._get_note_placement_times(
            audio_features, beat_analysis, onset_analysis, difficulty_config
        )
        
        # Generate notes at each time
        for time in note_times:
            tick = int(time * beat_analysis.tempo * self.resolution / 60)
            
            # Determine note type and properties
            fret = self._select_fret(audio_features, time, difficulty_config)
            sustain = self._calculate_sustain(audio_features, time, difficulty_config)
            
            # Add star power notes occasionally
            if random.random() < self.config.star_power_probability:
                notes.append(Note(tick, 6, 0))  # Star power note
            
            # Add regular note
            notes.append(Note(tick, fret, sustain))
        
        # Sort notes by tick
        notes.sort(key=lambda x: x.tick)
        
        return notes
    
    def _get_difficulty_config(self, difficulty: str) -> Dict[str, Any]:
        """Get configuration for a specific difficulty level."""
        configs = {
            "EasySingle": {
                "note_density": 0.3,
                "chord_probability": 0.1,
                "open_note_probability": 0.4,
                "max_fret": 3,
                "min_spacing": 96
            },
            "MediumSingle": {
                "note_density": 0.5,
                "chord_probability": 0.2,
                "open_note_probability": 0.3,
                "max_fret": 4,
                "min_spacing": 72
            },
            "HardSingle": {
                "note_density": 0.7,
                "chord_probability": 0.3,
                "open_note_probability": 0.2,
                "max_fret": 5,
                "min_spacing": 48
            },
            "ExpertSingle": {
                "note_density": 1.0,
                "chord_probability": 0.4,
                "open_note_probability": 0.15,
                "max_fret": 5,
                "min_spacing": 24
            }
        }
        
        return configs.get(difficulty, configs["ExpertSingle"])
    
    def _get_note_placement_times(self, audio_features: AudioFeatures,
                                 beat_analysis: BeatAnalysis,
                                 onset_analysis: OnsetAnalysis,
                                 difficulty_config: Dict[str, Any]) -> List[float]:
        """Determine where to place notes based on audio analysis."""
        note_times = []
        
        # Start with beat times
        beat_times = beat_analysis.beat_times.tolist()
        
        # Add onset times based on difficulty
        onset_times = onset_analysis.onset_times.tolist()
        
        # Filter onset times based on difficulty
        filtered_onsets = []
        for onset_time in onset_times:
            # Check if onset is strong enough
            onset_idx = np.argmin(np.abs(onset_analysis.onset_times - onset_time))
            strength = onset_analysis.onset_strength[onset_idx]
            
            # Higher difficulty = lower threshold
            threshold = 0.5 - (difficulty_config["note_density"] * 0.3)
            if strength > threshold:
                filtered_onsets.append(onset_time)
        
        # Combine beat and onset times
        all_times = beat_times + filtered_onsets
        all_times.sort()
        
        # Apply note density filter
        target_notes = int(len(all_times) * difficulty_config["note_density"])
        if len(all_times) > target_notes:
            # Randomly sample times
            note_times = random.sample(all_times, target_notes)
        else:
            note_times = all_times
        
        # Apply minimum spacing
        note_times = self._apply_minimum_spacing(note_times, difficulty_config["min_spacing"])
        
        return sorted(note_times)
    
    def _select_fret(self, audio_features: AudioFeatures, 
                    time: float, difficulty_config: Dict[str, Any]) -> int:
        """Select which fret to use for a note at a given time."""
        
        # Get chromagram at this time
        time_frame = int(time * audio_features.sample_rate / self.hop_length)
        if time_frame >= audio_features.chromagram.shape[1]:
            time_frame = audio_features.chromagram.shape[1] - 1
        
        chroma = audio_features.chromagram[:, time_frame]
        
        # Determine if this should be an open note
        if random.random() < difficulty_config["open_note_probability"]:
            return 0
        
        # Select fret based on chromagram and difficulty
        max_fret = difficulty_config["max_fret"]
        
        # Use chromagram to influence fret selection
        # Map chromagram to fret positions (simplified)
        fret_weights = np.zeros(max_fret + 1)
        
        # Open note (fret 0)
        fret_weights[0] = chroma[0] + chroma[7]  # C and G notes
        
        # Fret positions 1-5
        for fret in range(1, max_fret + 1):
            # Map fret positions to chromagram indices (simplified mapping)
            chroma_idx = (fret * 2) % 12
            fret_weights[fret] = chroma[chroma_idx]
        
        # Normalize weights
        if np.sum(fret_weights) > 0:
            fret_weights = fret_weights / np.sum(fret_weights)
        else:
            # Fallback to uniform distribution
            fret_weights = np.ones(max_fret + 1) / (max_fret + 1)
        
        # Select fret based on weights
        selected_fret = np.random.choice(range(max_fret + 1), p=fret_weights)
        
        return selected_fret
    
    def _calculate_sustain(self, audio_features: AudioFeatures,
                          time: float, difficulty_config: Dict[str, Any]) -> int:
        """Calculate sustain length for a note."""
        
        # Get intensity at this time
        time_frame = int(time * audio_features.sample_rate / self.hop_length)
        if time_frame >= len(audio_features.spectral_centroid):
            time_frame = len(audio_features.spectral_centroid) - 1
        
        intensity = audio_features.spectral_centroid[time_frame]
        
        # Higher intensity = longer sustain
        max_sustain = min(self.config.max_sustain_length, 768)
        sustain = int(intensity * max_sustain / np.max(audio_features.spectral_centroid))
        
        # Apply difficulty-based scaling
        sustain = int(sustain * difficulty_config["note_density"])
        
        return max(0, min(sustain, max_sustain))
    
    def _get_intensity_profile(self, audio_features: AudioFeatures) -> np.ndarray:
        """Get intensity profile for section detection."""
        # Use spectral centroid as intensity proxy
        return audio_features.spectral_centroid
    
    def _detect_section_boundaries(self, intensity: np.ndarray, duration: float) -> List[float]:
        """Detect section boundaries based on intensity changes."""
        # Simple approach: find significant changes in intensity
        boundaries = [0.0]  # Start
        
        # Calculate intensity changes
        intensity_diff = np.diff(intensity)
        
        # Find peaks in intensity changes
        threshold = np.std(intensity_diff) * 2
        peaks = np.where(np.abs(intensity_diff) > threshold)[0]
        
        # Convert frame indices to times
        times = librosa.frames_to_time(peaks, sr=22050, hop_length=512)
        
        # Filter times to avoid too many sections
        filtered_times = []
        min_section_length = 10.0  # seconds
        
        for time in times:
            if time > boundaries[-1] + min_section_length and time < duration - min_section_length:
                boundaries.append(time)
        
        boundaries.append(duration)
        return boundaries
    
    def _apply_minimum_spacing(self, times: List[float], min_spacing_ticks: int) -> List[float]:
        """Apply minimum spacing between notes."""
        if not times:
            return times
        
        filtered_times = [times[0]]
        
        for time in times[1:]:
            # Convert minimum spacing to seconds (approximate)
            min_spacing_seconds = min_spacing_ticks / (120 * self.resolution / 60)
            
            if time - filtered_times[-1] >= min_spacing_seconds:
                filtered_times.append(time)
        
        return filtered_times
    
    def save_chart(self, chart_data: Dict[str, Any], output_path: str):
        """Save the generated chart to a file."""
        output_path = Path(output_path)
        output_path.mkdir(parents=True, exist_ok=True)
        
        # Save chart file
        chart_file = output_path / "notes.chart"
        with open(chart_file, 'w', encoding='utf-8') as f:
            f.write(self._format_chart(chart_data))
        
        # Save song.ini file
        ini_file = output_path / "song.ini"
        with open(ini_file, 'w', encoding='utf-8') as f:
            f.write(self._format_song_ini(chart_data['metadata']))
    
    def _format_chart(self, chart_data: Dict[str, Any]) -> str:
        """Format chart data as a Clone Hero chart file."""
        lines = []
        
        # Song section
        lines.append("[Song]")
        lines.append("{")
        metadata = chart_data['metadata']
        lines.append(f'  Name = "{metadata.name}"')
        lines.append(f'  Artist = "{metadata.artist}"')
        lines.append(f'  Charter = "{metadata.charter}"')
        lines.append(f'  Offset = {metadata.offset}')
        lines.append(f'  Resolution = {metadata.resolution}')
        lines.append(f'  Player2 = {metadata.player2}')
        lines.append(f'  Difficulty = {metadata.difficulty}')
        lines.append(f'  PreviewStart = {metadata.preview_start}')
        lines.append(f'  PreviewEnd = {metadata.preview_end}')
        lines.append(f'  Genre = "{metadata.genre}"')
        lines.append(f'  MediaType = "{metadata.media_type}"')
        lines.append(f'  MusicStream = "{metadata.music_stream}"')
        lines.append("}")
        
        # SyncTrack section
        lines.append("[SyncTrack]")
        lines.append("{")
        for tempo_change in chart_data['sync_track']:
            lines.append(f"  {tempo_change.tick} = B {int(tempo_change.bpm)}")
        lines.append("}")
        
        # Events section
        lines.append("[Events]")
        lines.append("{")
        for event in chart_data['events']:
            lines.append(f'  {event.tick} = E "section {event.name}"')
        lines.append("}")
        
        # Note tracks
        for difficulty, notes in chart_data['notes'].items():
            lines.append(f"[{difficulty}]")
            lines.append("{")
            for note in notes:
                lines.append(f"  {note.tick} = N {note.fret} {note.sustain}")
            lines.append("}")
        
        return "\n".join(lines)
    
    def _format_song_ini(self, metadata: ChartMetadata) -> str:
        """Format metadata as a song.ini file."""
        lines = []
        lines.append("[song]")
        lines.append(f"name = {metadata.name}")
        lines.append(f"artist = {metadata.artist}")
        lines.append(f"album = {metadata.artist}")
        lines.append(f"genre = {metadata.genre}")
        lines.append(f"year = 2024")
        lines.append(f"charter = {metadata.charter}")
        lines.append(f"song_length = 0")
        lines.append(f"icon = {metadata.charter}")
        
        return "\n".join(lines)


def generate_chart_from_audio(audio_file: str, output_dir: str, 
                            config: Optional[ChartGenerationConfig] = None) -> Dict[str, Any]:
    """Convenience function to generate a chart from an audio file."""
    from ..audio_analysis.audio_processor import analyze_song
    
    # Analyze the audio
    analysis = analyze_song(audio_file)
    
    # Create generator
    generator = ChartGenerator(config)
    
    # Generate chart
    chart_data = generator.generate_chart(
        analysis['features'],
        analysis['beat_analysis'],
        analysis['onset_analysis'],
        {'name': 'Generated Song', 'artist': 'Unknown Artist'}
    )
    
    # Save chart
    generator.save_chart(chart_data, output_dir)
    
    return chart_data


if __name__ == "__main__":
    # Example usage
    config = ChartGenerationConfig(
        difficulty="expert",
        genre="rock",
        chart_style="technical"
    )
    
    generator = ChartGenerator(config)
    print("Chart generator initialized successfully!")