"""
Data processing for training the audio-to-chart model.
"""

import pickle
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import librosa


class AudioChartDataset(Dataset):
    """Dataset for audio features to chart mapping."""
    
    def __init__(self, 
                 audio_features: List[Dict[str, np.ndarray]],
                 chart_features: List[Dict[str, np.ndarray]],
                 sequence_length: int = 100,
                 audio_feature_dim: int = 512,
                 chart_feature_dim: int = 12):  # 6 frets + 6 other features
        """
        Initialize dataset.
        
        Args:
            audio_features: List of audio feature dictionaries
            chart_features: List of chart feature dictionaries
            sequence_length: Length of sequences for training
            audio_feature_dim: Dimension of audio features
            chart_feature_dim: Dimension of chart features
        """
        self.audio_features = audio_features
        self.chart_features = chart_features
        self.sequence_length = sequence_length
        self.audio_feature_dim = audio_feature_dim
        self.chart_feature_dim = chart_feature_dim
        
        # Process and align data
        self.sequences = self._create_sequences()
        
    def _create_sequences(self) -> List[Tuple[torch.Tensor, torch.Tensor]]:
        """Create aligned sequences of audio and chart features."""
        sequences = []
        
        for audio_feat, chart_feat in zip(self.audio_features, self.chart_features):
            # Align audio and chart features by time
            audio_seq, chart_seq = self._align_features(audio_feat, chart_feat)
            
            # Create sliding window sequences
            for i in range(0, len(audio_seq) - self.sequence_length + 1, self.sequence_length // 2):
                audio_window = audio_seq[i:i + self.sequence_length]
                chart_window = chart_seq[i:i + self.sequence_length]
                
                if len(audio_window) == self.sequence_length and len(chart_window) == self.sequence_length:
                    sequences.append((
                        torch.FloatTensor(audio_window),
                        torch.FloatTensor(chart_window)
                    ))
        
        return sequences
    
    def _align_features(self, audio_feat: Dict[str, np.ndarray], 
                       chart_feat: Dict[str, np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
        """Align audio and chart features by time."""
        # Get time steps from both features
        audio_time_steps = self._get_audio_time_steps(audio_feat)
        chart_time_steps = chart_feat.get('time_steps', np.array([]))
        
        if len(chart_time_steps) == 0:
            raise ValueError("Chart features missing time_steps")
        
        # Find common time range
        min_time = max(audio_time_steps[0], chart_time_steps[0])
        max_time = min(audio_time_steps[-1], chart_time_steps[-1])
        
        # Create common time grid (use chart time resolution)
        time_resolution = chart_time_steps[1] - chart_time_steps[0] if len(chart_time_steps) > 1 else 0.1
        common_time_steps = np.arange(min_time, max_time, time_resolution)
        
        # Interpolate audio features to common time grid
        audio_features_aligned = self._interpolate_audio_features(
            audio_feat, audio_time_steps, common_time_steps
        )
        
        # Interpolate chart features to common time grid
        chart_features_aligned = self._interpolate_chart_features(
            chart_feat, chart_time_steps, common_time_steps
        )
        
        return audio_features_aligned, chart_features_aligned
    
    def _get_audio_time_steps(self, audio_feat: Dict[str, np.ndarray]) -> np.ndarray:
        """Get time steps for audio features."""
        # Assume features are extracted with consistent hop_length
        hop_length = 512  # Default from feature extractor
        sample_rate = audio_feat.get('sample_rate', 22050)
        n_frames = audio_feat.get('n_frames', 0)
        
        if n_frames > 0:
            return np.arange(n_frames) * hop_length / sample_rate
        else:
            # Fallback: use length of first feature array
            for key, value in audio_feat.items():
                if isinstance(value, np.ndarray) and value.ndim >= 1:
                    return np.arange(len(value)) * hop_length / sample_rate
            
            return np.array([0.0])
    
    def _interpolate_audio_features(self, audio_feat: Dict[str, np.ndarray],
                                  original_times: np.ndarray,
                                  target_times: np.ndarray) -> np.ndarray:
        """Interpolate audio features to target time grid."""
        # Select and combine relevant audio features
        feature_arrays = []
        
        # Spectral features (1D)
        for key in ['spectral_centroid', 'spectral_rolloff', 'spectral_bandwidth', 'zero_crossing_rate']:
            if key in audio_feat:
                feat = audio_feat[key]
                if feat.ndim == 1:
                    # Ensure we have the minimum length between times and features
                    min_len = min(len(original_times), len(feat))
                    if min_len > 0:
                        # Use only the overlapping portion
                        times_to_use = original_times[:min_len]
                        feat_to_use = feat[:min_len]
                        # Interpolate to target times
                        interp_feat = np.interp(target_times, times_to_use, feat_to_use)
                        feature_arrays.append(interp_feat.reshape(-1, 1))
        
        # MFCC features (2D)
        if 'mfcc' in audio_feat:
            mfcc = audio_feat['mfcc']
            if mfcc.ndim == 2:
                # Ensure we have matching lengths
                min_len = min(len(original_times), mfcc.shape[1])
                if min_len > 0:
                    times_to_use = original_times[:min_len]
                    interp_mfcc = []
                    for i in range(mfcc.shape[0]):
                        mfcc_coeff = mfcc[i][:min_len]
                        interp_coeff = np.interp(target_times, times_to_use, mfcc_coeff)
                        interp_mfcc.append(interp_coeff)
                    feature_arrays.append(np.array(interp_mfcc).T)
        
        # Chroma features (2D)
        if 'chroma' in audio_feat:
            chroma = audio_feat['chroma']
            if chroma.ndim == 2:
                min_len = min(len(original_times), chroma.shape[1])
                if min_len > 0:
                    times_to_use = original_times[:min_len]
                    interp_chroma = []
                    for i in range(chroma.shape[0]):
                        chroma_coeff = chroma[i][:min_len]
                        interp_coeff = np.interp(target_times, times_to_use, chroma_coeff)
                        interp_chroma.append(interp_coeff)
                    feature_arrays.append(np.array(interp_chroma).T)
        
        # Spectral contrast (2D)
        if 'spectral_contrast' in audio_feat:
            contrast = audio_feat['spectral_contrast']
            if contrast.ndim == 2:
                min_len = min(len(original_times), contrast.shape[1])
                if min_len > 0:
                    times_to_use = original_times[:min_len]
                    interp_contrast = []
                    for i in range(contrast.shape[0]):
                        contrast_coeff = contrast[i][:min_len]
                        interp_coeff = np.interp(target_times, times_to_use, contrast_coeff)
                        interp_contrast.append(interp_coeff)
                    feature_arrays.append(np.array(interp_contrast).T)
        
        # Onset strength (1D)
        if 'onset_strength' in audio_feat:
            onset = audio_feat['onset_strength']
            if onset.ndim == 1:
                min_len = min(len(original_times), len(onset))
                if min_len > 0:
                    times_to_use = original_times[:min_len]
                    onset_to_use = onset[:min_len]
                    interp_onset = np.interp(target_times, times_to_use, onset_to_use)
                    feature_arrays.append(interp_onset.reshape(-1, 1))
        
        # Combine all features
        if feature_arrays:
            combined_features = np.concatenate(feature_arrays, axis=1)
            
            # Pad or truncate to target dimension
            if combined_features.shape[1] < self.audio_feature_dim:
                padding = np.zeros((combined_features.shape[0], 
                                  self.audio_feature_dim - combined_features.shape[1]))
                combined_features = np.concatenate([combined_features, padding], axis=1)
            elif combined_features.shape[1] > self.audio_feature_dim:
                combined_features = combined_features[:, :self.audio_feature_dim]
            
            return combined_features
        else:
            # Return zeros if no features found
            return np.zeros((len(target_times), self.audio_feature_dim))
    
    def _interpolate_chart_features(self, chart_feat: Dict[str, np.ndarray],
                                  original_times: np.ndarray,
                                  target_times: np.ndarray) -> np.ndarray:
        """Interpolate chart features to target time grid."""
        feature_arrays = []
        
        # Note density
        if 'note_density' in chart_feat:
            density = np.interp(target_times, original_times, chart_feat['note_density'])
            feature_arrays.append(density.reshape(-1, 1))
        
        # Fret distribution (6 frets: 5 colored + 1 open)
        if 'fret_distribution' in chart_feat:
            fret_dist = chart_feat['fret_distribution']
            if fret_dist.ndim == 2 and fret_dist.shape[1] == 6:
                interp_frets = []
                for i in range(6):
                    interp_fret = np.interp(target_times, original_times, fret_dist[:, i])
                    interp_frets.append(interp_fret)
                feature_arrays.append(np.array(interp_frets).T)
        
        # Other chart features
        for key in ['note_velocity', 'chord_complexity', 'sustained_notes', 'fret_transitions']:
            if key in chart_feat:
                feat = np.interp(target_times, original_times, chart_feat[key])
                feature_arrays.append(feat.reshape(-1, 1))
        
        # Combine all features
        if feature_arrays:
            combined_features = np.concatenate(feature_arrays, axis=1)
            
            # Ensure correct dimension
            if combined_features.shape[1] != self.chart_feature_dim:
                if combined_features.shape[1] < self.chart_feature_dim:
                    padding = np.zeros((combined_features.shape[0], 
                                      self.chart_feature_dim - combined_features.shape[1]))
                    combined_features = np.concatenate([combined_features, padding], axis=1)
                else:
                    combined_features = combined_features[:, :self.chart_feature_dim]
            
            return combined_features
        else:
            return np.zeros((len(target_times), self.chart_feature_dim))
    
    def __len__(self) -> int:
        return len(self.sequences)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.sequences[idx]


class DataProcessor:
    """Process training data for the audio-to-chart model."""
    
    def __init__(self, data_dir: Union[str, Path]):
        """
        Initialize data processor.
        
        Args:
            data_dir: Directory containing training data
        """
        self.data_dir = Path(data_dir)
        self.audio_scaler = StandardScaler()
        self.chart_scaler = StandardScaler()
    
    def load_training_data(self) -> Tuple[List[Dict], List[Dict]]:
        """
        Load all audio and chart features from training data directory.
        
        Returns:
            Tuple of (audio_features_list, chart_features_list)
        """
        audio_features_list = []
        chart_features_list = []
        
        # Find all feature files
        audio_feature_files = list(self.data_dir.rglob("*_guitar_stem_features.pkl"))
        chart_feature_files = list(self.data_dir.rglob("*_chart_features.pkl"))
        
        print(f"Found {len(audio_feature_files)} audio feature files")
        print(f"Found {len(chart_feature_files)} chart feature files")
        
        # Match audio and chart features by song
        matched_pairs = self._match_feature_files(audio_feature_files, chart_feature_files)
        
        print(f"Matched {len(matched_pairs)} audio-chart pairs")
        
        for audio_file, chart_file in matched_pairs:
            try:
                # Load audio features
                with open(audio_file, 'rb') as f:
                    audio_features = pickle.load(f)
                
                # Load chart features
                with open(chart_file, 'rb') as f:
                    chart_features = pickle.load(f)
                
                audio_features_list.append(audio_features)
                chart_features_list.append(chart_features)
                
            except Exception as e:
                print(f"Error loading features from {audio_file} or {chart_file}: {e}")
        
        return audio_features_list, chart_features_list
    
    def _match_feature_files(self, audio_files: List[Path], 
                           chart_files: List[Path]) -> List[Tuple[Path, Path]]:
        """Match audio and chart feature files by directory (they should be in the same folder)."""
        matched_pairs = []
        
        # Group files by their parent directory
        audio_by_dir = {}
        for audio_file in audio_files:
            parent_dir = audio_file.parent
            audio_by_dir[parent_dir] = audio_file
        
        chart_by_dir = {}
        for chart_file in chart_files:
            parent_dir = chart_file.parent
            chart_by_dir[parent_dir] = chart_file
        
        # Match files in the same directory
        for directory in audio_by_dir:
            if directory in chart_by_dir:
                matched_pairs.append((audio_by_dir[directory], chart_by_dir[directory]))
        
        return matched_pairs
    
    def create_dataset(self, audio_features_list: List[Dict], 
                      chart_features_list: List[Dict],
                      sequence_length: int = 100,
                      test_size: float = 0.2,
                      random_state: int = 42) -> Tuple[AudioChartDataset, AudioChartDataset]:
        """
        Create train and test datasets.
        
        Args:
            audio_features_list: List of audio feature dictionaries
            chart_features_list: List of chart feature dictionaries
            sequence_length: Length of sequences for training
            test_size: Fraction of data to use for testing
            random_state: Random seed
            
        Returns:
            Tuple of (train_dataset, test_dataset)
        """
        # Split data
        train_audio, test_audio, train_chart, test_chart = train_test_split(
            audio_features_list, chart_features_list, 
            test_size=test_size, random_state=random_state
        )
        
        # Create datasets
        train_dataset = AudioChartDataset(
            train_audio, train_chart, sequence_length=sequence_length
        )
        
        test_dataset = AudioChartDataset(
            test_audio, test_chart, sequence_length=sequence_length
        )
        
        return train_dataset, test_dataset
    
    def create_dataloaders(self, train_dataset: AudioChartDataset,
                          test_dataset: AudioChartDataset,
                          batch_size: int = 32,
                          num_workers: int = 4) -> Tuple[DataLoader, DataLoader]:
        """
        Create data loaders for training.
        
        Args:
            train_dataset: Training dataset
            test_dataset: Test dataset
            batch_size: Batch size
            num_workers: Number of worker processes
            
        Returns:
            Tuple of (train_loader, test_loader)
        """
        train_loader = DataLoader(
            train_dataset, 
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=torch.cuda.is_available()
        )
        
        test_loader = DataLoader(
            test_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=torch.cuda.is_available()
        )
        
        return train_loader, test_loader


def prepare_training_data(data_dir: Union[str, Path], 
                         sequence_length: int = 100,
                         batch_size: int = 32,
                         test_size: float = 0.2) -> Tuple[DataLoader, DataLoader]:
    """
    Prepare training data from directory.
    
    Args:
        data_dir: Directory containing training data
        sequence_length: Length of sequences for training
        batch_size: Batch size
        test_size: Fraction of data to use for testing
        
    Returns:
        Tuple of (train_loader, test_loader)
    """
    processor = DataProcessor(data_dir)
    
    # Load data
    print("Loading training data...")
    audio_features, chart_features = processor.load_training_data()
    
    if len(audio_features) == 0:
        raise ValueError(f"No training data found in {data_dir}")
    
    # Create datasets
    print("Creating datasets...")
    train_dataset, test_dataset = processor.create_dataset(
        audio_features, chart_features, 
        sequence_length=sequence_length,
        test_size=test_size
    )
    
    print(f"Train dataset size: {len(train_dataset)}")
    print(f"Test dataset size: {len(test_dataset)}")
    
    # Create data loaders
    train_loader, test_loader = processor.create_dataloaders(
        train_dataset, test_dataset, batch_size=batch_size
    )
    
    return train_loader, test_loader


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) != 2:
        print("Usage: python data_processor.py <data_directory>")
        sys.exit(1)
    
    data_directory = sys.argv[1]
    
    try:
        train_loader, test_loader = prepare_training_data(data_directory)
        print(f"Successfully prepared data loaders:")
        print(f"  Train batches: {len(train_loader)}")
        print(f"  Test batches: {len(test_loader)}")
        
        # Test loading a batch
        for batch_idx, (audio_batch, chart_batch) in enumerate(train_loader):
            print(f"  Sample batch shape - Audio: {audio_batch.shape}, Chart: {chart_batch.shape}")
            break
            
    except Exception as e:
        print(f"Error preparing training data: {e}")
        sys.exit(1)
