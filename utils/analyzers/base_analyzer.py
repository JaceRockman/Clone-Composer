"""
Base analyzer class providing common functionality for all component analyzers.
"""

import os
import pickle
import numpy as np
from pathlib import Path
from typing import Any, Dict, Optional, Union
import json


class BaseAnalyzer:
    """Base class for all component analyzers."""
    
    def __init__(self):
        self.output_files = []
    
    def check_output_exists(self, folder_path: Union[str, Path], filename: str, extensions: list) -> bool:
        """
        Check if any output files already exist.
        
        Args:
            folder_path: Directory to check
            filename: Base filename without extension
            extensions: List of file extensions to check
            
        Returns:
            True if any output file exists, False otherwise
        """
        folder_path = Path(folder_path)
        for ext in extensions:
            if (folder_path / f"{filename}{ext}").exists():
                return True
        return False
    
    def prompt_override(self) -> bool:
        """
        Prompt user to override existing output files.
        
        Returns:
            True if user wants to override, False otherwise
        """
        while True:
            response = input("Output files already exist. Override? (y/n): ").lower().strip()
            if response in ['y', 'yes']:
                return True
            elif response in ['n', 'no']:
                return False
            else:
                print("Please enter 'y' or 'n'")
    
    def save_outputs(self, folder_path: Union[str, Path], filename: str, 
                    data: Any, metadata: Optional[Dict] = None) -> None:
        """
        Save analysis results as both .pkl and .txt files.
        
        Args:
            folder_path: Directory to save files
            filename: Base filename without extension
            data: Data to save
            metadata: Optional metadata to include
        """
        folder_path = Path(folder_path)
        folder_path.mkdir(parents=True, exist_ok=True)
        
        # Save as pickle file
        pkl_path = folder_path / f"{filename}.pkl"
        with open(pkl_path, 'wb') as f:
            pickle.dump(data, f)
        self.output_files.append(pkl_path)
        print(f"Saved pickle file: {pkl_path}")
        
        # Save as text file for human review
        txt_path = folder_path / f"{filename}.txt"
        with open(txt_path, 'w', encoding='utf-8') as f:
            f.write(f"Analysis Results for: {filename}\n")
            f.write("=" * 50 + "\n\n")
            
            if metadata:
                f.write("METADATA:\n")
                f.write("-" * 20 + "\n")
                for key, value in metadata.items():
                    f.write(f"{key}: {value}\n")
                f.write("\n")
            
            f.write("DATA SUMMARY:\n")
            f.write("-" * 20 + "\n")
            self._write_data_summary(f, data)
        
        self.output_files.append(txt_path)
        print(f"Saved text file: {txt_path}")
    
    def _write_data_summary(self, file, data: Any) -> None:
        """
        Write a human-readable summary of the data to the text file.
        Override this method in subclasses for specific data types.
        
        Args:
            file: File object to write to
            data: Data to summarize
        """
        if isinstance(data, dict):
            for key, value in data.items():
                if isinstance(value, (np.ndarray, list)):
                    file.write(f"{key}: {type(value).__name__} with shape/length {len(value)}\n")
                else:
                    file.write(f"{key}: {value}\n")
        else:
            file.write(f"Data type: {type(data).__name__}\n")
            if hasattr(data, '__len__'):
                file.write(f"Length: {len(data)}\n")
    
    def get_output_files(self) -> list:
        """Get list of output files created by this analyzer."""
        return self.output_files.copy()
