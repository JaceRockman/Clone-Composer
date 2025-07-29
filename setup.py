"""
Setup script for Clone Hero Chart Generator
"""

from setuptools import setup, find_packages
from pathlib import Path

# Read the README file
readme_path = Path(__file__).parent / "README.md"
long_description = readme_path.read_text(encoding="utf-8") if readme_path.exists() else ""

# Read requirements
requirements_path = Path(__file__).parent / "requirements.txt"
requirements = []
if requirements_path.exists():
    requirements = [line.strip() for line in requirements_path.read_text().splitlines() 
                   if line.strip() and not line.startswith("#")]

setup(
    name="clone-hero-chart-generator",
    version="1.0.0",
    author="Clone Composer Team",
    author_email="team@clonecomposer.com",
    description="AI-powered Clone Hero chart generation from audio files",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/yourusername/clone-hero-chart-generator",
    packages=find_packages(),
    classifiers=[
        "Development Status :: 3 - Alpha",
        "Intended Audience :: Developers",
        "Intended Audience :: End Users/Desktop",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Topic :: Multimedia :: Sound/Audio :: Analysis",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Software Development :: Libraries :: Python Modules",
    ],
    python_requires=">=3.8",
    install_requires=requirements,
    extras_require={
        "dev": [
            "pytest>=6.2.0",
            "pytest-cov>=2.12.0",
            "black>=21.0.0",
            "flake8>=3.9.0",
            "mypy>=0.910",
        ],
        "notebooks": [
            "jupyter>=1.0.0",
            "ipykernel>=6.0.0",
        ],
    },
    entry_points={
        "console_scripts": [
            "clone-composer=src.main:cli",
        ],
    },
    include_package_data=True,
    package_data={
        "": ["*.md", "*.txt", "*.ini", "*.chart"],
    },
    keywords=[
        "clone-hero",
        "guitar-hero",
        "rhythm-game",
        "audio-analysis",
        "music-generation",
        "machine-learning",
        "ai",
        "chart-generation",
    ],
    project_urls={
        "Bug Reports": "https://github.com/yourusername/clone-hero-chart-generator/issues",
        "Source": "https://github.com/yourusername/clone-hero-chart-generator",
        "Documentation": "https://github.com/yourusername/clone-hero-chart-generator#readme",
    },
)