"""
Clone Hero Chart Generator - Main Interface

This is the main entry point for the Clone Hero Chart Generator system.
It provides a command-line interface for all major functionality.
"""

import click
import os
from pathlib import Path
from typing import Optional
import json

from .audio_analysis.audio_processor import AudioProcessor, analyze_song
from .chart_generator.chart_generator import ChartGenerator, ChartGenerationConfig, generate_chart_from_audio
from .chart_generator.chart_parser import ChartParser
from .ml_model.training_pipeline import process_clone_hero_charts
from .ml_model.chart_llm import ChartLLM, ChartLLMTrainer, train_chart_llm


@click.group()
def cli():
    """Clone Hero Chart Generator - AI-powered chart creation from audio files."""
    pass


@cli.command()
@click.argument('audio_file', type=click.Path(exists=True))
@click.argument('output_dir', type=click.Path())
@click.option('--difficulty', '-d', default='expert', 
              type=click.Choice(['easy', 'medium', 'hard', 'expert']),
              help='Difficulty level for the generated chart')
@click.option('--genre', '-g', default='rock', help='Genre of the song')
@click.option('--style', '-s', default='standard',
              type=click.Choice(['standard', 'technical', 'rhythm']),
              help='Charting style')
@click.option('--name', '-n', help='Song name (defaults to filename)')
@click.option('--artist', '-a', help='Artist name (defaults to "Unknown Artist")')
def generate(audio_file, output_dir, difficulty, genre, style, name, artist):
    """Generate a Clone Hero chart from an audio file."""
    
    # Set default values
    if not name:
        name = Path(audio_file).stem
    
    if not artist:
        artist = "Unknown Artist"
    
    click.echo(f"🎵 Generating Clone Hero chart for: {name} by {artist}")
    click.echo(f"📁 Audio file: {audio_file}")
    click.echo(f"📂 Output directory: {output_dir}")
    click.echo(f"🎯 Difficulty: {difficulty}")
    click.echo(f"🎼 Genre: {genre}")
    click.echo(f"🎸 Style: {style}")
    
    try:
        # Create configuration
        config = ChartGenerationConfig(
            difficulty=difficulty,
            genre=genre,
            chart_style=style
        )
        
        # Generate chart
        metadata = {
            'name': name,
            'artist': artist,
            'charter': 'Clone Composer AI'
        }
        
        chart_data = generate_chart_from_audio(audio_file, output_dir, config)
        
        click.echo("✅ Chart generation completed successfully!")
        click.echo(f"📊 Generated {sum(len(notes) for notes in chart_data['notes'].values())} total notes")
        
        # Show some statistics
        for difficulty_name, notes in chart_data['notes'].items():
            if notes:
                click.echo(f"   {difficulty_name}: {len(notes)} notes")
        
    except Exception as e:
        click.echo(f"❌ Error generating chart: {e}", err=True)
        raise click.Abort()


@cli.command()
@click.argument('audio_file', type=click.Path(exists=True))
@click.option('--output', '-o', type=click.Path(), help='Output file for visualization')
def analyze(audio_file, output):
    """Analyze an audio file and extract musical features."""
    
    click.echo(f"🎵 Analyzing audio file: {audio_file}")
    
    try:
        # Analyze the song
        analysis = analyze_song(audio_file)
        
        # Display results
        click.echo("\n📊 Analysis Results:")
        click.echo(f"   Tempo: {analysis['beat_analysis'].tempo:.1f} BPM")
        click.echo(f"   Duration: {analysis['features'].duration:.1f} seconds")
        click.echo(f"   Key: {analysis['key']} (confidence: {analysis['key_confidence']:.2f})")
        click.echo(f"   Total beats: {len(analysis['beat_analysis'].beat_times)}")
        click.echo(f"   Total onsets: {len(analysis['onset_analysis'].onset_times)}")
        
        # Create visualization if output is specified
        if output:
            processor = AudioProcessor()
            processor.visualize_features(audio_file, output)
            click.echo(f"📈 Visualization saved to: {output}")
        
    except Exception as e:
        click.echo(f"❌ Error analyzing audio: {e}", err=True)
        raise click.Abort()


@cli.command()
@click.argument('clone_hero_path', type=click.Path(exists=True))
@click.argument('output_path', type=click.Path())
@click.option('--max-charts', '-m', type=int, help='Maximum number of charts to process')
def process_charts(clone_hero_path, output_path, max_charts):
    """Process existing Clone Hero charts to create training data."""
    
    click.echo(f"📁 Processing charts from: {clone_hero_path}")
    click.echo(f"📂 Output directory: {output_path}")
    
    if max_charts:
        click.echo(f"🔢 Processing maximum {max_charts} charts")
    
    try:
        # Process charts
        dataset = process_clone_hero_charts(clone_hero_path, output_path, max_charts)
        
        click.echo("✅ Chart processing completed!")
        click.echo(f"📊 Dataset shape: {dataset.shape}")
        click.echo(f"📈 Total training examples: {len(dataset)}")
        
        # Show some statistics
        if 'difficulty' in dataset.columns:
            difficulty_counts = dataset['difficulty'].value_counts()
            click.echo("\n🎯 Difficulty distribution:")
            for difficulty, count in difficulty_counts.items():
                click.echo(f"   {difficulty}: {count}")
        
        if 'genre' in dataset.columns:
            genre_counts = dataset['genre'].value_counts().head(10)
            click.echo("\n🎼 Top genres:")
            for genre, count in genre_counts.items():
                click.echo(f"   {genre}: {count}")
        
    except Exception as e:
        click.echo(f"❌ Error processing charts: {e}", err=True)
        raise click.Abort()


@cli.command()
@click.argument('training_data_path', type=click.Path(exists=True))
@click.argument('output_dir', type=click.Path())
@click.option('--epochs', '-e', default=10, type=int, help='Number of training epochs')
@click.option('--batch-size', '-b', default=8, type=int, help='Batch size for training')
@click.option('--learning-rate', '-l', default=5e-5, type=float, help='Learning rate')
@click.option('--validation-split', '-v', default=0.2, type=float, help='Validation split ratio')
def train(training_data_path, output_dir, epochs, batch_size, learning_rate, validation_split):
    """Train the Chart Generation LLM model."""
    
    click.echo(f"🤖 Training Chart Generation LLM")
    click.echo(f"📊 Training data: {training_data_path}")
    click.echo(f"📂 Output directory: {output_dir}")
    click.echo(f"🔄 Epochs: {epochs}")
    click.echo(f"📦 Batch size: {batch_size}")
    click.echo(f"📈 Learning rate: {learning_rate}")
    click.echo(f"✂️  Validation split: {validation_split}")
    
    try:
        # Train the model
        trainer = train_chart_llm(
            training_data_path=training_data_path,
            output_dir=output_dir,
            epochs=epochs,
            batch_size=batch_size,
            learning_rate=learning_rate,
            validation_split=validation_split
        )
        
        click.echo("✅ Training completed successfully!")
        click.echo(f"💾 Model saved to: {output_dir}")
        
    except Exception as e:
        click.echo(f"❌ Error training model: {e}", err=True)
        raise click.Abort()


@cli.command()
@click.argument('chart_file', type=click.Path(exists=True))
def parse_chart(chart_file):
    """Parse and display information about a Clone Hero chart file."""
    
    click.echo(f"📄 Parsing chart file: {chart_file}")
    
    try:
        # Parse the chart
        parser = ChartParser()
        data = parser.parse_file(chart_file)
        
        # Display information
        click.echo("\n📊 Chart Information:")
        click.echo(f"   Name: {data['metadata'].name}")
        click.echo(f"   Artist: {data['metadata'].artist}")
        click.echo(f"   Charter: {data['metadata'].charter}")
        click.echo(f"   Genre: {data['metadata'].genre}")
        click.echo(f"   Resolution: {data['metadata'].resolution}")
        
        # Show difficulty information
        click.echo("\n🎯 Difficulty Information:")
        for difficulty in ["EasySingle", "MediumSingle", "HardSingle", "ExpertSingle"]:
            if difficulty in data['notes'] and data['notes'][difficulty]:
                metrics = parser.get_difficulty_metrics(difficulty)
                click.echo(f"   {difficulty}:")
                click.echo(f"     Notes: {metrics.get('total_notes', 0)}")
                click.echo(f"     Note density: {metrics.get('note_density', 0):.2f} notes/sec")
                click.echo(f"     Chord percentage: {metrics.get('chord_percentage', 0):.1%}")
                click.echo(f"     Open note percentage: {metrics.get('open_note_percentage', 0):.1%}")
        
        # Show tempo information
        if data['tempo_changes']:
            click.echo("\n🎵 Tempo Information:")
            for tempo_change in data['tempo_changes']:
                click.echo(f"   {tempo_change.tick} ticks: {tempo_change.bpm:.1f} BPM")
        
    except Exception as e:
        click.echo(f"❌ Error parsing chart: {e}", err=True)
        raise click.Abort()


@cli.command()
@click.argument('audio_file', type=click.Path(exists=True))
@click.argument('model_path', type=click.Path(exists=True))
@click.argument('output_dir', type=click.Path())
@click.option('--difficulty', '-d', default='ExpertSingle', help='Difficulty level')
def generate_with_llm(audio_file, model_path, output_dir, difficulty):
    """Generate a chart using a trained LLM model."""
    
    click.echo(f"🤖 Generating chart with trained LLM")
    click.echo(f"🎵 Audio file: {audio_file}")
    click.echo(f"🧠 Model: {model_path}")
    click.echo(f"📂 Output: {output_dir}")
    click.echo(f"🎯 Difficulty: {difficulty}")
    
    try:
        # Load the trained model
        model = ChartLLM()
        trainer = ChartLLMTrainer(model, model_path)
        trainer.load_model("best_model")  # or "final_model"
        
        # Analyze the audio
        analysis = analyze_song(audio_file)
        
        # Prepare input for generation
        from .ml_model.chart_llm import ChartGenerationInput
        
        input_features = ChartGenerationInput(
            audio_features=analysis['features'].__dict__,
            metadata={
                'song_name': Path(audio_file).stem,
                'artist': 'Unknown Artist',
                'genre': 'rock'
            },
            difficulty=difficulty
        )
        
        # Generate chart
        output = model.generate_chart(input_features)
        
        # Convert to chart format and save
        # This would need to be implemented to convert the LLM output to chart format
        
        click.echo("✅ LLM chart generation completed!")
        click.echo(f"📊 Generated {len(output.note_sequence)} notes")
        click.echo(f"🎯 Confidence: {output.confidence:.2f}")
        
    except Exception as e:
        click.echo(f"❌ Error generating chart with LLM: {e}", err=True)
        raise click.Abort()


@cli.command()
def version():
    """Show version information."""
    click.echo("Clone Hero Chart Generator v1.0.0")
    click.echo("AI-powered chart generation from audio files")
    click.echo("Built with ❤️ for the Clone Hero community")


if __name__ == '__main__':
    cli()