# Beat-Based Audio Analysis Approach

## Overview
Instead of using onset detection to find individual notes, this approach uses rhythm analysis to create a beat track and samples audio features at discrete beat-synchronized points. The Guitar Hero chart is similarly analyzed to show which features are active at those same beat points.

## Audio Processing Pipeline

### 1. Rhythm Analysis
- Extract beat track and tempo from audio
- Handle tempo changes and complex rhythms
- Generate consistent beat timing

### 2. Beat Grid Generation
- Create evenly-spaced time points based on beat divisions
- Options: 8th notes, 16th notes, 32nd notes
- Maintain consistent timing intervals

### 3. Feature Sampling
- Sample audio features at each beat grid point
- Methods:
  - Instantaneous sampling at exact beat points
  - Windowed averaging over beat intervals
  - Peak detection within beat windows

### 4. Feature Matrix Creation
- Build matrix with beat-synchronized features
- Each row = one beat point
- Features: F0, chroma, MFCC, energy, etc.

## Chart Processing Pipeline

### 1. Beat Synchronization
- Align Guitar Hero chart to the same beat track
- Ensure audio and chart use identical timing

### 2. Beat Grid Mapping
- Map chart events to nearest beat grid points
- Handle events that don't align perfectly with beats

### 3. Feature Encoding
- Encode which Guitar Hero features are active at each beat point
- Options:
  - Binary: Note active/inactive
  - Continuous: Note strength/velocity
  - Multi-hot: Multiple notes simultaneously

### 4. Target Matrix Creation
- Build target matrix with beat-synchronized chart features
- Each row = one beat point
- Features: Note types, Star Power, etc.

## Training Approach

### Input
- Audio features sampled at beat grid points
- Consistent timing intervals

### Output
- Guitar Hero features active at those same beat points
- Beat-synchronized chart representation

### Sequence Length
- Number of beat divisions per song section
- More predictable than onset-based approach

## Pros

### Musical Alignment
- Beat-synchronized data is more musically meaningful
- Captures rhythmic patterns that onset detection might miss
- Better handles syncopation and complex rhythms

### Consistent Timing
- Fixed time intervals between samples
- Eliminates timing jitter from onset detection
- More predictable sequence lengths

### Rich Context
- Can capture sustained notes and chord changes
- Better representation of musical structure
- Easier to learn rhythmic patterns

### Higher Token Count Benefits
- More training data per song
- Better for transformer-style models
- Can capture longer musical phrases

## Cons

### Information Loss
- May miss subtle note articulations
- Could blur rapid note sequences
- Less precise timing than onset detection

### Beat Detection Challenges
- Requires accurate tempo and beat tracking
- Complex songs with tempo changes are harder
- Beat detection errors propagate through entire pipeline

### Resolution Trade-offs
- Too coarse: miss important details
- Too fine: excessive token count
- Finding optimal beat division is non-trivial

### Chart Alignment Complexity
- Need precise beat synchronization between audio and chart
- Chart timing might not perfectly align with audio beats
- Requires robust alignment algorithms

## Key Decisions Needed

### Beat Division Strategy
- **16th notes**: Good balance of detail vs. token count
- **8th notes**: Fewer tokens, might miss details  
- **32nd notes**: More tokens, captures more detail

### Feature Sampling Method
- **Instantaneous**: Sample at exact beat points
- **Windowed**: Average features over beat intervals
- **Peak detection**: Find maximum values within beat windows

### Chart Encoding Strategy
- **Binary**: Note active/inactive at each beat
- **Continuous**: Note strength/velocity at each beat
- **Multi-hot**: Multiple notes can be active simultaneously

## Comparison with Current Onset-Based Approach

### Current Approach
- Uses onset detection to find individual notes
- Variable sequence lengths based on number of onsets
- More precise timing but less musical context

### Beat-Based Approach
- Uses beat grid for consistent sampling
- Fixed sequence lengths based on song duration
- More musical context but potential timing loss

## Implementation Considerations

### Beat Detection Library
- librosa.beat.beat_track()
- madmom.beat.BeatTrackingProcessor()
- Custom implementation for complex cases

### Alignment Strategy
- Dynamic time warping for tempo changes
- Beat grid interpolation
- Error handling for misaligned data

### Data Format
- Consistent beat-synchronized matrices
- Metadata for beat timing information
- Validation for alignment quality

## Next Steps

1. **Prototype Implementation**
   - Implement basic beat detection and grid generation
   - Test with simple songs first
   - Compare output quality with onset-based approach

2. **Alignment Testing**
   - Test beat synchronization between audio and charts
   - Measure alignment accuracy
   - Develop error handling strategies

3. **Feature Comparison**
   - Compare beat-based vs onset-based feature matrices
   - Analyze information content differences
   - Test training performance differences

4. **Hybrid Approach Investigation**
   - Consider combining both methods
   - Beat-based for structure, onset-based for precision
   - Fusion strategies for optimal results
