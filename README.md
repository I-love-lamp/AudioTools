# Audio Stem Separator

A comprehensive audio feature extraction system for audio analysis and machine learning applications.

## Features

- Extract MFCC (Mel-Frequency Cepstral Coefficients)
- Spectral features (centroid, bandwidth, rolloff)
- Chroma features
- Tempo and rhythm analysis
- Zero crossing rate
- Harmonic and percussive component separation
- Spectral contrast
- Configurable feature extraction pipeline

## Installation

```bash
pip install -r requirements.txt
```

## Quick Start

```python
from src.audio_feature_extractor import AudioFeatureExtractor

# Initialize the extractor
extractor = AudioFeatureExtractor()

# Extract features from an audio file
features = extractor.extract_features('path/to/audio.wav')

# Get feature names
feature_names = extractor.get_feature_names()

print(f"Extracted {len(features)} features")
```

## Project Structure

```
AudioStepSeparator/
├── src/                    # Source code
├── models/                 # Trained models
├── utils/                  # Utility functions
├── config/                 # Configuration files
├── examples/               # Example scripts
└── requirements.txt        # Dependencies
```