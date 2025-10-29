"""
Configuration settings for the Audio Feature Extractor.
"""

# Audio processing parameters
AUDIO_CONFIG = {
    'sample_rate': 22050,
    'hop_length': 512,
    'n_fft': 2048,
    'n_mfcc': 13,
    'n_chroma': 12,
    'window': 'hann',
    'center': True,
    'pad_mode': 'reflect'
}

# Feature extraction settings
FEATURE_CONFIG = {
    'extract_mfcc': True,
    'extract_spectral': True,
    'extract_chroma': True,
    'extract_rhythm': True,
    'extract_zcr': True,
    'extract_harmonic_percussive': True,
    'extract_spectral_contrast': True,
    'normalize_features': False,
    'feature_scaling': 'standard'  # 'standard', 'minmax', 'robust', or None
}

# File processing settings
FILE_CONFIG = {
    'supported_formats': ['.wav', '.mp3', '.flac', '.ogg', '.m4a'],
    'max_duration': None,  # Maximum duration in seconds, None for no limit
    'default_offset': 0.0,
    'batch_size': 32,
    'n_jobs': 1  # Number of parallel jobs for batch processing
}

# Output settings
OUTPUT_CONFIG = {
    'save_format': 'csv',  # 'csv', 'json', 'pickle'
    'precision': 6,  # Decimal places for floating point values
    'include_metadata': True,
    'timestamp_format': '%Y%m%d_%H%M%S'
}