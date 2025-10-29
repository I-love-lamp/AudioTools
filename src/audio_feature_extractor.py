"""
Audio Feature Extractor

A comprehensive audio feature extraction system that extracts various 
audio features for machine learning and audio analysis applications.
"""

import librosa
import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple, Union
import warnings
import os

class AudioFeatureExtractor:
    """
    Comprehensive audio feature extraction class.
    
    This class provides methods to extract various audio features including:
    - MFCC (Mel-Frequency Cepstral Coefficients)
    - Spectral features (centroid, bandwidth, rolloff, flatness)
    - Chroma features
    - Tempo and rhythm features
    - Zero crossing rate
    - Harmonic and percussive components
    - Spectral contrast
    """
    
    def __init__(self, 
                 sample_rate: int = 22050,
                 hop_length: int = 512,
                 n_fft: int = 2048,
                 n_mfcc: int = 13,
                 n_chroma: int = 12):
        """
        Initialize the AudioFeatureExtractor.
        
        Args:
            sample_rate (int): Target sample rate for audio processing
            hop_length (int): Number of samples between successive frames
            n_fft (int): Length of the FFT window
            n_mfcc (int): Number of MFCC coefficients to extract
            n_chroma (int): Number of chroma bins
        """
        self.sample_rate = sample_rate
        self.hop_length = hop_length
        self.n_fft = n_fft
        self.n_mfcc = n_mfcc
        self.n_chroma = n_chroma
        
        # Feature names will be populated when features are extracted
        self._feature_names = []
        
    def load_audio(self, file_path: str, 
                   duration: Optional[float] = None,
                   offset: float = 0.0) -> Tuple[np.ndarray, int]:
        """
        Load audio file and return audio signal and sample rate.
        
        Args:
            file_path (str): Path to audio file
            duration (float, optional): Duration to load in seconds
            offset (float): Offset to start loading from in seconds
            
        Returns:
            Tuple[np.ndarray, int]: Audio signal and sample rate
        """
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"Audio file not found: {file_path}")
            
        try:
            audio, sr = librosa.load(file_path, 
                                   sr=self.sample_rate,
                                   duration=duration,
                                   offset=offset)
            return audio, sr
        except Exception as e:
            raise RuntimeError(f"Error loading audio file {file_path}: {str(e)}")
    
    def  extract_mfcc_features(self, audio: np.ndarray) -> Dict[str, float]:
        """
        Extract MFCC features from audio signal.
        
        Args:
            audio (np.ndarray): Audio signal
            
        Returns:
            Dict[str, float]: Dictionary of MFCC features
        """
        # Extract MFCCs
        mfccs = librosa.feature.mfcc(y=audio, 
                                   sr=self.sample_rate,
                                   n_mfcc=self.n_mfcc,
                                   hop_length=self.hop_length,
                                   n_fft=self.n_fft)
        
        features = {}
        
        # Statistical measures for each MFCC coefficient
        for i in range(self.n_mfcc):
            features[f'mfcc_{i}_mean'] = np.mean(mfccs[i])
            features[f'mfcc_{i}_std'] = np.std(mfccs[i])
            features[f'mfcc_{i}_max'] = np.max(mfccs[i])
            features[f'mfcc_{i}_min'] = np.min(mfccs[i])
        
        return features
    
    def extract_spectral_features(self, audio: np.ndarray) -> Dict[str, float]:
        """
        Extract spectral features from audio signal.
        
        Args:
            audio (np.ndarray): Audio signal
            
        Returns:
            Dict[str, float]: Dictionary of spectral features
        """
        features = {}
        
        # Spectral centroid
        spectral_centroids = librosa.feature.spectral_centroid(y=audio, 
                                                             sr=self.sample_rate,
                                                             hop_length=self.hop_length)[0]
        features['spectral_centroid_mean'] = np.mean(spectral_centroids)
        features['spectral_centroid_std'] = np.std(spectral_centroids)
        
        # Spectral bandwidth
        spectral_bandwidth = librosa.feature.spectral_bandwidth(y=audio,
                                                              sr=self.sample_rate,
                                                              hop_length=self.hop_length)[0]
        features['spectral_bandwidth_mean'] = np.mean(spectral_bandwidth)
        features['spectral_bandwidth_std'] = np.std(spectral_bandwidth)
        
        # Spectral rolloff
        spectral_rolloff = librosa.feature.spectral_rolloff(y=audio,
                                                          sr=self.sample_rate,
                                                          hop_length=self.hop_length)[0]
        features['spectral_rolloff_mean'] = np.mean(spectral_rolloff)
        features['spectral_rolloff_std'] = np.std(spectral_rolloff)
        
        # Spectral flatness
        spectral_flatness = librosa.feature.spectral_flatness(y=audio,
                                                            hop_length=self.hop_length)[0]
        features['spectral_flatness_mean'] = np.mean(spectral_flatness)
        features['spectral_flatness_std'] = np.std(spectral_flatness)
        
        return features
    
    def extract_chroma_features(self, audio: np.ndarray) -> Dict[str, float]:
        """
        Extract chroma features from audio signal.
        
        Args:
            audio (np.ndarray): Audio signal
            
        Returns:
            Dict[str, float]: Dictionary of chroma features
        """
        # Extract chroma features
        chroma = librosa.feature.chroma_stft(y=audio,
                                           sr=self.sample_rate,
                                           hop_length=self.hop_length,
                                           n_chroma=self.n_chroma)
        
        features = {}
        
        # Statistical measures for each chroma bin
        for i in range(self.n_chroma):
            features[f'chroma_{i}_mean'] = np.mean(chroma[i])
            features[f'chroma_{i}_std'] = np.std(chroma[i])
        
        return features
    
    def extract_rhythm_features(self, audio: np.ndarray) -> Dict[str, float]:
        """
        Extract rhythm and tempo features from audio signal.
        
        Args:
            audio (np.ndarray): Audio signal
            
        Returns:
            Dict[str, float]: Dictionary of rhythm features
        """
        features = {}
        
        # Tempo estimation
        tempo, beats = librosa.beat.beat_track(y=audio,
                                             sr=self.sample_rate,
                                             hop_length=self.hop_length)
        features['tempo'] = float(tempo)
        
        # Beat-related features
        if len(beats) > 1:
            beat_times = librosa.frames_to_time(beats, sr=self.sample_rate)
            beat_intervals = np.diff(beat_times)
            features['beat_interval_mean'] = np.mean(beat_intervals)
            features['beat_interval_std'] = np.std(beat_intervals)
        else:
            features['beat_interval_mean'] = 0.0
            features['beat_interval_std'] = 0.0
        
        return features
    
    def extract_zero_crossing_rate(self, audio: np.ndarray) -> Dict[str, float]:
        """
        Extract zero crossing rate features.
        
        Args:
            audio (np.ndarray): Audio signal
            
        Returns:
            Dict[str, float]: Dictionary of ZCR features
        """
        zcr = librosa.feature.zero_crossing_rate(audio, 
                                               hop_length=self.hop_length)[0]
        
        features = {
            'zcr_mean': np.mean(zcr),
            'zcr_std': np.std(zcr),
            'zcr_max': np.max(zcr),
            'zcr_min': np.min(zcr)
        }
        
        return features
    
    def extract_harmonic_percussive_features(self, audio: np.ndarray) -> Dict[str, float]:
        """
        Extract harmonic and percussive component features.
        
        Args:
            audio (np.ndarray): Audio signal
            
        Returns:
            Dict[str, float]: Dictionary of harmonic/percussive features
        """
        # Separate harmonic and percussive components
        harmonic, percussive = librosa.effects.hpss(audio)
        
        features = {}
        
        # Energy ratios
        harmonic_energy = np.sum(harmonic ** 2)
        percussive_energy = np.sum(percussive ** 2)
        total_energy = harmonic_energy + percussive_energy
        
        if total_energy > 0:
            features['harmonic_ratio'] = harmonic_energy / total_energy
            features['percussive_ratio'] = percussive_energy / total_energy
        else:
            features['harmonic_ratio'] = 0.0
            features['percussive_ratio'] = 0.0
        
        # RMS energy for each component
        features['harmonic_rms'] = np.sqrt(np.mean(harmonic ** 2))
        features['percussive_rms'] = np.sqrt(np.mean(percussive ** 2))
        
        return features
    
    def extract_spectral_contrast(self, audio: np.ndarray) -> Dict[str, float]:
        """
        Extract spectral contrast features.
        
        Args:
            audio (np.ndarray): Audio signal
            
        Returns:
            Dict[str, float]: Dictionary of spectral contrast features
        """
        contrast = librosa.feature.spectral_contrast(y=audio,
                                                   sr=self.sample_rate,
                                                   hop_length=self.hop_length)
        
        features = {}
        
        # Statistical measures for each contrast band
        for i in range(contrast.shape[0]):
            features[f'spectral_contrast_{i}_mean'] = np.mean(contrast[i])
            features[f'spectral_contrast_{i}_std'] = np.std(contrast[i])
        
        return features
    
    def extract_features(self, 
                        file_path: Optional[str] = None,
                        audio: Optional[np.ndarray] = None,
                        duration: Optional[float] = None,
                        offset: float = 0.0) -> np.ndarray:
        """
        Extract all audio features from file or audio signal.
        
        Args:
            file_path (str, optional): Path to audio file
            audio (np.ndarray, optional): Audio signal array
            duration (float, optional): Duration to load in seconds
            offset (float): Offset to start loading from in seconds
            
        Returns:
            np.ndarray: Feature vector
        """
        if file_path is not None:
            audio, _ = self.load_audio(file_path, duration, offset)
        elif audio is None:
            raise ValueError("Either file_path or audio signal must be provided")
        
        # Extract all feature types
        all_features = {}
        
        # MFCC features
        all_features.update(self.extract_mfcc_features(audio))
        
        # Spectral features
        all_features.update(self.extract_spectral_features(audio))
        
        # Chroma features
        all_features.update(self.extract_chroma_features(audio))
        
        # Rhythm features
        all_features.update(self.extract_rhythm_features(audio))
        
        # Zero crossing rate
        all_features.update(self.extract_zero_crossing_rate(audio))
        
        # Harmonic/percussive features
        all_features.update(self.extract_harmonic_percussive_features(audio))
        
        # Spectral contrast
        all_features.update(self.extract_spectral_contrast(audio))
        
        # Store feature names for later reference
        self._feature_names = list(all_features.keys())
        
        # Convert to numpy array
        feature_vector = np.array(list(all_features.values()))
        
        return feature_vector
    
    def get_feature_names(self) -> List[str]:
        """
        Get the names of all extracted features.
        
        Returns:
            List[str]: List of feature names
        """
        return self._feature_names.copy()
    
    def extract_features_batch(self, 
                              file_paths: List[str],
                              duration: Optional[float] = None,
                              offset: float = 0.0) -> Tuple[np.ndarray, List[str]]:
        """
        Extract features from multiple audio files.
        
        Args:
            file_paths (List[str]): List of audio file paths
            duration (float, optional): Duration to load in seconds
            offset (float): Offset to start loading from in seconds
            
        Returns:
            Tuple[np.ndarray, List[str]]: Feature matrix and feature names
        """
        features_list = []
        
        for file_path in file_paths:
            try:
                features = self.extract_features(file_path, duration=duration, offset=offset)
                features_list.append(features)
            except Exception as e:
                print(f"Warning: Could not process {file_path}: {str(e)}")
                continue
        
        if not features_list:
            raise RuntimeError("No audio files could be processed successfully")
        
        feature_matrix = np.vstack(features_list)
        
        return feature_matrix, self.get_feature_names()
    
    def save_features_csv(self, 
                         features: np.ndarray, 
                         output_path: str,
                         file_names: Optional[List[str]] = None) -> None:
        """
        Save extracted features to CSV file.
        
        Args:
            features (np.ndarray): Feature matrix
            output_path (str): Output CSV file path
            file_names (List[str], optional): List of file names for each row
        """
        feature_names = self.get_feature_names()
        
        if features.ndim == 1:
            features = features.reshape(1, -1)
        
        df = pd.DataFrame(features, columns=feature_names)
        
        if file_names is not None:
            df.insert(0, 'filename', file_names)
        
        df.to_csv(output_path, index=False)
        print(f"Features saved to {output_path}")