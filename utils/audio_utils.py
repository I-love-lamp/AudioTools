"""
Utility functions for audio processing and feature manipulation.
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler
from typing import Union, List, Dict, Tuple, Optional
import os
import json
import pickle
from datetime import datetime

def normalize_features(features: np.ndarray, 
                      method: str = 'standard',
                      scaler: Optional[object] = None) -> Tuple[np.ndarray, object]:
    """
    Normalize feature vectors using specified scaling method.
    
    Args:
        features (np.ndarray): Feature matrix (n_samples, n_features)
        method (str): Scaling method ('standard', 'minmax', 'robust')
        scaler (object, optional): Pre-fitted scaler object
        
    Returns:
        Tuple[np.ndarray, object]: Normalized features and fitted scaler
    """
    if features.ndim == 1:
        features = features.reshape(1, -1)
    
    if scaler is None:
        if method == 'standard':
            scaler = StandardScaler()
        elif method == 'minmax':
            scaler = MinMaxScaler()
        elif method == 'robust':
            scaler = RobustScaler()
        else:
            raise ValueError(f"Unknown scaling method: {method}")
        
        normalized_features = scaler.fit_transform(features)
    else:
        normalized_features = scaler.transform(features)
    
    return normalized_features, scaler

def remove_outliers(features: np.ndarray, 
                   method: str = 'iqr',
                   threshold: float = 1.5) -> Tuple[np.ndarray, np.ndarray]:
    """
    Remove outliers from feature matrix.
    
    Args:
        features (np.ndarray): Feature matrix (n_samples, n_features)
        method (str): Outlier detection method ('iqr', 'zscore')
        threshold (float): Threshold for outlier detection
        
    Returns:
        Tuple[np.ndarray, np.ndarray]: Cleaned features and outlier mask
    """
    if features.ndim == 1:
        features = features.reshape(1, -1)
    
    outlier_mask = np.zeros(features.shape[0], dtype=bool)
    
    if method == 'iqr':
        for col in range(features.shape[1]):
            Q1 = np.percentile(features[:, col], 25)
            Q3 = np.percentile(features[:, col], 75)
            IQR = Q3 - Q1
            lower_bound = Q1 - threshold * IQR
            upper_bound = Q3 + threshold * IQR
            
            col_outliers = (features[:, col] < lower_bound) | (features[:, col] > upper_bound)
            outlier_mask |= col_outliers
            
    elif method == 'zscore':
        z_scores = np.abs((features - np.mean(features, axis=0)) / np.std(features, axis=0))
        outlier_mask = np.any(z_scores > threshold, axis=1)
    
    else:
        raise ValueError(f"Unknown outlier detection method: {method}")
    
    clean_features = features[~outlier_mask]
    
    return clean_features, outlier_mask

def handle_missing_values(features: np.ndarray, 
                         method: str = 'mean') -> np.ndarray:
    """
    Handle missing values in feature matrix.
    
    Args:
        features (np.ndarray): Feature matrix with potential NaN values
        method (str): Imputation method ('mean', 'median', 'zero', 'drop')
        
    Returns:
        np.ndarray: Feature matrix with missing values handled
    """
    if not np.any(np.isnan(features)):
        return features
    
    if method == 'mean':
        col_means = np.nanmean(features, axis=0)
        inds = np.where(np.isnan(features))
        features[inds] = np.take(col_means, inds[1])
        
    elif method == 'median':
        col_medians = np.nanmedian(features, axis=0)
        inds = np.where(np.isnan(features))
        features[inds] = np.take(col_medians, inds[1])
        
    elif method == 'zero':
        features = np.nan_to_num(features, nan=0.0)
        
    elif method == 'drop':
        # Remove rows with any NaN values
        features = features[~np.any(np.isnan(features), axis=1)]
        
    else:
        raise ValueError(f"Unknown missing value method: {method}")
    
    return features

def validate_audio_file(file_path: str, 
                       supported_formats: List[str] = None) -> bool:
    """
    Validate if file is a supported audio format.
    
    Args:
        file_path (str): Path to audio file
        supported_formats (List[str]): List of supported file extensions
        
    Returns:
        bool: True if file is valid audio format
    """
    if supported_formats is None:
        supported_formats = ['.wav', '.mp3', '.flac', '.ogg', '.m4a']
    
    if not os.path.exists(file_path):
        return False
    
    file_ext = os.path.splitext(file_path)[1].lower()
    return file_ext in supported_formats

def get_audio_files_from_directory(directory: str, 
                                 supported_formats: List[str] = None,
                                 recursive: bool = True) -> List[str]:
    """
    Get list of audio files from directory.
    
    Args:
        directory (str): Directory path to search
        supported_formats (List[str]): List of supported file extensions
        recursive (bool): Whether to search subdirectories
        
    Returns:
        List[str]: List of audio file paths
    """
    if supported_formats is None:
        supported_formats = ['.wav', '.mp3', '.flac', '.ogg', '.m4a']
    
    audio_files = []
    
    if recursive:
        for root, dirs, files in os.walk(directory):
            for file in files:
                file_path = os.path.join(root, file)
                if validate_audio_file(file_path, supported_formats):
                    audio_files.append(file_path)
    else:
        for file in os.listdir(directory):
            file_path = os.path.join(directory, file)
            if os.path.isfile(file_path) and validate_audio_file(file_path, supported_formats):
                audio_files.append(file_path)
    
    return sorted(audio_files)

def save_features(features: np.ndarray,
                 feature_names: List[str],
                 output_path: str,
                 format: str = 'csv',
                 metadata: Optional[Dict] = None,
                 file_names: Optional[List[str]] = None) -> None:
    """
    Save features to file in specified format.
    
    Args:
        features (np.ndarray): Feature matrix
        feature_names (List[str]): List of feature names
        output_path (str): Output file path
        format (str): Output format ('csv', 'json', 'pickle')
        metadata (Dict, optional): Additional metadata to save
        file_names (List[str], optional): Original file names
    """
    if features.ndim == 1:
        features = features.reshape(1, -1)
    
    # Create directory if it doesn't exist
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    if format == 'csv':
        df = pd.DataFrame(features, columns=feature_names)
        if file_names is not None:
            df.insert(0, 'filename', file_names)
        df.to_csv(output_path, index=False)
        
    elif format == 'json':
        data = {
            'features': features.tolist(),
            'feature_names': feature_names,
            'metadata': metadata or {},
            'timestamp': datetime.now().isoformat()
        }
        if file_names is not None:
            data['file_names'] = file_names
            
        with open(output_path, 'w') as f:
            json.dump(data, f, indent=2)
            
    elif format == 'pickle':
        data = {
            'features': features,
            'feature_names': feature_names,
            'metadata': metadata or {},
            'timestamp': datetime.now(),
            'file_names': file_names
        }
        with open(output_path, 'wb') as f:
            pickle.dump(data, f)
            
    else:
        raise ValueError(f"Unsupported format: {format}")

def load_features(file_path: str) -> Dict:
    """
    Load features from saved file.
    
    Args:
        file_path (str): Path to saved features file
        
    Returns:
        Dict: Dictionary containing features and metadata
    """
    file_ext = os.path.splitext(file_path)[1].lower()
    
    if file_ext == '.csv':
        df = pd.read_csv(file_path)
        
        # Check if filename column exists
        if 'filename' in df.columns:
            file_names = df['filename'].tolist()
            features = df.drop('filename', axis=1).values
            feature_names = df.drop('filename', axis=1).columns.tolist()
        else:
            file_names = None
            features = df.values
            feature_names = df.columns.tolist()
            
        return {
            'features': features,
            'feature_names': feature_names,
            'file_names': file_names,
            'metadata': {}
        }
        
    elif file_ext == '.json':
        with open(file_path, 'r') as f:
            data = json.load(f)
        data['features'] = np.array(data['features'])
        return data
        
    elif file_ext == '.pkl' or file_ext == '.pickle':
        with open(file_path, 'rb') as f:
            data = pickle.load(f)
        return data
        
    else:
        raise ValueError(f"Unsupported file format: {file_ext}")

def calculate_feature_importance(features: np.ndarray,
                               labels: np.ndarray,
                               method: str = 'correlation') -> np.ndarray:
    """
    Calculate feature importance scores.
    
    Args:
        features (np.ndarray): Feature matrix
        labels (np.ndarray): Target labels
        method (str): Importance calculation method
        
    Returns:
        np.ndarray: Feature importance scores
    """
    if method == 'correlation':
        # Calculate absolute correlation with labels
        correlations = []
        for i in range(features.shape[1]):
            corr = np.abs(np.corrcoef(features[:, i], labels)[0, 1])
            correlations.append(corr if not np.isnan(corr) else 0.0)
        return np.array(correlations)
        
    elif method == 'variance':
        # Use feature variance as importance
        return np.var(features, axis=0)
        
    else:
        raise ValueError(f"Unknown importance method: {method}")

def create_feature_summary(features: np.ndarray,
                          feature_names: List[str]) -> pd.DataFrame:
    """
    Create a summary statistics DataFrame for features.
    
    Args:
        features (np.ndarray): Feature matrix
        feature_names (List[str]): List of feature names
        
    Returns:
        pd.DataFrame: Summary statistics
    """
    if features.ndim == 1:
        features = features.reshape(1, -1)
    
    summary_stats = {
        'mean': np.mean(features, axis=0),
        'std': np.std(features, axis=0),
        'min': np.min(features, axis=0),
        'max': np.max(features, axis=0),
        'median': np.median(features, axis=0),
        'q25': np.percentile(features, 25, axis=0),
        'q75': np.percentile(features, 75, axis=0)
    }
    
    df = pd.DataFrame(summary_stats, index=feature_names)
    return df