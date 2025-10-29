"""
Advanced audio feature extractor with ML capabilities.

This module extends the basic AudioFeatureExtractor with machine learning
features including feature selection, dimensionality reduction, and 
classification capabilities.
"""

import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'utils'))

from audio_feature_extractor import AudioFeatureExtractor
from audio_utils import normalize_features, remove_outliers, handle_missing_values
import numpy as np
from typing import Dict, List, Optional, Tuple, Union

class MLAudioFeatureExtractor(AudioFeatureExtractor):
    """
    Advanced audio feature extractor with machine learning capabilities.
    
    Extends the base AudioFeatureExtractor with additional functionality:
    - Automatic feature normalization
    - Outlier detection and removal
    - Feature selection
    - Dimensionality reduction
    - Classification pipeline integration
    """
    
    def __init__(self, 
                 sample_rate: int = 22050,
                 hop_length: int = 512,
                 n_fft: int = 2048,
                 n_mfcc: int = 13,
                 n_chroma: int = 12,
                 normalize: bool = True,
                 normalization_method: str = 'standard'):
        """
        Initialize the ML-enhanced AudioFeatureExtractor.
        
        Args:
            sample_rate (int): Target sample rate for audio processing
            hop_length (int): Number of samples between successive frames
            n_fft (int): Length of the FFT window
            n_mfcc (int): Number of MFCC coefficients to extract
            n_chroma (int): Number of chroma bins
            normalize (bool): Whether to normalize features automatically
            normalization_method (str): Normalization method ('standard', 'minmax', 'robust')
        """
        super().__init__(sample_rate, hop_length, n_fft, n_mfcc, n_chroma)
        
        self.normalize = normalize
        self.normalization_method = normalization_method
        self.scaler = None
        self.feature_selector = None
        self.selected_features = None
        
    def extract_features(self, 
                        file_path: Optional[str] = None,
                        audio: Optional[np.ndarray] = None,
                        duration: Optional[float] = None,
                        offset: float = 0.0,
                        apply_preprocessing: bool = True) -> np.ndarray:
        """
        Extract features with optional preprocessing.
        
        Args:
            file_path (str, optional): Path to audio file
            audio (np.ndarray, optional): Audio signal array
            duration (float, optional): Duration to load in seconds
            offset (float): Offset to start loading from in seconds
            apply_preprocessing (bool): Whether to apply normalization and cleaning
            
        Returns:
            np.ndarray: Processed feature vector
        """
        # Extract base features
        features = super().extract_features(file_path, audio, duration, offset)
        
        if apply_preprocessing:
            features = features.reshape(1, -1)
            
            # Handle missing values
            features = handle_missing_values(features, method='mean')
            
            # Normalize if requested
            if self.normalize:
                if self.scaler is None:
                    features, self.scaler = normalize_features(features, self.normalization_method)
                else:
                    features, _ = normalize_features(features, self.normalization_method, self.scaler)
            
            # Apply feature selection if configured
            if self.feature_selector is not None and self.selected_features is not None:
                features = features[:, self.selected_features]
            
            features = features.flatten()
        
        return features
    
    def fit_preprocessing(self, 
                         feature_matrix: np.ndarray,
                         remove_outliers_flag: bool = True,
                         outlier_method: str = 'iqr',
                         outlier_threshold: float = 1.5) -> np.ndarray:
        """
        Fit preprocessing steps on a feature matrix.
        
        Args:
            feature_matrix (np.ndarray): Feature matrix (n_samples, n_features)
            remove_outliers_flag (bool): Whether to remove outliers
            outlier_method (str): Outlier detection method
            outlier_threshold (float): Outlier threshold
            
        Returns:
            np.ndarray: Cleaned and processed feature matrix
        """
        processed_features = feature_matrix.copy()
        
        # Handle missing values
        processed_features = handle_missing_values(processed_features, method='mean')
        
        # Remove outliers
        if remove_outliers_flag:
            processed_features, outlier_mask = remove_outliers(
                processed_features, outlier_method, outlier_threshold
            )
            print(f"Removed {np.sum(outlier_mask)} outlier samples")
        
        # Fit normalization
        if self.normalize:
            processed_features, self.scaler = normalize_features(
                processed_features, self.normalization_method
            )
        
        return processed_features
    
    def select_features(self, 
                       feature_matrix: np.ndarray,
                       labels: Optional[np.ndarray] = None,
                       method: str = 'variance',
                       n_features: int = 50) -> np.ndarray:
        """
        Perform feature selection.
        
        Args:
            feature_matrix (np.ndarray): Feature matrix
            labels (np.ndarray, optional): Target labels for supervised selection
            method (str): Selection method ('variance', 'correlation', 'mutual_info')
            n_features (int): Number of features to select
            
        Returns:
            np.ndarray: Selected feature matrix
        """
        try:
            from sklearn.feature_selection import (
                VarianceThreshold, SelectKBest, f_classif, mutual_info_classif
            )
        except ImportError:
            print("Warning: scikit-learn not available. Skipping feature selection.")
            return feature_matrix
        
        if method == 'variance':
            # Remove low-variance features
            selector = VarianceThreshold(threshold=0.01)
            selected_features_matrix = selector.fit_transform(feature_matrix)
            self.selected_features = selector.get_support(indices=True)
            
        elif method == 'correlation' and labels is not None:
            # Select features based on correlation with labels
            selector = SelectKBest(score_func=f_classif, k=min(n_features, feature_matrix.shape[1]))
            selected_features_matrix = selector.fit_transform(feature_matrix, labels)
            self.selected_features = selector.get_support(indices=True)
            
        elif method == 'mutual_info' and labels is not None:
            # Select features based on mutual information
            selector = SelectKBest(score_func=mutual_info_classif, k=min(n_features, feature_matrix.shape[1]))
            selected_features_matrix = selector.fit_transform(feature_matrix, labels)
            self.selected_features = selector.get_support(indices=True)
            
        else:
            print(f"Warning: Unknown selection method '{method}' or missing labels. No selection applied.")
            return feature_matrix
        
        self.feature_selector = selector
        print(f"Selected {selected_features_matrix.shape[1]} features using {method} method")
        
        return selected_features_matrix
    
    def reduce_dimensions(self, 
                         feature_matrix: np.ndarray,
                         method: str = 'pca',
                         n_components: int = 20) -> np.ndarray:
        """
        Apply dimensionality reduction.
        
        Args:
            feature_matrix (np.ndarray): Feature matrix
            method (str): Reduction method ('pca', 'ica', 'tsne')
            n_components (int): Number of components to keep
            
        Returns:
            np.ndarray: Reduced feature matrix
        """
        try:
            if method == 'pca':
                from sklearn.decomposition import PCA
                reducer = PCA(n_components=n_components)
            elif method == 'ica':
                from sklearn.decomposition import FastICA
                reducer = FastICA(n_components=n_components, random_state=42)
            elif method == 'tsne':
                from sklearn.manifold import TSNE
                reducer = TSNE(n_components=min(n_components, 3), random_state=42)
            else:
                raise ValueError(f"Unknown reduction method: {method}")
                
        except ImportError:
            print("Warning: scikit-learn not available. Skipping dimensionality reduction.")
            return feature_matrix
        
        reduced_features = reducer.fit_transform(feature_matrix)
        print(f"Reduced dimensions from {feature_matrix.shape[1]} to {reduced_features.shape[1]} using {method}")
        
        return reduced_features
    
    def get_selected_feature_names(self) -> List[str]:
        """
        Get names of selected features after feature selection.
        
        Returns:
            List[str]: Names of selected features
        """
        all_names = self.get_feature_names()
        
        if self.selected_features is not None:
            return [all_names[i] for i in self.selected_features]
        else:
            return all_names
    
    def create_ml_pipeline(self, 
                          feature_matrix: np.ndarray,
                          labels: np.ndarray,
                          test_size: float = 0.2,
                          classifier_type: str = 'random_forest') -> Dict:
        """
        Create a complete ML pipeline for audio classification.
        
        Args:
            feature_matrix (np.ndarray): Feature matrix
            labels (np.ndarray): Target labels
            test_size (float): Fraction of data for testing
            classifier_type (str): Type of classifier to use
            
        Returns:
            Dict: Results including model, scores, and predictions
        """
        try:
            from sklearn.model_selection import train_test_split
            from sklearn.ensemble import RandomForestClassifier
            from sklearn.svm import SVC
            from sklearn.linear_model import LogisticRegression
            from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
        except ImportError:
            print("Warning: scikit-learn not available. Cannot create ML pipeline.")
            return {}
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            feature_matrix, labels, test_size=test_size, random_state=42, stratify=labels
        )
        
        # Fit preprocessing on training data
        X_train_processed = self.fit_preprocessing(X_train)
        
        # Apply same preprocessing to test data
        X_test_processed = X_test.copy()
        X_test_processed = handle_missing_values(X_test_processed, method='mean')
        
        if self.normalize and self.scaler is not None:
            X_test_processed, _ = normalize_features(X_test_processed, self.normalization_method, self.scaler)
        
        # Feature selection
        if len(np.unique(y_train)) > 1:  # Ensure we have multiple classes
            X_train_selected = self.select_features(X_train_processed, y_train, method='correlation', n_features=50)
            
            if self.selected_features is not None:
                X_test_selected = X_test_processed[:, self.selected_features]
            else:
                X_test_selected = X_test_processed
        else:
            X_train_selected = X_train_processed
            X_test_selected = X_test_processed
        
        # Train classifier
        if classifier_type == 'random_forest':
            classifier = RandomForestClassifier(n_estimators=100, random_state=42)
        elif classifier_type == 'svm':
            classifier = SVC(kernel='rbf', random_state=42)
        elif classifier_type == 'logistic':
            classifier = LogisticRegression(random_state=42, max_iter=1000)
        else:
            raise ValueError(f"Unknown classifier type: {classifier_type}")
        
        classifier.fit(X_train_selected, y_train)
        
        # Make predictions
        y_pred = classifier.predict(X_test_selected)
        
        # Calculate metrics
        accuracy = accuracy_score(y_test, y_pred)
        report = classification_report(y_test, y_pred, output_dict=True)
        cm = confusion_matrix(y_test, y_pred)
        
        results = {
            'classifier': classifier,
            'accuracy': accuracy,
            'classification_report': report,
            'confusion_matrix': cm,
            'predictions': y_pred,
            'true_labels': y_test,
            'feature_names': self.get_selected_feature_names(),
            'n_features_used': X_train_selected.shape[1]
        }
        
        print(f"Classification Results:")
        print(f"Accuracy: {accuracy:.4f}")
        print(f"Features used: {X_train_selected.shape[1]}")
        
        return results