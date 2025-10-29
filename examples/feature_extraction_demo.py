"""
Example usage of the AudioFeatureExtractor class.

This script demonstrates how to use the AudioFeatureExtractor to:
1. Extract features from a single audio file
2. Extract features from multiple audio files
3. Save features to CSV format
4. Visualize feature distributions
"""

import sys
import os
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

# Add src directory to path to import our module
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from audio_feature_extractor import AudioFeatureExtractor

def create_sample_audio():
    """
    Create a sample audio signal for demonstration purposes.
    This generates a simple sine wave with some noise.
    """
    import librosa
    
    # Create a sample audio signal
    duration = 5.0  # seconds
    sample_rate = 22050
    t = np.linspace(0, duration, int(sample_rate * duration))
    
    # Create a signal with multiple frequency components
    freq1 = 440  # A4 note
    freq2 = 880  # A5 note
    
    signal = (0.5 * np.sin(2 * np.pi * freq1 * t) + 
             0.3 * np.sin(2 * np.pi * freq2 * t) +
             0.1 * np.random.normal(0, 1, len(t)))
    
    # Add some percussive elements
    beat_times = np.arange(0, duration, 0.5)
    for beat_time in beat_times:
        beat_sample = int(beat_time * sample_rate)
        if beat_sample < len(signal):
            signal[beat_sample:beat_sample+100] += 0.8 * np.random.normal(0, 1, 100)
    
    return signal, sample_rate

def demonstrate_single_file_extraction():
    """
    Demonstrate feature extraction from a single audio file/signal.
    """
    print("=== Single Audio Feature Extraction ===")
    
    # Create sample audio
    audio_signal, sr = create_sample_audio()
    
    # Initialize the feature extractor
    extractor = AudioFeatureExtractor(sample_rate=sr)
    
    # Extract features
    print("Extracting features...")
    features = extractor.extract_features(audio=audio_signal)
    
    # Get feature names
    feature_names = extractor.get_feature_names()
    
    print(f"Extracted {len(features)} features:")
    print(f"Feature vector shape: {features.shape}")
    print(f"Sample features:")
    
    # Display first 10 features
    for i, (name, value) in enumerate(zip(feature_names[:10], features[:10])):
        print(f"  {name}: {value:.4f}")
    
    print("  ...")
    print(f"  (and {len(features) - 10} more features)")
    
    return features, feature_names, extractor

def demonstrate_feature_analysis(features, feature_names):
    """
    Demonstrate analysis and visualization of extracted features.
    """
    print("\n=== Feature Analysis ===")
    
    # Create a DataFrame for easier analysis
    df = pd.DataFrame([features], columns=feature_names)
    
    # Basic statistics
    print("Feature statistics:")
    print(f"Mean feature value: {np.mean(features):.4f}")
    print(f"Std feature value: {np.std(features):.4f}")
    print(f"Min feature value: {np.min(features):.4f}")
    print(f"Max feature value: {np.max(features):.4f}")
    
    # Feature categories
    mfcc_features = [f for f in feature_names if 'mfcc' in f]
    spectral_features = [f for f in feature_names if 'spectral' in f]
    chroma_features = [f for f in feature_names if 'chroma' in f]
    
    print(f"\nFeature breakdown:")
    print(f"MFCC features: {len(mfcc_features)}")
    print(f"Spectral features: {len(spectral_features)}")
    print(f"Chroma features: {len(chroma_features)}")
    print(f"Other features: {len(feature_names) - len(mfcc_features) - len(spectral_features) - len(chroma_features)}")
    
    return df

def demonstrate_batch_processing():
    """
    Demonstrate batch processing of multiple audio files.
    """
    print("\n=== Batch Processing Demonstration ===")
    
    # Create multiple sample audio signals
    audio_signals = []
    sample_rate = 22050
    
    print("Creating sample audio signals...")
    for i in range(3):
        # Create different types of audio signals
        duration = 3.0
        t = np.linspace(0, duration, int(sample_rate * duration))
        
        if i == 0:
            # Low frequency signal
            signal = 0.7 * np.sin(2 * np.pi * 220 * t)
        elif i == 1:
            # High frequency signal
            signal = 0.7 * np.sin(2 * np.pi * 1760 * t)
        else:
            # Complex signal
            signal = (0.4 * np.sin(2 * np.pi * 440 * t) + 
                     0.3 * np.sin(2 * np.pi * 660 * t) +
                     0.2 * np.random.normal(0, 1, len(t)))
        
        audio_signals.append(signal)
    
    # Extract features from all signals
    extractor = AudioFeatureExtractor(sample_rate=sample_rate)
    
    features_list = []
    for i, audio in enumerate(audio_signals):
        print(f"Processing audio signal {i+1}/3...")
        features = extractor.extract_features(audio=audio)
        features_list.append(features)
    
    # Stack features into a matrix
    feature_matrix = np.vstack(features_list)
    feature_names = extractor.get_feature_names()
    
    print(f"Batch processing complete!")
    print(f"Feature matrix shape: {feature_matrix.shape}")
    print(f"Number of audio files: {feature_matrix.shape[0]}")
    print(f"Features per file: {feature_matrix.shape[1]}")
    
    # Create DataFrame for analysis
    signal_names = [f"signal_{i+1}" for i in range(len(audio_signals))]
    df = pd.DataFrame(feature_matrix, columns=feature_names, index=signal_names)
    
    print("\nSample comparison (first 5 features):")
    print(df.iloc[:, :5].round(4))
    
    return df, feature_matrix

def save_features_example(df):
    """
    Demonstrate saving features to CSV format.
    """
    print("\n=== Saving Features ===")
    
    output_dir = os.path.join(os.path.dirname(__file__), '..', 'output')
    os.makedirs(output_dir, exist_ok=True)
    
    output_path = os.path.join(output_dir, 'extracted_features.csv')
    df.to_csv(output_path)
    
    print(f"Features saved to: {output_path}")
    print(f"File size: {os.path.getsize(output_path)} bytes")
    
    # Load and verify
    loaded_df = pd.read_csv(output_path, index_col=0)
    print(f"Verification: Loaded {loaded_df.shape[0]} rows and {loaded_df.shape[1]} columns")

def visualize_features(feature_matrix, feature_names):
    """
    Create visualizations of the extracted features.
    """
    print("\n=== Feature Visualization ===")
    
    try:
        # Create feature distribution plot
        fig, axes = plt.subplots(2, 2, figsize=(12, 8))
        fig.suptitle('Audio Feature Analysis')
        
        # Plot 1: Feature value distribution
        axes[0, 0].hist(feature_matrix.flatten(), bins=50, alpha=0.7)
        axes[0, 0].set_title('Distribution of All Feature Values')
        axes[0, 0].set_xlabel('Feature Value')
        axes[0, 0].set_ylabel('Frequency')
        
        # Plot 2: Feature variance
        feature_vars = np.var(feature_matrix, axis=0)
        axes[0, 1].plot(feature_vars)
        axes[0, 1].set_title('Feature Variance Across Samples')
        axes[0, 1].set_xlabel('Feature Index')
        axes[0, 1].set_ylabel('Variance')
        
        # Plot 3: Sample correlation heatmap (if multiple samples)
        if feature_matrix.shape[0] > 1:
            correlation_matrix = np.corrcoef(feature_matrix)
            im = axes[1, 0].imshow(correlation_matrix, cmap='coolwarm', vmin=-1, vmax=1)
            axes[1, 0].set_title('Sample Correlation Matrix')
            axes[1, 0].set_xlabel('Sample Index')
            axes[1, 0].set_ylabel('Sample Index')
            plt.colorbar(im, ax=axes[1, 0])
        else:
            axes[1, 0].text(0.5, 0.5, 'Need multiple samples\nfor correlation', 
                           ha='center', va='center', transform=axes[1, 0].transAxes)
            axes[1, 0].set_title('Sample Correlation Matrix')
        
        # Plot 4: Feature means comparison
        feature_means = np.mean(feature_matrix, axis=0)
        axes[1, 1].bar(range(len(feature_means[:20])), feature_means[:20])
        axes[1, 1].set_title('Mean Values (First 20 Features)')
        axes[1, 1].set_xlabel('Feature Index')
        axes[1, 1].set_ylabel('Mean Value')
        
        plt.tight_layout()
        
        # Save plot
        output_dir = os.path.join(os.path.dirname(__file__), '..', 'output')
        os.makedirs(output_dir, exist_ok=True)
        plot_path = os.path.join(output_dir, 'feature_analysis.png')
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        
        print(f"Feature visualization saved to: {plot_path}")
        
        # Show plot if running interactively
        # plt.show()
        
    except Exception as e:
        print(f"Could not create visualization: {e}")

def main():
    """
    Main demonstration function.
    """
    print("Running Audio Feature Extractor")
    print("====================================")
    
    try:
        # Single file demonstration
        features, feature_names, extractor = demonstrate_single_file_extraction()
        
        # Feature analysis
        single_df = demonstrate_feature_analysis(features, feature_names)
        
        # Batch processing demonstration
        batch_df, feature_matrix = demonstrate_batch_processing()
        
        # Save features
        save_features_example(batch_df)
        
        # Visualize features
        visualize_features(feature_matrix, feature_names)
        
        print("\n=== Audio Feature Extraction Complete ===")
        print("Check the 'output' directory for saved files:")
        print("- extracted_features.csv: Feature data")
        print("- feature_analysis.png: Feature visualizations")
        
    except Exception as e:
        print(f"Error during Audio Feature Extraction: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()