"""
Simple audio analysis script that can be run without external dependencies.

This script demonstrates the core concepts of audio feature extraction
using basic Python libraries and mathematical operations.
"""

import os
import math
import wave
import struct
import sys

def read_wav_file(file_path):
    """
    Read a WAV file and return audio data and parameters.
    
    Args:
        file_path (str): Path to WAV file
        
    Returns:
        tuple: (audio_data, sample_rate, num_channels)
    """
    try:
        with wave.open(file_path, 'rb') as wav_file:
            # Get file parameters
            num_channels = wav_file.getnchannels()
            sample_width = wav_file.getsampwidth()
            sample_rate = wav_file.getframerate()
            num_frames = wav_file.getnframes()
            
            # Read audio data
            audio_bytes = wav_file.readframes(num_frames)
            
            # Convert bytes to integers
            if sample_width == 1:
                fmt = f'{num_frames * num_channels}B'
                audio_data = struct.unpack(fmt, audio_bytes)
                # Convert from unsigned to signed
                audio_data = [(x - 128) / 128.0 for x in audio_data]
            elif sample_width == 2:
                fmt = f'{num_frames * num_channels}h'
                audio_data = struct.unpack(fmt, audio_bytes)
                # Normalize to [-1, 1]
                audio_data = [x / 32768.0 for x in audio_data]
            else:
                raise ValueError(f"Unsupported sample width: {sample_width}")
            
            return audio_data, sample_rate, num_channels
            
    except Exception as e:
        raise RuntimeError(f"Error reading WAV file {file_path}: {str(e)}")

def extract_basic_features(audio_data, sample_rate):
    """
    Extract basic audio features using only standard math operations.
    
    Args:
        audio_data (list): Audio samples
        sample_rate (int): Sample rate
        
    Returns:
        dict: Dictionary of extracted features
    """
    features = {}
    
    # Convert to mono if stereo
    if isinstance(audio_data[0], tuple):
        # Average channels for stereo
        audio_data = [(left + right) / 2 for left, right in audio_data]
    
    n_samples = len(audio_data)
    duration = n_samples / sample_rate
    
    # Basic time-domain features
    features['duration'] = duration
    features['num_samples'] = n_samples
    features['sample_rate'] = sample_rate
    
    # Amplitude features
    features['max_amplitude'] = max(audio_data)
    features['min_amplitude'] = min(audio_data)
    features['mean_amplitude'] = sum(audio_data) / len(audio_data)
    
    # RMS (Root Mean Square)
    rms = math.sqrt(sum(x * x for x in audio_data) / len(audio_data))
    features['rms'] = rms
    
    # Zero crossing rate
    zero_crossings = 0
    for i in range(1, len(audio_data)):
        if (audio_data[i] >= 0) != (audio_data[i-1] >= 0):
            zero_crossings += 1
    features['zero_crossing_rate'] = zero_crossings / len(audio_data)
    
    # Energy
    energy = sum(x * x for x in audio_data)
    features['total_energy'] = energy
    features['average_energy'] = energy / len(audio_data)
    
    # Simple spectral features (using basic FFT concepts)
    # Note: This is a simplified version without actual FFT
    
    # High-frequency energy estimation (crude spectral centroid approximation)
    high_freq_energy = 0
    window_size = min(1024, len(audio_data) // 4)
    
    for i in range(0, len(audio_data) - window_size, window_size):
        window = audio_data[i:i + window_size]
        # Estimate high frequency content by looking at rapid changes
        rapid_changes = sum(abs(window[j] - window[j-1]) for j in range(1, len(window)))
        high_freq_energy += rapid_changes
    
    features['high_freq_energy_estimate'] = high_freq_energy / (len(audio_data) // window_size)
    
    # Dynamic range
    features['dynamic_range'] = features['max_amplitude'] - features['min_amplitude']
    
    # Crest factor (peak to RMS ratio)
    peak = max(abs(x) for x in audio_data)
    features['crest_factor'] = peak / rms if rms > 0 else 0
    
    # Simple tempo estimation (very basic beat detection)
    # Look for regular patterns in energy
    frame_size = sample_rate // 10  # 100ms frames
    energy_frames = []
    
    for i in range(0, len(audio_data) - frame_size, frame_size):
        frame = audio_data[i:i + frame_size]
        frame_energy = sum(x * x for x in frame)
        energy_frames.append(frame_energy)
    
    if len(energy_frames) > 1:
        # Look for periodicity in energy
        avg_energy = sum(energy_frames) / len(energy_frames)
        peaks = []
        for i in range(1, len(energy_frames) - 1):
            if (energy_frames[i] > energy_frames[i-1] and 
                energy_frames[i] > energy_frames[i+1] and
                energy_frames[i] > avg_energy * 1.2):
                peaks.append(i)
        
        if len(peaks) > 1:
            intervals = [peaks[i] - peaks[i-1] for i in range(1, len(peaks))]
            if intervals:
                avg_interval = sum(intervals) / len(intervals)
                estimated_bpm = 60 / (avg_interval * 0.1)  # Convert to BPM
                features['estimated_tempo'] = min(max(estimated_bpm, 60), 200)  # Clamp to reasonable range
            else:
                features['estimated_tempo'] = 0
        else:
            features['estimated_tempo'] = 0
    else:
        features['estimated_tempo'] = 0
    
    return features

def create_sample_wav(file_path, duration=3.0, sample_rate=44100, frequency=440):
    """
    Create a sample WAV file for testing.
    
    Args:
        file_path (str): Output file path
        duration (float): Duration in seconds
        sample_rate (int): Sample rate
        frequency (float): Tone frequency in Hz
    """
    num_samples = int(duration * sample_rate)
    
    # Generate sine wave
    audio_data = []
    for i in range(num_samples):
        t = i / sample_rate
        # Create a sine wave with some harmonic content
        sample = (0.7 * math.sin(2 * math.pi * frequency * t) + 
                 0.2 * math.sin(2 * math.pi * frequency * 2 * t) +
                 0.1 * math.sin(2 * math.pi * frequency * 3 * t))
        
        # Add some percussive elements (simple beat)
        if i % (sample_rate // 2) < 100:  # Beat every 0.5 seconds
            sample += 0.3 * math.sin(2 * math.pi * 80 * t) * math.exp(-t * 50)
        
        # Convert to 16-bit integer
        sample_int = int(sample * 32767)
        sample_int = max(-32768, min(32767, sample_int))  # Clamp
        audio_data.append(sample_int)
    
    # Write WAV file
    with wave.open(file_path, 'wb') as wav_file:
        wav_file.setnchannels(1)  # Mono
        wav_file.setsampwidth(2)  # 16-bit
        wav_file.setframerate(sample_rate)
        
        # Pack audio data as binary
        packed_data = struct.pack(f'{len(audio_data)}h', *audio_data)
        wav_file.writeframes(packed_data)

def main():
    """
    Main demonstration of basic audio feature extraction.
    """
    print("Basic Audio Feature Extraction")
    print("===================================")
    
    # Create output directory
    output_dir = os.path.join(os.path.dirname(__file__), '..', 'output')
    os.makedirs(output_dir, exist_ok=True)
    
    # Create sample audio files
    sample_files = []
    
    print("Creating sample audio files...")
    
    # Low frequency sample
    low_freq_file = os.path.join(output_dir, 'sample_low_freq.wav')
    create_sample_wav(low_freq_file, duration=3.0, frequency=220)
    sample_files.append(('Low Frequency', low_freq_file))
    
    # High frequency sample
    high_freq_file = os.path.join(output_dir, 'sample_high_freq.wav')
    create_sample_wav(high_freq_file, duration=3.0, frequency=1760)
    sample_files.append(('High Frequency', high_freq_file))
    
    # Complex sample
    complex_file = os.path.join(output_dir, 'sample_complex.wav')
    create_sample_wav(complex_file, duration=3.0, frequency=440)
    sample_files.append(('Complex', complex_file))
    
    # Extract features from each file
    all_features = []
    
    for name, file_path in sample_files:
        print(f"\nProcessing {name} sample ({os.path.basename(file_path)})...")
        
        try:
            # Read audio file
            audio_data, sample_rate, num_channels = read_wav_file(file_path)
            
            # Extract features
            features = extract_basic_features(audio_data, sample_rate)
            features['sample_name'] = name
            features['file_path'] = file_path
            
            all_features.append(features)
            
            # Display key features
            print(f"  Duration: {features['duration']:.2f} seconds")
            print(f"  Sample Rate: {features['sample_rate']} Hz")
            print(f"  RMS: {features['rms']:.4f}")
            print(f"  Zero Crossing Rate: {features['zero_crossing_rate']:.4f}")
            print(f"  Dynamic Range: {features['dynamic_range']:.4f}")
            print(f"  Estimated Tempo: {features['estimated_tempo']:.1f} BPM")
            print(f"  High Freq Energy: {features['high_freq_energy_estimate']:.4f}")
            
        except Exception as e:
            print(f"  Error processing {file_path}: {e}")
    
    # Save features to simple text format
    if all_features:
        print(f"\nSaving features to text file...")
        features_file = os.path.join(output_dir, 'basic_features.txt')
        
        with open(features_file, 'w') as f:
            f.write("Basic Audio Features\\n")
            f.write("===================\\n\\n")
            
            # Write header
            feature_names = [k for k in all_features[0].keys() if k not in ['sample_name', 'file_path']]
            f.write("Sample Name\\t" + "\\t".join(feature_names) + "\\n")
            
            # Write data
            for features in all_features:
                f.write(features['sample_name'])
                for name in feature_names:
                    f.write(f"\\t{features[name]:.6f}")
                f.write("\\n")
        
        print(f"Features saved to: {features_file}")
    
    # Feature comparison
    if len(all_features) > 1:
        print(f"\\nFeature Comparison:")
        print("==================")
        
        # Compare RMS values
        rms_values = [f['rms'] for f in all_features]
        names = [f['sample_name'] for f in all_features]
        
        max_rms_idx = rms_values.index(max(rms_values))
        print(f"Loudest sample (highest RMS): {names[max_rms_idx]} ({rms_values[max_rms_idx]:.4f})")
        
        # Compare zero crossing rates
        zcr_values = [f['zero_crossing_rate'] for f in all_features]
        max_zcr_idx = zcr_values.index(max(zcr_values))
        print(f"Most 'buzzy' sample (highest ZCR): {names[max_zcr_idx]} ({zcr_values[max_zcr_idx]:.4f})")
        
        # Compare high frequency energy
        hfe_values = [f['high_freq_energy_estimate'] for f in all_features]
        max_hfe_idx = hfe_values.index(max(hfe_values))
        print(f"Most 'bright' sample (highest HF energy): {names[max_hfe_idx]} ({hfe_values[max_hfe_idx]:.4f})")
    
    print(f"\\nDemo complete! Check the '{output_dir}' directory for:")
    print("- Sample WAV files")
    print("- basic_features.txt (extracted features)")

if __name__ == "__main__":
    main()