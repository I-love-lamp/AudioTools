"""
Setup script for installing the Audio Feature Extractor package.
"""

import os

def install_dependencies():
    """Install required dependencies."""
    print("Installing dependencies...")
    
    # Check if pip is available
    try:
        import subprocess
        import sys
        
        # Install requirements
        requirements_file = os.path.join(os.path.dirname(__file__), 'requirements.txt')
        
        if os.path.exists(requirements_file):
            result = subprocess.run([
                sys.executable, '-m', 'pip', 'install', '-r', requirements_file
            ], capture_output=True, text=True)
            
            if result.returncode == 0:
                print("Dependencies installed successfully!")
                print(result.stdout)
            else:
                print("Error installing dependencies:")
                print(result.stderr)
                return False
        else:
            print(f"Requirements file not found: {requirements_file}")
            return False
            
    except Exception as e:
        print(f"Error during installation: {e}")
        return False
    
    return True

def verify_installation():
    """Verify that the installation was successful."""
    print("\\nVerifying installation...")
    
    required_modules = [
        'numpy',
        'librosa', 
        'scipy',
        'scikit-learn',
        'matplotlib',
        'pandas',
        'soundfile'
    ]
    
    missing_modules = []
    
    for module in required_modules:
        try:
            __import__(module)
            print(f"✓ {module}")
        except ImportError:
            print(f"✗ {module} - NOT FOUND")
            missing_modules.append(module)
    
    if missing_modules:
        print(f"\\nMissing modules: {', '.join(missing_modules)}")
        print("Please install them manually using:")
        print(f"pip install {' '.join(missing_modules)}")
        return False
    else:
        print("\\nAll required modules are available!")
        return True

def test_basic_functionality():
    """Test basic functionality of the audio feature extractor."""
    print("\\nTesting basic functionality...")
    
    try:
        # Test basic audio analysis (no external dependencies)
        import sys
        import os
        
        # Add paths
        sys.path.append(os.path.join(os.path.dirname(__file__), 'examples'))
        
        # Run basic test
        from basic_audio_analysis import create_sample_wav, read_wav_file, extract_basic_features
        
        # Create temporary test file
        test_file = 'temp_test.wav'
        create_sample_wav(test_file, duration=1.0)
        
        # Test reading and feature extraction
        audio_data, sample_rate, num_channels = read_wav_file(test_file)
        features = extract_basic_features(audio_data, sample_rate)
        
        # Clean up
        if os.path.exists(test_file):
            os.remove(test_file)
        
        print("✓ Basic audio analysis working")
        print(f"  Extracted {len(features)} features")
        
        return True
        
    except Exception as e:
        print(f"✗ Basic functionality test failed: {e}")
        return False

def test_advanced_functionality():
    """Test advanced functionality with external libraries."""
    print("\\nTesting advanced functionality...")
    
    try:
        import sys
        import os
        sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))
        
        from audio_feature_extractor import AudioFeatureExtractor
        import numpy as np
        
        # Create test audio signal
        duration = 2.0
        sample_rate = 22050
        t = np.linspace(0, duration, int(sample_rate * duration))
        audio_signal = 0.5 * np.sin(2 * np.pi * 440 * t)
        
        # Test feature extraction
        extractor = AudioFeatureExtractor(sample_rate=sample_rate)
        features = extractor.extract_features(audio=audio_signal)
        
        print("✓ Advanced audio feature extraction working")
        print(f"  Extracted {len(features)} features")
        print(f"  Feature vector shape: {features.shape}")
        
        return True
        
    except Exception as e:
        print(f"✗ Advanced functionality test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def main():
    """Main setup function."""
    print("Audio Feature Extractor Setup")
    print("============================")
    
    # Install dependencies
    deps_ok = install_dependencies()
    
    # Verify installation
    verify_ok = verify_installation()
    
    # Test functionality
    basic_ok = test_basic_functionality()
    
    if verify_ok:
        advanced_ok = test_advanced_functionality()
    else:
        advanced_ok = False
        print("Skipping advanced tests due to missing dependencies")
    
    # Summary
    print("\\n" + "="*50)
    print("SETUP SUMMARY")
    print("="*50)
    
    print(f"Dependencies installation: {'✓' if deps_ok else '✗'}")
    print(f"Module verification: {'✓' if verify_ok else '✗'}")
    print(f"Basic functionality: {'✓' if basic_ok else '✗'}")
    print(f"Advanced functionality: {'✓' if advanced_ok else '✗'}")
    
    if all([deps_ok, verify_ok, basic_ok, advanced_ok]):
        print("\\n🎉 Setup completed successfully!")
        print("\\nYou can now use the audio feature extractor:")
        print("\\n1. Run basic demo: python examples/basic_audio_analysis.py")
        print("2. Run advanced demo: python examples/feature_extraction_demo.py")
        print("3. Use in your code:")
        print("   from src.audio_feature_extractor import AudioFeatureExtractor")
    else:
        print("\\n⚠️ Setup completed with issues.")
        print("\\nYou can still use basic functionality, but some features may not work.")
        print("\\nTry running: python examples/basic_audio_analysis.py")

if __name__ == "__main__":
    main()