"""
Setup Script for Microexpression Analysis

This script sets up the environment and verifies all components are working.
"""

import subprocess
import sys
import os
import importlib

def check_python_version():
    """Check if Python version is compatible"""
    version = sys.version_info
    print(f"Python version: {version.major}.{version.minor}.{version.micro}")
    
    if version.major != 3 or version.minor < 8:
        print("❌ Python 3.8+ is required")
        return False
    
    print("✅ Python version is compatible")
    return True

def install_package(package_name):
    """Install a single package"""
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", package_name])
        return True
    except subprocess.CalledProcessError:
        return False

def check_and_install_packages():
    """Check and install required packages"""
    required_packages = [
        'opencv-python',
        'mediapipe', 
        'tensorflow',
        'numpy',
        'pandas',
        'scikit-learn',
        'matplotlib',
        'seaborn'
    ]
    
    missing_packages = []
    
    print("\nChecking required packages...")
    
    for package in required_packages:
        try:
            # Try to import the package
            if package == 'opencv-python':
                import cv2
                print(f"✅ {package} (opencv-python)")
            elif package == 'scikit-learn':
                import sklearn
                print(f"✅ {package} (scikit-learn)")
            else:
                importlib.import_module(package)
                print(f"✅ {package}")
        except ImportError:
            print(f"❌ {package} - Missing")
            missing_packages.append(package)
    
    if missing_packages:
        print(f"\nInstalling missing packages: {', '.join(missing_packages)}")
        
        for package in missing_packages:
            print(f"Installing {package}...")
            if install_package(package):
                print(f"✅ {package} installed successfully")
            else:
                print(f"❌ Failed to install {package}")
                return False
    
    print("✅ All packages are installed")
    return True

def test_camera():
    """Test camera functionality"""
    try:
        import cv2
        print("\nTesting camera...")
        
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            print("❌ Camera not accessible")
            return False
        
        ret, frame = cap.read()
        if not ret:
            print("❌ Cannot read from camera")
            cap.release()
            return False
        
        print(f"✅ Camera working - Frame size: {frame.shape}")
        cap.release()
        return True
        
    except Exception as e:
        print(f"❌ Camera test failed: {e}")
        return False

def test_mediapipe():
    """Test MediaPipe functionality"""
    try:
        import mediapipe as mp
        import cv2
        import numpy as np
        
        print("\nTesting MediaPipe...")
        
        mp_face_mesh = mp.solutions.face_mesh
        face_mesh = mp_face_mesh.FaceMesh(
            static_image_mode=True,
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5
        )
        
        # Create a test image
        test_image = np.zeros((480, 640, 3), dtype=np.uint8)
        results = face_mesh.process(test_image)
        
        print("✅ MediaPipe initialized successfully")
        return True
        
    except Exception as e:
        print(f"❌ MediaPipe test failed: {e}")
        return False

def create_test_config():
    """Create a test configuration file"""
    config_content = """{
  "setup_test": {
    "timestamp": "automated_setup",
    "python_version_ok": true,
    "packages_installed": true,
    "camera_tested": true,
    "mediapipe_tested": true
  }
}"""
    
    with open("setup_test_results.json", "w") as f:
        f.write(config_content)
    
    print("✅ Test configuration saved")

def main():
    """Main setup function"""
    print("🚀 Microexpression Analysis Setup")
    print("=" * 50)
    
    success = True
    
    # Check Python version
    if not check_python_version():
        success = False
    
    # Check and install packages
    if not check_and_install_packages():
        success = False
    
    # Test camera
    if not test_camera():
        print("⚠️  Camera test failed - you may need to:")
        print("   - Check camera permissions")
        print("   - Try a different camera index")
        print("   - Ensure camera is not used by another app")
        success = False
    
    # Test MediaPipe
    if not test_mediapipe():
        success = False
    
    print("\n" + "=" * 50)
    
    if success:
        print("🎉 Setup completed successfully!")
        print("\nNext steps:")
        print("1. Run 'python quick_test.py' for basic testing")
        print("2. Run 'python microexpression_analyzer.py' for full analysis")
        print("3. Use 'run_analysis.bat' for easy access")
        
        create_test_config()
        
    else:
        print("❌ Setup encountered issues")
        print("\nTroubleshooting:")
        print("1. Ensure you have Python 3.8+ installed")
        print("2. Check internet connection for package downloads")
        print("3. Try running as administrator if package installation fails")
        print("4. Verify camera is connected and working")
    
    print("\n" + "=" * 50)
    input("Press Enter to exit...")

if __name__ == "__main__":
    main()
