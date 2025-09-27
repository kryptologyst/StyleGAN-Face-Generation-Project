#!/usr/bin/env python3
"""
Setup script for StyleGAN Face Generation Project
=================================================

This script helps set up the development environment and install dependencies.
"""

import os
import sys
import subprocess
import platform
from pathlib import Path

def run_command(command, description):
    """Run a command and handle errors."""
    print(f"🔄 {description}...")
    try:
        result = subprocess.run(command, shell=True, check=True, capture_output=True, text=True)
        print(f"✅ {description} completed successfully")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ {description} failed: {e.stderr}")
        return False

def check_python_version():
    """Check if Python version is compatible."""
    version = sys.version_info
    if version.major < 3 or (version.major == 3 and version.minor < 8):
        print(f"❌ Python 3.8+ required, found {version.major}.{version.minor}")
        return False
    print(f"✅ Python {version.major}.{version.minor}.{version.micro} detected")
    return True

def create_virtual_environment():
    """Create virtual environment."""
    venv_path = Path("venv")
    if venv_path.exists():
        print("📁 Virtual environment already exists")
        return True
    
    return run_command("python -m venv venv", "Creating virtual environment")

def activate_venv_command():
    """Get the command to activate virtual environment."""
    if platform.system() == "Windows":
        return "venv\\Scripts\\activate"
    else:
        return "source venv/bin/activate"

def install_dependencies():
    """Install Python dependencies."""
    if platform.system() == "Windows":
        pip_cmd = "venv\\Scripts\\pip"
    else:
        pip_cmd = "venv/bin/pip"
    
    commands = [
        (f"{pip_cmd} install --upgrade pip", "Upgrading pip"),
        (f"{pip_cmd} install -r requirements.txt", "Installing dependencies"),
        (f"{pip_cmd} install pytest black flake8 mypy", "Installing development dependencies")
    ]
    
    for command, description in commands:
        if not run_command(command, description):
            return False
    return True

def create_directories():
    """Create necessary directories."""
    directories = [
        "generated_faces",
        "interpolations",
        "tests",
        "logs"
    ]
    
    for directory in directories:
        Path(directory).mkdir(exist_ok=True)
        print(f"📁 Created directory: {directory}")
    
    return True

def create_test_files():
    """Create basic test files."""
    test_content = '''"""
Basic tests for StyleGAN Face Generation
========================================
"""

import pytest
import torch
from stylegan_modern import StyleGANGenerator, FaceDatabase, StyleGANApp

def test_stylegan_generator_init():
    """Test StyleGAN generator initialization."""
    generator = StyleGANGenerator()
    assert generator.device is not None
    assert generator.z_dim == 512
    assert generator.model is not None

def test_face_database_init():
    """Test face database initialization."""
    db = FaceDatabase("test_faces.db")
    assert db.db_path == "test_faces.db"
    # Clean up
    import os
    if os.path.exists("test_faces.db"):
        os.remove("test_faces.db")

def test_generate_faces():
    """Test face generation."""
    generator = StyleGANGenerator()
    faces = generator.generate_faces(num_faces=2, seed=42)
    assert len(faces) == 2
    assert all(isinstance(face, torch.Tensor) for face in faces)

if __name__ == "__main__":
    pytest.main([__file__])
'''
    
    test_file = Path("tests/test_basic.py")
    test_file.parent.mkdir(exist_ok=True)
    test_file.write_text(test_content)
    print("📝 Created basic test file")
    return True

def main():
    """Main setup function."""
    print("🚀 Setting up StyleGAN Face Generation Project")
    print("=" * 50)
    
    # Check Python version
    if not check_python_version():
        sys.exit(1)
    
    # Create virtual environment
    if not create_virtual_environment():
        sys.exit(1)
    
    # Install dependencies
    if not install_dependencies():
        sys.exit(1)
    
    # Create directories
    if not create_directories():
        sys.exit(1)
    
    # Create test files
    if not create_test_files():
        sys.exit(1)
    
    print("\n🎉 Setup completed successfully!")
    print("\n📋 Next steps:")
    print(f"1. Activate virtual environment: {activate_venv_command()}")
    print("2. Run tests: pytest tests/")
    print("3. Start web app: streamlit run app.py")
    print("4. Run demo: python stylegan_modern.py")
    
    print("\n🔧 Development commands:")
    print("- Format code: black stylegan_modern.py app.py")
    print("- Lint code: flake8 stylegan_modern.py app.py")
    print("- Type check: mypy stylegan_modern.py app.py")
    print("- Run tests: pytest tests/ -v")

if __name__ == "__main__":
    main()
