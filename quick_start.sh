#!/bin/bash
# StyleGAN Face Generation - Quick Start Script
# =============================================

echo "🎭 StyleGAN Face Generation - Quick Start"
echo "=========================================="

# Check if Python is installed
if ! command -v python3 &> /dev/null; then
    echo "❌ Python 3 is not installed. Please install Python 3.8+ first."
    exit 1
fi

# Check Python version
python_version=$(python3 -c 'import sys; print(".".join(map(str, sys.version_info[:2])))')
required_version="3.8"

if [ "$(printf '%s\n' "$required_version" "$python_version" | sort -V | head -n1)" != "$required_version" ]; then
    echo "❌ Python 3.8+ required, found $python_version"
    exit 1
fi

echo "✅ Python $python_version detected"

# Create virtual environment if it doesn't exist
if [ ! -d "venv" ]; then
    echo "🔄 Creating virtual environment..."
    python3 -m venv venv
fi

# Activate virtual environment
echo "🔄 Activating virtual environment..."
source venv/bin/activate

# Install dependencies
echo "🔄 Installing dependencies..."
pip install --upgrade pip
pip install -r requirements.txt

# Create necessary directories
echo "🔄 Creating directories..."
mkdir -p generated_faces interpolations logs tests

# Run setup script
echo "🔄 Running setup script..."
python3 setup.py

echo ""
echo "🎉 Setup completed successfully!"
echo ""
echo "📋 Available commands:"
echo "  🚀 Start web app:     streamlit run app.py"
echo "  🎨 Run demo:          python stylegan_modern.py"
echo "  🧪 Run tests:         pytest tests/"
echo "  🔧 Format code:       black stylegan_modern.py app.py"
echo "  📊 Lint code:         flake8 stylegan_modern.py app.py"
echo ""
echo "🌐 Web interface will be available at: http://localhost:8501"
echo ""
echo "Happy face generating! 🎭✨"
