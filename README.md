# StyleGAN Face Generation Project
# ================================

An implementation of StyleGAN for generating high-quality, realistic human faces. This project includes an interactive web interface, database integration, and advanced features like face interpolation and style mixing.

## Features

- **Modern StyleGAN Implementation**: Uses latest PyTorch techniques and best practices
- **Interactive Web UI**: Beautiful Streamlit interface for easy face generation
- **Database Integration**: SQLite database for storing generated faces and metadata
- **Advanced Controls**: Truncation psi, seed control, and face interpolation
- **Comprehensive Logging**: Detailed logging for debugging and monitoring
- **Error Handling**: Robust error handling throughout the application
- **Export Functionality**: Download generated faces in high quality

## Requirements

- Python 3.8+
- PyTorch 2.0+
- Streamlit 1.28+
- See `requirements.txt` for complete list

## 🛠️ Installation

1. **Clone the repository**:
   ```bash
   git clone <repository-url>
   cd stylegan-face-generation
   ```

2. **Create virtual environment**:
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

## Usage

### Command Line Interface

Run the basic demo:
```bash
python stylegan_modern.py
```

### Web Interface

Launch the interactive web app:
```bash
streamlit run app.py
```

Then open your browser to `http://localhost:8501`

### Web Interface Features

- **Generation Controls**: Adjust number of faces, truncation psi, and random seed
- **Real-time Preview**: See generated faces immediately
- **Download Options**: Download individual faces or batches
- **Database Browser**: View all previously generated faces
- **Interpolation**: Create smooth transitions between faces
- **Statistics**: View generation statistics and database info

## Project Structure

```
stylegan-face-generation/
├── stylegan_modern.py      # Core StyleGAN implementation
├── app.py                  # Streamlit web interface
├── 0123.py                 # Original implementation
├── requirements.txt        # Python dependencies
├── README.md              # This file
├── generated_faces/       # Generated face images
├── interpolations/         # Face interpolation results
├── faces.db               # SQLite database
└── stylegan.log           # Application logs
```

## 🔧 Configuration

### Model Configuration

The current implementation uses a mock generator for demonstration. To use actual StyleGAN weights:

1. Download pre-trained StyleGAN2 weights
2. Update the `_load_model()` method in `StyleGANGenerator`
3. Uncomment relevant dependencies in `requirements.txt`

### Database Configuration

The SQLite database is automatically created. To customize:

- Database path: Modify `db_path` in `FaceDatabase.__init__()`
- Schema changes: Update `_init_database()` method

## API Reference

### StyleGANGenerator

```python
generator = StyleGANGenerator()

# Generate faces
faces = generator.generate_faces(
    num_faces=4,
    truncation_psi=0.7,
    seed=42
)

# Interpolate between faces
interpolated = generator.interpolate_faces(z1, z2, steps=10)
```

### FaceDatabase

```python
db = FaceDatabase()

# Save face metadata
db.save_face(face_id, truncation_psi, seed, image_path, metadata)

# Retrieve faces
faces = db.get_faces(limit=100)
```

## Advanced Features

### Face Interpolation

Create smooth transitions between two faces:
```python
z1 = torch.randn(1, 512)
z2 = torch.randn(1, 512)
interpolated = generator.interpolate_faces(z1, z2, steps=20)
```

### Truncation Control

Control face quality vs. diversity:
- Lower values (0.5-0.7): Higher quality, less diversity
- Higher values (0.8-1.0): More diversity, potentially lower quality

### Seed Control

Reproducible generation:
```python
faces = generator.generate_faces(seed=42)  # Always generates same faces
```

## Troubleshooting

### Common Issues

1. **CUDA out of memory**: Reduce batch size or use CPU
2. **Import errors**: Ensure all dependencies are installed
3. **Database errors**: Check file permissions for SQLite database

### Logging

Check `stylegan.log` for detailed error messages and debugging information.

## Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Acknowledgments

- NVIDIA for the original StyleGAN research
- PyTorch team for the excellent framework
- Streamlit team for the web interface framework
- The open-source community for various tools and libraries

## Support

For questions, issues, or contributions:
- Open an issue on GitHub
- Check the logs in `stylegan.log`
- Review the troubleshooting section


# StyleGAN-Face-Generation-Project
