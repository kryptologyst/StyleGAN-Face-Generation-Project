"""
Streamlit Web UI for StyleGAN Face Generation
=============================================

Interactive web interface for generating and managing StyleGAN faces.
"""

import streamlit as st
import torch
import numpy as np
from PIL import Image
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime
import json
import os
from pathlib import Path

# Import our StyleGAN modules
from stylegan_modern import StyleGANApp, StyleGANGenerator, FaceDatabase

# Page configuration
st.set_page_config(
    page_title="StyleGAN Face Generator",
    page_icon="🎭",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
    }
    .generated-image {
        border-radius: 1rem;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
    }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_app():
    """Load the StyleGAN application with caching."""
    return StyleGANApp()

def main():
    """Main Streamlit application."""
    
    # Header
    st.markdown('<h1 class="main-header">🎭 StyleGAN Face Generator</h1>', unsafe_allow_html=True)
    st.markdown("Generate high-quality, realistic human faces using advanced StyleGAN technology")
    
    # Load application
    app = load_app()
    
    # Sidebar controls
    st.sidebar.header("🎛️ Generation Controls")
    
    # Generation parameters
    num_faces = st.sidebar.slider("Number of Faces", 1, 8, 4)
    truncation_psi = st.sidebar.slider("Truncation Psi", 0.1, 1.0, 0.7, 0.1)
    seed = st.sidebar.number_input("Random Seed (optional)", value=None, min_value=0, max_value=999999)
    
    # Advanced options
    st.sidebar.header("🔧 Advanced Options")
    use_interpolation = st.sidebar.checkbox("Enable Face Interpolation", False)
    interpolation_steps = st.sidebar.slider("Interpolation Steps", 5, 20, 10) if use_interpolation else 10
    
    # Generation buttons
    col_gen, col_clear = st.sidebar.columns(2)
    
    with col_gen:
        if st.button("🎨 Generate Faces", type="primary"):
            with st.spinner("Generating faces..."):
                try:
                    # Generate faces
                    image_paths = app.generate_and_save_faces(
                        num_faces=num_faces,
                        truncation_psi=truncation_psi,
                        seed=seed
                    )
                    
                    # Store in session state
                    st.session_state['generated_images'] = image_paths
                    st.session_state['generation_params'] = {
                        'num_faces': num_faces,
                        'truncation_psi': truncation_psi,
                        'seed': seed,
                        'timestamp': datetime.now().isoformat()
                    }
                    
                    # Force refresh of the page to show new images
                    st.rerun()
                    
                    st.sidebar.success(f"Generated {len(image_paths)} faces!")
                    
                except Exception as e:
                    st.sidebar.error(f"Generation failed: {str(e)}")
    
    with col_clear:
        if st.button("🗑️ Clear"):
            if 'generated_images' in st.session_state:
                del st.session_state['generated_images']
            if 'generation_params' in st.session_state:
                del st.session_state['generation_params']
            st.rerun()
    
    # Main content area
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.header("🖼️ Generated Faces")
        
        # Display generated images
        if 'generated_images' in st.session_state:
            images = st.session_state['generated_images']
            
            # Show generation info
            if 'generation_params' in st.session_state:
                params = st.session_state['generation_params']
                st.info(f"🎨 Generated {params['num_faces']} faces with truncation ψ={params['truncation_psi']} at {params['timestamp'][:19]}")
            
            # Create grid layout with better spacing
            num_cols = min(len(images), 4)
            cols = st.columns(num_cols)
            
            for i, image_path in enumerate(images):
                with cols[i % num_cols]:
                    try:
                        img = Image.open(image_path)
                        
                        # Add some styling to the image container
                        st.markdown(f"### Face {i+1}")
                        
                        # Display image with better formatting
                        st.image(
                            img, 
                            caption=f"Generated Face {i+1}", 
                            use_container_width=True,
                            output_format="PNG"
                        )
                        
                        # Download button with better styling
                        with open(image_path, "rb") as file:
                            st.download_button(
                                label=f"📥 Download Face {i+1}",
                                data=file.read(),
                                file_name=f"stylegan_face_{i+1}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png",
                                mime="image/png",
                                use_container_width=True
                            )
                            
                    except Exception as e:
                        st.error(f"❌ Error loading image {i+1}: {str(e)}")
        else:
            # Show welcome message with better styling
            st.markdown("""
            <div style='text-align: center; padding: 2rem; background-color: #f0f2f6; border-radius: 1rem; margin: 1rem 0;'>
                <h3>🎭 Welcome to StyleGAN Face Generator!</h3>
                <p>Use the controls in the sidebar to generate amazing AI faces</p>
                <p>✨ Adjust parameters and click "Generate Faces" to start</p>
            </div>
            """, unsafe_allow_html=True)
    
    with col2:
        st.header("📊 Statistics")
        
        # Database statistics
        try:
            stats = app.get_database_stats()
            
            st.metric("Total Generated Faces", stats['total_faces'])
            
            if stats['latest_generation']:
                st.metric("Latest Generation", stats['latest_generation'][:19])
            
            if stats['truncation_range']['min'] > 0:
                st.metric("Truncation Range", 
                         f"{stats['truncation_range']['min']:.1f} - {stats['truncation_range']['max']:.1f}")
            
        except Exception as e:
            st.error(f"Error loading statistics: {str(e)}")
        
        # Generation parameters display
        if 'generation_params' in st.session_state:
            st.header("⚙️ Last Generation")
            params = st.session_state['generation_params']
            
            st.json({
                "Faces Generated": params['num_faces'],
                "Truncation Psi": params['truncation_psi'],
                "Seed": params['seed'],
                "Timestamp": params['timestamp']
            })
    
    # Interpolation section
    if use_interpolation and 'generated_images' in st.session_state:
        st.header("🔄 Face Interpolation")
        
        if len(st.session_state['generated_images']) >= 2:
            col1, col2 = st.columns(2)
            
            with col1:
                st.subheader("Select Two Faces for Interpolation")
                
                # Face selection
                face_options = [f"Face {i+1}" for i in range(len(st.session_state['generated_images']))]
                face1_idx = st.selectbox("First Face", range(len(face_options)), format_func=lambda x: face_options[x])
                face2_idx = st.selectbox("Second Face", range(len(face_options)), format_func=lambda x: face_options[x])
                
                if face1_idx != face2_idx:
                    if st.button("🔄 Generate Interpolation"):
                        with st.spinner("Generating interpolation..."):
                            try:
                                # Generate random latent vectors for interpolation
                                z1 = torch.randn(1, 512)
                                z2 = torch.randn(1, 512)
                                
                                # Generate interpolation
                                interpolated = app.generator.interpolate_faces(z1, z2, interpolation_steps)
                                
                                # Save interpolation images
                                interpolation_dir = Path("interpolations")
                                interpolation_dir.mkdir(exist_ok=True)
                                
                                interpolation_paths = []
                                for i, img in enumerate(interpolated):
                                    path = interpolation_dir / f"interpolation_{i}.png"
                                    app._save_image(img, str(path))
                                    interpolation_paths.append(str(path))
                                
                                st.session_state['interpolation_images'] = interpolation_paths
                                st.success(f"Generated {len(interpolated)} interpolation steps!")
                                
                            except Exception as e:
                                st.error(f"Interpolation failed: {str(e)}")
            
            with col2:
                if 'interpolation_images' in st.session_state:
                    st.subheader("Interpolation Results")
                    
                    # Display interpolation as animation or grid
                    interpolation_images = st.session_state['interpolation_images']
                    
                    # Create a simple grid view
                    cols = st.columns(min(len(interpolation_images), 5))
                    
                    for i, img_path in enumerate(interpolation_images):
                        with cols[i % 5]:
                            try:
                                img = Image.open(img_path)
                                st.image(img, caption=f"Step {i+1}", use_container_width=True)
                            except Exception as e:
                                st.error(f"Error loading interpolation {i+1}")
        else:
            st.warning("Generate at least 2 faces to enable interpolation!")
    
    # Database browser
    st.header("🗄️ Generated Faces Database")
    
    try:
        faces = app.database.get_faces(limit=50)
        
        if faces:
            # Create a DataFrame-like display
            for i, face in enumerate(faces[:10]):  # Show first 10
                with st.expander(f"Face {i+1} - {face['timestamp'][:19]}"):
                    col1, col2 = st.columns([1, 2])
                    
                    with col1:
                        if os.path.exists(face['image_path']):
                            img = Image.open(face['image_path'])
                            st.image(img, use_container_width=True)
                        else:
                            st.error("Image not found")
                    
                    with col2:
                        st.json({
                            "ID": face['id'],
                            "Timestamp": face['timestamp'],
                            "Truncation Psi": face['truncation_psi'],
                            "Seed": face['seed'],
                            "Metadata": face['metadata']
                        })
        else:
            st.info("No faces in database yet. Generate some faces to see them here!")
            
    except Exception as e:
        st.error(f"Error loading database: {str(e)}")
    
    # Footer
    st.markdown("---")
    st.markdown("""
    <div style='text-align: center; color: #666;'>
        <p>🎭 StyleGAN Face Generator | Built with Streamlit & PyTorch</p>
        <p>Generate realistic human faces using advanced AI technology</p>
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()
