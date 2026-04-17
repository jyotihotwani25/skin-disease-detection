import streamlit as st
import tensorflow as tf
from tensorflow import keras
import numpy as np
from PIL import Image
import cv2
import os

# Page configuration
st.set_page_config(
    page_title="Skin Disease Classification",
    initial_sidebar_state="expanded"
)
st.set_page_config(layout="wide")
# Class labels for skin diseases
CLASS_LABELS = [
    "Actinic keratosis (akiec)",
    "Basal cell carcinoma (bcc)",
    "Benign keratosis (bkl)",
    "Dermatofibroma (df)",
    "Melanoma (mel)",
    "Melanocytic nevus (nv)",
    "Vascular lesion (vasc)"
]

# Model path - configure this
MODEL_PATH = "skin_model.keras"  # Change this to your model path

# Model loading with caching
@st.cache_resource
def load_model(model_path):
    """Load the trained model from disk."""
    try:
        if not os.path.exists(model_path):
            st.error(f"Model file not found: {model_path}")
            return None
        model = keras.models.load_model(model_path, compile=False)
        return model
    except Exception as e:
        st.error(f"Error loading model: {str(e)}")
        return None

def preprocess_image(image, target_size=(224, 224)):
    """Preprocess image for model prediction."""
    # Resize image
    image = image.resize(target_size)
    # Convert to array
    img_array = np.array(image)
    # Ensure RGB
    if img_array.shape[-1] != 3:
        img_array = cv2.cvtColor(img_array, cv2.COLOR_GRAY2RGB)
    # Expand dimensions
    img_array = np.expand_dims(img_array, axis=0)
    # Apply EfficientNet preprocessing
    img_array = tf.keras.applications.efficientnet.preprocess_input(img_array)
    return img_array

def predict_image(model, preprocessed_image):
    """Make prediction on preprocessed image."""
    predictions = model.predict(preprocessed_image, verbose=0)
    return predictions[0]

def compute_image_gradients(image):
    """
    Compute image gradients using Sobel operator.
    Demonstrates vector calculus concepts: gradient as directional derivative.
    """
    # Convert to grayscale
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    else:
        gray = image
    
    # Apply Sobel operator to compute gradients
    # Sobel X: horizontal gradient (∂I/∂x)
    sobel_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    
    # Sobel Y: vertical gradient (∂I/∂y)
    sobel_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    
    # Gradient magnitude: ||∇I|| = sqrt((∂I/∂x)² + (∂I/∂y)²)
    gradient_magnitude = np.sqrt(sobel_x**2 + sobel_y**2)
    
    # Normalize for display
    gradient_magnitude = np.uint8(255 * gradient_magnitude / np.max(gradient_magnitude))
    
    return gray, sobel_x, sobel_y, gradient_magnitude

def main():
    st.title("Skin Disease Classification System")
    st.markdown("### Deep Learning-Based Diagnostic Support Tool")
    
    # Load model
    model = load_model(MODEL_PATH)
    
    if model is None:
        st.warning("Please ensure the model file exists at the specified path.")
        st.info(f"Current model path: {MODEL_PATH}")
        st.info("Expected model input shape: (224, 224, 3)")
        st.info(f"Expected output classes: {len(CLASS_LABELS)}")
        return
    
    # File uploader
    st.markdown("---")
    uploaded_file = st.file_uploader(
        "Upload a skin lesion image",
        type=["jpg", "jpeg", "png"],
        help="Upload an image of a skin lesion for classification"
    )
    
    if uploaded_file is not None:
        # Load and display original image
        image = Image.open(uploaded_file).convert("RGB")
        
        st.markdown("## Classification Results")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("### Uploaded Image")
            st.image(image, use_container_width=True)
        
        with col2:
            # Preprocess and predict
            with st.spinner("Analyzing image..."):
                preprocessed_img = preprocess_image(image)
                predictions = predict_image(model, preprocessed_img)
            
            # Get top prediction
            predicted_class_idx = np.argmax(predictions)
            confidence = float(predictions[predicted_class_idx]) * 100
            predicted_label = CLASS_LABELS[predicted_class_idx]
            
            st.markdown("### Prediction")
            st.metric("Predicted Class", predicted_label)
            st.metric("Confidence", f"{confidence:.2f}%")
            
            # Top 3 predictions
            st.markdown("### Top 3 Predictions")
            top_3_indices = np.argsort(predictions)[-3:][::-1]
            
            for idx in top_3_indices:
                prob = float(predictions[idx]) * 100
                label = CLASS_LABELS[idx]
                st.progress(float(prob / 100))
                st.text(f"{label}: {prob:.2f}%")
        
        # Disclaimer
        st.markdown("---")
        st.warning(
            "**Disclaimer:** This is not a medical diagnosis. "
            "Please consult a qualified dermatologist for proper medical evaluation and treatment."
        )
        
        # Vector Calculus Section
        st.markdown("---")
        st.markdown("## Vector Calculus Application: Image Gradient Analysis")
        st.markdown(
            "The gradient of an image represents the directional change in pixel intensity. "
            "The Sobel operator computes partial derivatives (∂I/∂x, ∂I/∂y) to detect edges."
        )
        
        # Compute gradients
        img_array = np.array(image)
        gray, sobel_x, sobel_y, gradient_magnitude = compute_image_gradients(img_array)
        
        # Display gradient analysis
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.markdown("#### Original (Grayscale)")
            st.image(gray, use_container_width=True, clamp=True)
            st.caption("Original image intensity I(x,y)")
        
        with col2:
            st.markdown("#### Horizontal Gradient (∂I/∂x)")
            st.image(np.abs(sobel_x), use_container_width=True, clamp=True)
            st.caption("Vertical edge detection")
        
        with col3:
            st.markdown("#### Vertical Gradient (∂I/∂y)")
            st.image(np.abs(sobel_y), use_container_width=True, clamp=True)
            st.caption("Horizontal edge detection")
        
        st.markdown("#### Gradient Magnitude: ||∇I||")
        st.image(gradient_magnitude, use_container_width=True, clamp=True, channels="GRAY")
        st.caption("Edge detection using gradient magnitude: √((∂I/∂x)² + (∂I/∂y)²)")
        
        # Mathematical explanation
        with st.expander("Mathematical Background"):
            st.latex(r"\nabla I = \left[\frac{\partial I}{\partial x}, \frac{\partial I}{\partial y}\right]")
            st.markdown("The gradient vector points in the direction of maximum intensity increase.")
            st.latex(r"||\nabla I|| = \sqrt{\left(\frac{\partial I}{\partial x}\right)^2 + \left(\frac{\partial I}{\partial y}\right)^2}")
            st.markdown("The magnitude represents the rate of change and highlights edges in the image.")

if __name__ == "__main__":
    main()