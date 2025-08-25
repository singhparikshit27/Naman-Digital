import streamlit as st
from tensorflow.keras.models import load_model
from PIL import Image
import numpy as np
import json
import os

# page configuration
st.set_page_config(layout="wide", page_title="Instant Animal Classifier")

#  Model & Class Loading 
@st.cache_resource
def load_model_and_classes():
    """Load the trained model and class names from disk."""
    model_path = 'animal_classifier_model.h5'
    classes_path = 'animal_classes.json'

    if not os.path.exists(model_path) or not os.path.exists(classes_path):
        st.error("Model or class file not found! Please run the 'train_model.py' script first to generate the necessary files.")
        return None, None
        
    try:
        model = load_model(model_path)
        with open(classes_path, 'r') as f:
            class_names = json.load(f)
        return model, class_names
    except Exception as e:
        st.error(f"Error loading model or class file: {e}")
        return None, None

model, class_names = load_model_and_classes()

#  Prediction Function 
def predict(model, img, class_names):
    """Makes a prediction on a single image."""
    # Preprocess the image to match the model's input requirements
    img_resized = img.resize((150, 150))
    img_array = np.array(img_resized) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    # Make the prediction
    predictions = model.predict(img_array)
    predicted_class_index = str(np.argmax(predictions[0]))
    confidence = np.max(predictions[0])
    predicted_class_name = class_names.get(predicted_class_index, "Unknown")
    
    return predicted_class_name, confidence

# Streamlit UI 
st.title("🐾 Instant Animal Classifier")
st.write("This app uses a pre-trained model to identify animals in your images.")

if model is not None:
    uploaded_file = st.file_uploader("Upload an image...", type=["png", "jpg", "jpeg"])

    if uploaded_file is not None:
        image = Image.open(uploaded_file).convert("RGB")
        
        col1, col2 = st.columns([1, 2])
        with col1:
            
            st.image(image, caption="Your Image", use_container_width=True)

        with col2:
            with st.spinner("AI is thinking..."):
                predicted_class, confidence = predict(model, image, class_names)
                
                st.success(f"**I'm {confidence:.1%} sure this is a {predicted_class.capitalize()}!**")
                
                
                st.progress(int(confidence * 100))
else:
    st.info("Model not loaded. Please run 'train_model.py' to create and save your model.")