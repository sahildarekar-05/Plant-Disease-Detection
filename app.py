import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import json

model = tf.keras.models.load_model(
    "plant_disease_model.h5"
)

with open("class_indices.json", "r") as f:
    class_indices = json.load(f)

with open("disease_info/disease_data.json", "r") as f:
    disease_data = json.load(f)

def load_and_preprocess_image(image, target_size=(128, 128)):
    image = image.convert("RGB")
    image = image.resize(target_size)
    img_array = np.array(image)
    img_array = img_array.astype("float32") / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    return img_array

# Function to Format Disease Names
def format_disease_name(name):
    name = name.replace("___", " - ")
    name = name.replace("_", " ")
    return name

st.title("🌿 Plant Disease Detection System")
st.write(
    "Upload a plant leaf image and the AI model will predict the disease."
)
uploaded_image = st.file_uploader(
    "Upload Leaf Image",
    type=["jpg", "png", "jpeg"]

)

# If Image Uploaded
if uploaded_image is not None:
    
    # Open Image
    image = Image.open(uploaded_image)

    # Display Uploaded Image
    st.image(
        image,
        caption="Uploaded Image",
        use_container_width=True
    )
    
    
    # Predict Button
if st.button("Predict Disease"):
     
    # Preprocess Image
    processed_image = load_and_preprocess_image(image)
    
    # Predict
    predictions = model.predict(processed_image)
    
    # Predicted Index
    predicted_index = np.argmax(predictions)
    
    # Confidence Score
    confidence = np.max(predictions)
    
    # Disease Name
    predicted_class_name = class_indices[str(predicted_index)]
    
    # Format Disease Name
    formatted_name = format_disease_name(predicted_class_name )
    
    # Display Prediction
    st.success(f"Predicted Disease: {formatted_name}")
    
    # Display Confidence
    st.info( f"Confidence Score: {confidence * 100:.2f}%")
    
    # Disease Information
    if predicted_class_name in disease_data:
        st.subheader("Disease Description")
        st.write(disease_data[predicted_class_name]["description"] )
        st.subheader("Recommended Remedy")
        st.write(disease_data[predicted_class_name]["remedy"])

with open("class_indices.json", "r") as f:
    class_indices = json.load(f)

# Function to Format Disease Names

def format_disease_name(name):
    name = name.replace("___", " - ")
    name = name.replace("_", " ")
    return name