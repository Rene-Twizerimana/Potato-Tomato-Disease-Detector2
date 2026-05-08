import gradio as gr
import tensorflow as tf
import numpy as np
from PIL import Image
import joblib

# Load class labels
classes = joblib.load("crop_classes.pkl")

# Add recommendations for each disease/class
recommendations = {
    "Healthy": "Your crop looks healthy! Continue regular care and monitoring.",
    "Early Blight": "Apply fungicides and remove infected leaves to prevent spread.",
    "Late Blight": "Isolate infected plants and treat immediately with approved fungicides.",
    "Powdery Mildew": "Improve airflow and apply antifungal treatments to affected areas."
}

# Load TFLite model
interpreter = tf.lite.Interpreter(model_path="crop_model.tflite")
interpreter.allocate_tensors()

input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

def predict(image):
    # Preprocess image
    img = image.resize((32, 32))
    img_array = np.array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0).astype(np.float32)
    
    # Run inference
    interpreter.set_tensor(input_details[0]['index'], img_array)
    interpreter.invoke()
    pred = interpreter.get_tensor(output_details[0]['index'])[0]
    
    class_idx = np.argmax(pred)
    class_name = classes[class_idx]

    # Recommendation message
    recommendation_msg = recommendations.get(class_name, "No recommendation available.")
    
    # Return two outputs: prediction and recommendation
    return class_name, recommendation_msg

# Gradio interface
demo = gr.Interface(
    fn=predict,
    inputs=gr.Image(type="pil", label="Upload a leaf image"),
    outputs=[
        gr.Text(label="Disease Prediction"),
        gr.Text(label="Recommendation")
    ],
    title="Crop Disease Detector",
    description="""
    Upload a leaf image from your farm.
    The model predicts the disease and provides a recommendation for treatment or care.
    Accuracy ~83%. For best results, upload clear images of leaves.
    """
)

if __name__ == "__main__":
    demo.launch()
