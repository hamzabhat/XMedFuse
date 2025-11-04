import torch
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image
import joblib
import numpy as np
import os
from werkzeug.utils import secure_filename
from flask import Flask, request, jsonify
from flask_cors import CORS

# --- Flask App Initialization ---
app = Flask(__name__)
CORS(app) # Enable Cross-Origin Resource Sharing

# --- Configuration ---
MODEL_PATH = "outputs/best_model.pth"
SCALER_PATH = "outputs/scaler.joblib"
ENCODER_PATH = "outputs/one_hot_encoder.joblib"
UPLOAD_FOLDER = 'temp_uploads' # Folder to temporarily store uploaded images
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# This should match the configuration used during training
TABULAR_INPUT_DIM = 19
NUM_CLASSES = 4
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Map model output index to a human-readable class name
CLASS_MAP = {
    0: "Non-cancerous lesion",
    1: "Actinic Keratosis (akiec)",
    2: "Basal Cell Carcinoma (bcc)",
    3: "Melanoma (mel)"
}

# --- Load Model and Preprocessors ---
try:
    # Import your model architecture
    from model import MultiModalFramework

    # Load the trained model
    model = MultiModalFramework(
        tabular_input_dim=TABULAR_INPUT_DIM,
        num_classes=NUM_CLASSES,
    ).to(DEVICE)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    model.eval()  # Set model to evaluation mode

    # Load the saved scaler and encoder
    scaler = joblib.load(SCALER_PATH)
    one_hot_encoder = joblib.load(ENCODER_PATH)

    # Define the image transformations (must be the same as validation transforms)
    image_transforms = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    print("Model and preprocessors loaded successfully.")

except Exception as e:
    print(f"Error loading model or preprocessors: {e}")
    # You might want to handle this more gracefully, but for now, it will prevent the app from starting.
    model = None


def predict_single(image_path: str, age: int, sex: str, localization: str):
    """
    Makes a prediction on a single image and its corresponding tabular data.
    """
    if model is None:
        raise RuntimeError("Model is not loaded. Cannot make predictions.")

    # 1. Preprocess the Image
    image = Image.open(image_path).convert("RGB")
    image_tensor = image_transforms(image).unsqueeze(0).to(DEVICE)  # Add batch dimension

    # 2. Preprocess the Tabular Data
    # The scaler and encoder expect a 2D array, so we wrap the inputs in lists
    scaled_age = scaler.transform([[age]])
    encoded_categoricals = one_hot_encoder.transform([[sex, localization]])

    # Combine into a single feature vector
    tabular_features = np.concatenate([scaled_age, encoded_categoricals], axis=1)
    tabular_tensor = torch.tensor(tabular_features, dtype=torch.float32).to(DEVICE)

    # 3. Make Prediction
    with torch.no_grad():
        model_batch = {"image": image_tensor, "tabular": tabular_tensor}
        outputs = model(model_batch)

    # 4. Interpret Output
    probs = F.softmax(outputs["logits"], dim=1)
    confidence, predicted_idx = torch.max(probs, 1)

    predicted_class = CLASS_MAP[predicted_idx.item()]

    return {
        "predicted_class": predicted_class,
        "confidence": f"{confidence.item():.2%}",
        "all_probabilities": {CLASS_MAP[i]: f"{p.item():.2%}" for i, p in enumerate(probs[0])}
    }


# --- API Endpoint ---
@app.route('/predict', methods=['POST'])
def handle_prediction():
    if model is None:
        return jsonify({"error": "Model is not loaded, server cannot process requests."}), 500

    # Check if an image file is part of the request
    if 'image' not in request.files:
        return jsonify({"error": "No image file provided"}), 400

    file = request.files['image']

    # Check if the file has a name
    if file.filename == '':
        return jsonify({"error": "No selected file"}), 400

    # Check for required form data
    required_fields = ['age', 'sex', 'localization']
    if not all(field in request.form for field in required_fields):
        return jsonify({"error": f"Missing data, required fields are: {required_fields}"}), 400

    if file:
        filename = secure_filename(file.filename)
        image_path = os.path.join(UPLOAD_FOLDER, filename)
        file.save(image_path)

        try:
            # Get tabular data from the form
            age = int(request.form['age'])
            sex = request.form['sex']
            localization = request.form['localization']

            # Make prediction
            prediction_result = predict_single(image_path, age, sex, localization)

            return jsonify(prediction_result)

        except Exception as e:
            # Handle potential errors during prediction
            return jsonify({"error": f"An error occurred during prediction: {str(e)}"}), 500
        finally:
            # Clean up the saved image file
            if os.path.exists(image_path):
                os.remove(image_path)

    return jsonify({"error": "Invalid file format"}), 400


# --- Run Flask App ---
if __name__ == "__main__":
    # To run the app, navigate to the `src` directory and run `python inference.py`
    # The API will be available at http://127.0.0.1:5001
    print("Starting Flask server...")
    app.run(host='0.0.0.0', port=5001, debug=True)
