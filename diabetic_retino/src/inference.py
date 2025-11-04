import torch
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image
import joblib
import os
from werkzeug.utils import secure_filename
from flask import Flask, request, jsonify
from flask_cors import CORS
import numpy as np

# --- Flask App Initialization ---
app = Flask(__name__)
CORS(app) # Enable Cross-Origin Resource Sharing

# --- Configuration ---
MODEL_PATH = "outputs/best_model.pth"
SCALER_PATH = "outputs/scaler.joblib"
UPLOAD_FOLDER = 'temp_uploads'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

TABULAR_INPUT_DIM = 2 # BCVA, CST
NUM_CLASSES = 2       # 0 (No DME), 1 (DME)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# --- ✅ UPDATED CLASS MAP ---
# Map model output index to a human-readable class name
CLASS_MAP = {
    0: "No DME Detected",
    1: "DME Detected (Diabetic Macular Edema)"
}

# --- Load Model and Preprocessors ---
try:
    # Import your model architecture
    from model import MultiModalFramework

    # Load the trained model
    model = MultiModalFramework(
        tabular_input_dim=TABULAR_INPUT_DIM,
        num_classes=NUM_CLASSES,
        cnn_model_name='efficientnet_b0'  # <-- ADD THIS LINE
    ).to(DEVICE)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    model.eval()

    scaler = joblib.load(SCALER_PATH)

    image_transforms = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    print("Model and preprocessors loaded successfully.")

except Exception as e:
    print(f"Error loading model or preprocessors: {e}")
    model = None


def predict_single(image_path: str, bcva: float, cst: float):
    if model is None:
        raise RuntimeError("Model is not loaded. Cannot make predictions.")

    # 1. Preprocess the Image
    image = Image.open(image_path).convert("RGB")
    image_tensor = image_transforms(image).unsqueeze(0).to(DEVICE)

    # 2. Preprocess the Tabular Data
    scaled_features = scaler.transform([[bcva, cst]])
    tabular_tensor = torch.tensor(scaled_features, dtype=torch.float32).to(DEVICE)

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

    if 'image' not in request.files:
        return jsonify({"error": "No image file provided"}), 400
    file = request.files['image']
    if file.filename == '':
        return jsonify({"error": "No selected file"}), 400

    required_fields = ['bcva', 'cst']
    if not all(field in request.form for field in required_fields):
        return jsonify({"error": f"Missing data, required fields are: {required_fields}"}), 400

    if file:
        filename = secure_filename(file.filename)
        image_path = os.path.join(UPLOAD_FOLDER, filename)
        file.save(image_path)

        try:
            bcva = float(request.form['bcva'])
            cst = float(request.form['cst'])

            prediction_result = predict_single(image_path, bcva, cst)
            return jsonify(prediction_result)

        except Exception as e:
            return jsonify({"error": f"An error occurred during prediction: {str(e)}"}), 500
        finally:
            if os.path.exists(image_path):
                os.remove(image_path)

    return jsonify({"error": "Invalid file format"}), 400


# --- Run Flask App ---
if __name__ == "__main__":
    print("Starting Flask server...")
    app.run(host='0.0.0.0', port=5002, debug=True)