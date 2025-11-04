import torch
import time
import sys
import os

# --- Adjust these paths to correctly import your model and config ---
# Assuming 'src' is a directory in your project root
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), 'src')))

from model import MultiModalFramework

# from config import DEVICE, TABULAR_INPUT_DIM, NUM_CLASSES, MODEL_NAME, MODEL_PATH
# If config is in a different place, adjust import.
# For simplicity, let's define them here or ensure config is accessible.

# --- Manual Configuration (RECOMMENDED: Set these based on your specific model run) ---
# For your Skin Cancer project (ResNet50 backbone):
# TABULAR_INPUT_DIM_SKIN_CANCER = 19
# NUM_CLASSES_SKIN_CANCER = 4
# MODEL_PATH_SKIN_CANCER = "path/to/your/skin_cancer_best_model.pth"
# CNN_MODEL_NAME_SKIN_CANCER = 'resnet50'

# For your Diabetic Retinopathy project (EfficientNet-B0 backbone):
# NUM_CLASSES_DIABETIC_RET = 2
# MODEL_PATH_DIABETIC_RET = "path/to/your/diabetic_ret_best_model.pth"
# CNN_MODEL_NAME_DIABETIC_RET = ''

# --- Choose the configuration you want to test ---
# Example: Testing the Skin Cancer model (adjust these to your needs)
MODEL_NAME_TO_TEST = 'efficientnet_b0'  # 'resnet50' or 'efficientnet_b0'
# TABULAR_INPUT_DIM_DIABETIC_RET = 2
TABULAR_INPUT_DIM_TO_TEST = 2  # 19 for Skin Cancer, 2 for Diabetic Retinopathy
NUM_CLASSES_TO_TEST = 2  # 4 for Skin Cancer, 2 for Diabetic Retinopathy
MODEL_PATH_TO_TEST = "outputs/best_model.pth"  # <--- IMPORTANT: SET YOUR ACTUAL MODEL PATH HERE
# Example: If your model is in outputs/ADNI/best_model.pth
# MODEL_PATH_TO_TEST = "outputs/ADNI/best_model.pth"


# Ensure CUDA is available
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BATCH_SIZE = 1  # Always 1 for single-sample inference time


def get_inference_time(model_path, cnn_name, tab_dim, num_classes):
    """
    Loads a model and measures its average inference time per sample.
    """
    print(f"--- Measuring Inference Time for {cnn_name} ---")
    print(f"Model Path: {model_path}")
    print(f"Tabular Input Dim: {tab_dim}")
    print(f"Number of Classes: {num_classes}")
    print(f"Device: {DEVICE}")

    # 1. Load Model
    try:
        model = MultiModalFramework(
            tabular_input_dim=tab_dim,
            num_classes=num_classes,
            cnn_model_name=cnn_name
        ).to(DEVICE)
        model.load_state_dict(torch.load(model_path, map_location=DEVICE))
        model.eval()  # Set to evaluation mode (CRUCIAL for accurate timing)
        print("Model loaded successfully and set to eval mode.")
    except FileNotFoundError:
        print(f"Error: Model not found at {model_path}. Please check the path.")
        return None
    except Exception as e:
        print(f"Error loading model: {e}")
        return None

    # 2. Create Dummy Input Data (Batch size of 1)
    # Assuming image input (e.g., 3 channels, 224x224 for most CNNs)
    dummy_image = torch.randn(BATCH_SIZE, 3, 224, 224).to(DEVICE)
    dummy_tabular = torch.randn(BATCH_SIZE, tab_dim).to(DEVICE)
    dummy_batch = {"image": dummy_image, "tabular": dummy_tabular}
    print(f"Dummy input created (Image: {dummy_image.shape}, Tabular: {dummy_tabular.shape}).")

    # 3. Warm-up Runs (important for accurate timing, especially on GPU)
    print("Warming up GPU for 10 runs...")
    with torch.no_grad():
        for _ in range(10):
            _ = model(dummy_batch)
    if DEVICE.type == 'cuda':
        torch.cuda.synchronize()  # Wait for GPU to finish warm-up
    print("Warm-up complete.")

    # 4. Measure Inference Time
    num_runs = 100  # Number of times to run the forward pass for averaging
    timings = []
    print(f"Measuring inference time for {num_runs} runs...")
    with torch.no_grad():
        for _ in range(num_runs):
            start_time = time.perf_counter()
            _ = model(dummy_batch)
            if DEVICE.type == 'cuda':
                torch.cuda.synchronize()  # Ensure all GPU operations are finished
            end_time = time.perf_counter()
            timings.append((end_time - start_time) * 1000)  # Convert to milliseconds

    avg_time_ms = sum(timings) / len(timings)
    print(f"\n--- Results ---")
    print(f"Average Inference Time: {avg_time_ms:.2f} ms per sample")

    return avg_time_ms


if __name__ == "__main__":
    # --- Execute the measurement ---
    measured_inference_time = get_inference_time(
        MODEL_PATH_TO_TEST,
        MODEL_NAME_TO_TEST,
        TABULAR_INPUT_DIM_TO_TEST,
        NUM_CLASSES_TO_TEST
    )

    if measured_inference_time is not None:
        print(f"\nFinal value for your paper: {measured_inference_time:.2f} ms")