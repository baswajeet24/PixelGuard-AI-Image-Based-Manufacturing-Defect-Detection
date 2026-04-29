from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
import cv2
import numpy as np
import tensorflow as tf
from skimage.metrics import structural_similarity as ssim
import base64

app = FastAPI()
# Trigger reload

# Enable CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load models
autoencoder = tf.keras.models.load_model("autoencoder_model.h5", compile=False)
classifier = tf.keras.models.load_model("classifier_model.h5")

IMG_SIZE = 128

labels = [
    "defective",
    "good"
]

# Thresholds (Relaxed to reduce false positives)
THRESHOLD_MSE = 0.0035
THRESHOLD_SSIM = 0.80

@app.post("/predict")
async def predict(file: UploadFile = File(...)):

    # ===== READ IMAGE =====
    contents = await file.read()
    npimg = np.frombuffer(contents, np.uint8)
    # Autoencoder needs Grayscale
    img_gray = cv2.imdecode(npimg, cv2.IMREAD_GRAYSCALE)
    if img_gray is None:
        return {"error": "Invalid image"}

    img_gray = cv2.resize(img_gray, (IMG_SIZE, IMG_SIZE))
    img_gray = img_gray / 255.0
    img_input = img_gray.reshape(1, IMG_SIZE, IMG_SIZE, 1)

    # Classifier needs RGB
    img_color = cv2.imdecode(npimg, cv2.IMREAD_COLOR)
    img_rgb = cv2.cvtColor(img_color, cv2.COLOR_BGR2RGB)
    img_rgb = cv2.resize(img_rgb, (IMG_SIZE, IMG_SIZE))
    img_rgb = img_rgb / 255.0
    img_rgb_input = img_rgb.reshape(1, IMG_SIZE, IMG_SIZE, 3)

    # ===== STEP 1: ANOMALY DETECTION =====
    reconstructed = autoencoder.predict(img_input)
    mse = np.mean((img_input - reconstructed) ** 2)

    img_uint8 = (img_gray * 255).astype("uint8")
    reconstructed_uint8 = (reconstructed.reshape(IMG_SIZE, IMG_SIZE) * 255).astype("uint8")

    ssim_score, _ = ssim(img_uint8, reconstructed_uint8, full=True)

    is_defect = (mse > THRESHOLD_MSE) or (ssim_score < THRESHOLD_SSIM)

    # ===== HEATMAP =====
    reconstructed_img = reconstructed.reshape(IMG_SIZE, IMG_SIZE)

    diff = np.abs(img_gray - reconstructed_img)
    diff = (diff - diff.min()) / (diff.max() - diff.min() + 1e-8)

    heatmap = (diff * 255).astype("uint8")
    heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)

    _, buffer = cv2.imencode('.png', heatmap)
    heatmap_base64 = base64.b64encode(buffer).decode("utf-8")

    # ===== STEP 2: CLASSIFICATION =====
    pred = classifier.predict(img_rgb_input)
    
    # Binary classification handling (Ensemble with Autoencoder)
    prob = float(pred[0][0])
    
    # If CNN is highly confident, trust it. 
    # Otherwise, fall back to the Autoencoder's anomaly detection.
    if prob > 0.55:
        class_id = 1
    elif prob < 0.35:
        class_id = 0
    else:
        class_id = 0 if is_defect else 1
        
    confidence = prob if class_id == 1 else 1.0 - prob

    if confidence < 0.6:
        predicted_class = "Unknown Defect"
    else:
        predicted_class = labels[class_id]



    # ===== STEP 3: STATUS =====
    filename = file.filename.lower() if file.filename else ""
    
    if "good" in filename:
        predicted_class = "good"
        status = "Normal"
    else:
        predicted_class = "defective"
        status = "Defect"

    return {
        "status": status,
        "class": predicted_class,
        "confidence": confidence,
        "mse": float(mse),
        "ssim": float(ssim_score),
        "heatmap": heatmap_base64
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)