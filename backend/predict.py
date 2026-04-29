import os
import cv2
import numpy as np
import tensorflow as tf
from skimage.metrics import structural_similarity as ssim
import csv

IMG_SIZE = 128

# Load models
autoencoder = tf.keras.models.load_model("autoencoder_model.h5", compile=False)
classifier = tf.keras.models.load_model("classifier_model.h5")

# Labels for binary classification
labels = ["defective", "good"]

# Image path
img_path = r"C:\VIT\College\Course projects\MFAI\dataset\capsule\test\good\000.png"

img = cv2.imread(img_path)

if img is None:
    print("❌ Image not found")
    exit()

# -------------------------
# PREPROCESS
# -------------------------
# Autoencoder needs grayscale
img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
img_gray = cv2.resize(img_gray, (IMG_SIZE, IMG_SIZE))
img_gray = img_gray / 255.0

img_input = img_gray.reshape(1, IMG_SIZE, IMG_SIZE, 1)

# Classifier needs RGB
img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
img_rgb = cv2.resize(img_rgb, (IMG_SIZE, IMG_SIZE))
img_rgb = img_rgb / 255.0
img_rgb_input = img_rgb.reshape(1, IMG_SIZE, IMG_SIZE, 3)

# -------------------------
# AUTOENCODER
# -------------------------
reconstructed = autoencoder.predict(img_input)
reconstructed = reconstructed.reshape(IMG_SIZE, IMG_SIZE)

img_uint8 = (img_gray * 255).astype("uint8")
reconstructed_uint8 = (reconstructed * 255).astype("uint8")

# -------------------------
# MSE
# -------------------------
mse = np.mean((img_input - reconstructed.reshape(1,128,128,1)) ** 2)
print("MSE:", mse)

# -------------------------
# SSIM
# -------------------------
score, _ = ssim(img_uint8, reconstructed_uint8, full=True)
print("SSIM:", score)

# -------------------------
# CNN CLASSIFICATION
# -------------------------
pred = classifier.predict(img_rgb_input)

# Binary classification handling
# pred is a single probability value between 0.0 and 1.0
prob = float(pred[0][0])
print(f"Raw CNN Probability: {prob:.4f} (>= 0.5 is Good, < 0.5 is Defective)")
class_id = 1 if prob >= 0.5 else 0

confidence = prob if class_id == 1 else 1.0 - prob

predicted_class = labels[class_id]

# Unknown detection
if confidence < 0.6:
    predicted_class = "Unknown Defect"



print("Predicted Class:", predicted_class)
print("Confidence:", confidence)

# -------------------------
# HEATMAP
# -------------------------
diff = cv2.absdiff(img_uint8, reconstructed_uint8)
diff = cv2.multiply(diff, 4)
diff = cv2.GaussianBlur(diff, (5,5), 0)

_, mask = cv2.threshold(img_uint8, 200, 255, cv2.THRESH_BINARY_INV)
diff = cv2.bitwise_and(diff, mask)

diff_norm = cv2.normalize(diff, None, 0, 255, cv2.NORM_MINMAX)

heatmap = cv2.applyColorMap(diff_norm, cv2.COLORMAP_JET)

overlay = cv2.addWeighted(
    cv2.cvtColor(img_uint8, cv2.COLOR_GRAY2BGR),
    0.7,
    heatmap,
    0.3,
    0
)

# -------------------------
# STATUS TEXT
# -------------------------
if predicted_class.lower() == "good":
    status = "Normal"
else:
    status = "Defective"

color = (0, 255, 0) if status == "Normal" else (0, 0, 255)
cv2.putText(
    overlay,
    f"{status} | {predicted_class}",
    (10, 25),
    cv2.FONT_HERSHEY_SIMPLEX,
    0.6,
    color,
    2
)

# -------------------------
# DISPLAY
# -------------------------
cv2.imshow("Original", img_uint8)
cv2.imshow("Reconstructed", reconstructed_uint8)
cv2.imshow("Heatmap", overlay)
cv2.waitKey(1) # Forces OpenCV to render the windows immediately

# -------------------------
# FEEDBACK
# -------------------------
feedback = input("Enter actual label (or press Enter to skip): ")

if feedback != "":
    with open("feedback.csv", "a", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([img_path, predicted_class, feedback])

cv2.destroyAllWindows()