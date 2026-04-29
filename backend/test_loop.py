import os
import cv2
import numpy as np
import tensorflow as tf

IMG_SIZE = 128

# Load model
model = tf.keras.models.load_model("autoencoder_model.h5", compile=False)

# Dataset path (IMPORTANT: point to test folder)
test_folder = r"C:\VIT\College\Course projects\MFAI\dataset\toothbrush\test"

threshold = 0.00075  # 🔥 calibrated threshold

total = 0
correct = 0

true_positive = 0
false_positive = 0
true_negative = 0
false_negative = 0

for label in os.listdir(test_folder):

    folder_path = os.path.join(test_folder, label)

    if not os.path.isdir(folder_path):
        continue

    for file in os.listdir(folder_path):

        img_path = os.path.join(folder_path, file)

        img = cv2.imread(img_path)
        if img is None:
            continue

        # -------------------------
        # PREPROCESS
        # -------------------------
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
        img = img / 255.0

        img_input = img.reshape(1, IMG_SIZE, IMG_SIZE, 1)

        # -------------------------
        # PREDICT
        # -------------------------
        reconstructed = model.predict(img_input)
        mse = np.mean((img_input - reconstructed) ** 2)

        print(label, file, "MSE:", mse)

        # -------------------------
        # DETECTION LOGIC
        # -------------------------
        predicted_defect = mse > threshold

        actual_defect = (label != "good")

        # -------------------------
        # METRICS
        # -------------------------
        if predicted_defect and actual_defect:
            true_positive += 1
        elif predicted_defect and not actual_defect:
            false_positive += 1
        elif not predicted_defect and not actual_defect:
            true_negative += 1
        else:
            false_negative += 1

        total += 1

# -------------------------
# RESULTS
# -------------------------
print("\n===== FINAL RESULTS =====")

print("Total Images:", total)
print("True Positive (Defect Correct):", true_positive)
print("False Positive (Wrong Defect):", false_positive)
print("True Negative (Correct Normal):", true_negative)
print("False Negative (Missed Defect):", false_negative)

accuracy = (true_positive + true_negative) / total
print("Accuracy:", accuracy)