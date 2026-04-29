import tensorflow as tf
import cv2
import os

model = tf.keras.models.load_model("classifier_model.h5")
print("GOOD IMAGES:")
for img_name in os.listdir("C:/VIT/College/Course projects/MFAI/dataset/capsule/test/good")[:5]:
    path = f"C:/VIT/College/Course projects/MFAI/dataset/capsule/test/good/{img_name}"
    img = cv2.imread(path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (128, 128)) / 255.0
    pred = model.predict(img.reshape(1, 128, 128, 3), verbose=0)
    print(f"{img_name} -> {pred[0][0]:.4f}")

print("\nDEFECTIVE IMAGES:")
for img_name in os.listdir("C:/VIT/College/Course projects/MFAI/dataset/capsule/test/crack")[:5]:
    path = f"C:/VIT/College/Course projects/MFAI/dataset/capsule/test/crack/{img_name}"
    img = cv2.imread(path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (128, 128)) / 255.0
    pred = model.predict(img.reshape(1, 128, 128, 3), verbose=0)
    print(f"{img_name} -> {pred[0][0]:.4f}")
