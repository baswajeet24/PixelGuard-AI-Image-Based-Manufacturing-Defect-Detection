from data_loader import load_images
import tensorflow as tf
import numpy as np

# Paths
DATA_PATH = r"C:\VIT\College\Course projects\MFAI\dataset\capsule\train\good"

# Load data
print("📁 Loading good images from training folder...")
train_images = load_images(DATA_PATH)
print(f"✅ Loaded {train_images.shape[0]} images")

# -------------------------
# 🔥 DEEP AUTOENCODER MODEL
# -------------------------
def build_autoencoder():
    input_shape = (128, 128, 1)

    inputs = tf.keras.layers.Input(shape=input_shape)

    # Encoder
    x = tf.keras.layers.Conv2D(128, 3, activation='relu', padding='same')(inputs)
    x = tf.keras.layers.MaxPooling2D(2, padding='same')(x)

    x = tf.keras.layers.Conv2D(64, 3, activation='relu', padding='same')(x)
    x = tf.keras.layers.MaxPooling2D(2, padding='same')(x)

    x = tf.keras.layers.Conv2D(32, 3, activation='relu', padding='same')(x)
    x = tf.keras.layers.MaxPooling2D(2, padding='same')(x)

    # Bottleneck
    x = tf.keras.layers.Conv2D(16, 3, activation='relu', padding='same')(x)

    # Decoder
    x = tf.keras.layers.UpSampling2D(2)(x)
    x = tf.keras.layers.Conv2D(32, 3, activation='relu', padding='same')(x)

    x = tf.keras.layers.UpSampling2D(2)(x)
    x = tf.keras.layers.Conv2D(64, 3, activation='relu', padding='same')(x)

    x = tf.keras.layers.UpSampling2D(2)(x)
    x = tf.keras.layers.Conv2D(128, 3, activation='relu', padding='same')(x)

    outputs = tf.keras.layers.Conv2D(1, 3, activation='sigmoid', padding='same')(x)

    model = tf.keras.Model(inputs, outputs)
    model.compile(optimizer='adam', loss='mse')

    return model

# Build model
print("\n🔨 Building autoencoder architecture...")
autoencoder = build_autoencoder()
autoencoder.summary()

# -------------------------
# IMPROVED TRAINING WITH NOISE
# -------------------------
print("\n" + "=" * 60)
print("🚀 AUTOENCODER TRAINING")
print("=" * 60)
print(f"Epochs: 75 (increased for better learning)")
print(f"Batch Size: 10")
print(f"Gaussian Noise: Applied for robustness")
print()

# Add Gaussian noise to training data for robustness
noise_factor = 0.05
train_images_noisy = train_images + noise_factor * np.random.normal(loc=0.0, scale=1.0, size=train_images.shape)
train_images_noisy = np.clip(train_images_noisy, 0., 1.)

print("📊 Training data prepared with augmentation")
print(f"   Original shape: {train_images.shape}")
print(f"   Noise factor: {noise_factor}")
print()

# Train
print("🎯 Training in progress...")
history = autoencoder.fit(
    train_images_noisy,  # Train on noisy data
    train_images,        # Reconstruct clean data
    epochs=75,
    batch_size=10,
    validation_split=0.1,
    verbose=1
)

# Save
print("\n💾 Saving model...")
autoencoder.save("autoencoder_model.h5")

print("=" * 60)
print("✅ TRAINING COMPLETE")
print("=" * 60)
print(f"Final Training MSE: {history.history['loss'][-1]:.6f}")
print(f"Final Validation MSE: {history.history['val_loss'][-1]:.6f}")
print("✨ Autoencoder saved to autoencoder_model.h5")