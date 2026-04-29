"""
Improved CNN Classifier with Data Augmentation
- Data augmentation using ImageDataGenerator
- Stronger CNN architecture with 3 Conv layers
- Trains for 50+ epochs
- Includes dropout for regularization
"""

import tensorflow as tf
from tensorflow.keras import layers, models, callbacks
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import numpy as np
import os
from sklearn.utils.class_weight import compute_class_weight

IMG_SIZE = 128
BATCH_SIZE = 16
EPOCHS = 100

# Training data path
TRAIN_DATA_PATH = r"C:\VIT\College\Course projects\MFAI\dataset\capsule\train"

def build_classifier():
    """
    Transfer Learning with MobileNetV2
    """
    base_model = tf.keras.applications.MobileNetV2(
        input_shape=(IMG_SIZE, IMG_SIZE, 3),
        include_top=False,
        weights='imagenet'
    )
    # Freeze the base model initially
    base_model.trainable = False

    model = models.Sequential([
        base_model,
        layers.GlobalAveragePooling2D(),
        layers.Dense(128, activation='relu'),
        layers.Dropout(0.2),
        layers.Dense(1, activation='sigmoid')  # Update for binary classification
    ])

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss=tf.keras.losses.BinaryCrossentropy(),
        metrics=['accuracy']
    )

    return model

def create_data_generators():
    """
    Create ImageDataGenerators with augmentation for training and validation.
    """
    train_datagen = ImageDataGenerator(
        rescale=1./255,
        rotation_range=20,
        zoom_range=0.1,
        width_shift_range=0.1,
        height_shift_range=0.1,
        horizontal_flip=True,
        fill_mode='nearest',
        validation_split=0.15
    )

    return train_datagen

def train_classifier():
    """Train the classifier using flow_from_directory."""
    print("=" * 60)
    print(" CNN CLASSIFIER TRAINING")
    print("=" * 60)
    print(f"Data Path: {TRAIN_DATA_PATH}")
    print(f"Image Size: {IMG_SIZE}x{IMG_SIZE}")
    print(f"Batch Size: {BATCH_SIZE}")
    print(f"Epochs: {EPOCHS}")
    print()

    # Build model
    print(" Building CNN architecture...")
    model = build_classifier()
    model.summary()
    print()

    # Create data generators
    print(" Setting up data augmentation...")
    datagen = create_data_generators()

    import pandas as pd
    
    filepaths = []
    labels = []
    for folder in os.listdir(TRAIN_DATA_PATH):
        folder_path = os.path.join(TRAIN_DATA_PATH, folder)
        if os.path.isdir(folder_path):
            label = 'good' if folder.lower() == 'good' else 'defective'
            for file in os.listdir(folder_path):
                if file.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tiff')):
                    filepaths.append(os.path.join(folder_path, file))
                    labels.append(label)
    
    df = pd.DataFrame({'filename': filepaths, 'class': labels})

    # Load training data
    print(" Loading training images from directory...")
    train_generator = datagen.flow_from_dataframe(
        dataframe=df,
        x_col='filename',
        y_col='class',
        target_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH_SIZE,
        color_mode='rgb',
        class_mode='binary',
        subset='training'
    )

    # Load validation data
    validation_generator = datagen.flow_from_dataframe(
        dataframe=df,
        x_col='filename',
        y_col='class',
        target_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH_SIZE,
        color_mode='rgb',
        class_mode='binary',
        subset='validation'
    )

    print(f"Training samples: {train_generator.samples}")
    print(f"Validation samples: {validation_generator.samples}")
    print(f"Classes: {train_generator.class_indices}")
    print()

    # Calculate class weights
    print("Calculating class weights...")
    classes = train_generator.classes
    weights = compute_class_weight(
        class_weight='balanced',
        classes=np.unique(classes),
        y=classes
    )
    class_weights = dict(enumerate(weights))
    print(f"Class Weights: {class_weights}")
    print()

    # Callbacks
    lr_reduction = callbacks.ReduceLROnPlateau(
        monitor='val_loss', 
        patience=5, 
        verbose=1, 
        factor=0.2, 
        min_lr=1e-6
    )
    early_stopping = callbacks.EarlyStopping(
        monitor='val_loss',
        patience=10,
        restore_best_weights=True,
        verbose=1
    )

    # Train model
    print("Training in progress...")
    history = model.fit(
        train_generator,
        steps_per_epoch=train_generator.samples // BATCH_SIZE,
        epochs=EPOCHS,
        validation_data=validation_generator,
        validation_steps=max(1, validation_generator.samples // BATCH_SIZE),
        class_weight=class_weights,
        callbacks=[lr_reduction, early_stopping],
        verbose=1
    )

    # Save model
    print("\n Saving model...")
    model.save("classifier_model.h5")
    print(" Model saved to classifier_model.h5")

    # Print final metrics
    print()
    print("=" * 60)
    print(" TRAINING SUMMARY")
    print("=" * 60)
    print(f"Final Training Accuracy: {history.history['accuracy'][-1]:.4f}")
    print(f"Final Validation Accuracy: {history.history['val_accuracy'][-1]:.4f}")
    print(f"Final Training Loss: {history.history['loss'][-1]:.4f}")
    print(f"Final Validation Loss: {history.history['val_loss'][-1]:.4f}")
    print()
    print(" Training complete!")

if __name__ == "__main__":
    train_classifier()