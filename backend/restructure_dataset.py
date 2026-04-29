"""
Dataset Restructuring Script
Splits test images into train/test (70-80% train, 20-30% test)
Maintains class-wise balance and avoids overwriting files
"""

import os
import shutil
import random
from pathlib import Path

# Configuration
DATASET_ROOT = r"C:\VIT\College\Course projects\MFAI\dataset\capsule"
TRAIN_DIR = os.path.join(DATASET_ROOT, "train")
TEST_DIR = os.path.join(DATASET_ROOT, "test")

TRAIN_SPLIT = 0.75  # 75% to train, 25% to test
RANDOM_SEED = 42

# Classes to process
DEFECT_CLASSES = [
    "crack",
    "faulty_imprint",
    "poke",
    "scratch",
    "squeeze"
]

def ensure_class_folders(base_dir, classes):
    """Create class folders if they don't exist."""
    for cls in classes:
        cls_path = os.path.join(base_dir, cls)
        os.makedirs(cls_path, exist_ok=True)
        print(f"✓ Ensured folder: {cls_path}")

def split_class_images(test_class_path, train_class_path, test_class_path_new, class_name):
    """
    Split images from test class folder into train and test.
    75% → train, 25% → test
    """
    if not os.path.exists(test_class_path):
        print(f"⚠ Test folder not found: {test_class_path}")
        return 0, 0

    # Get all image files
    all_files = [f for f in os.listdir(test_class_path) 
                 if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tiff'))]
    
    if not all_files:
        print(f"⚠ No images found in {test_class_path}")
        return 0, 0

    random.shuffle(all_files)
    split_idx = int(len(all_files) * TRAIN_SPLIT)
    
    train_files = all_files[:split_idx]
    test_files = all_files[split_idx:]

    # Move to train
    for f in train_files:
        src = os.path.join(test_class_path, f)
        dst = os.path.join(train_class_path, f)
        
        # Avoid overwriting
        if os.path.exists(dst):
            base, ext = os.path.splitext(f)
            counter = 1
            while os.path.exists(os.path.join(train_class_path, f"{base}_{counter}{ext}")):
                counter += 1
            dst = os.path.join(train_class_path, f"{base}_{counter}{ext}")
        
        shutil.copy2(src, dst)

    # Copy remaining to test
    for f in test_files:
        src = os.path.join(test_class_path, f)
        dst = os.path.join(test_class_path_new, f)
        
        # Avoid overwriting
        if os.path.exists(dst):
            base, ext = os.path.splitext(f)
            counter = 1
            while os.path.exists(os.path.join(test_class_path_new, f"{base}_{counter}{ext}")):
                counter += 1
            dst = os.path.join(test_class_path_new, f"{base}_{counter}{ext}")
        
        shutil.copy2(src, dst)

    print(f"  {class_name}: {len(train_files)} → train, {len(test_files)} → test")
    return len(train_files), len(test_files)

def main():
    print("=" * 60)
    print("🔄 DATASET RESTRUCTURING SCRIPT")
    print("=" * 60)
    print(f"Dataset Root: {DATASET_ROOT}")
    print(f"Train/Test Split: {TRAIN_SPLIT*100:.0f}% / {(1-TRAIN_SPLIT)*100:.0f}%")
    print()

    # Set seed for reproducibility
    random.seed(RANDOM_SEED)

    # Create train subfolders for defect classes
    print("📁 Creating train folders for defect classes...")
    ensure_class_folders(TRAIN_DIR, DEFECT_CLASSES + ["good"])
    
    print("\n📁 Creating test folders for defect classes...")
    ensure_class_folders(TEST_DIR, DEFECT_CLASSES + ["good"])

    # Process each defect class
    print("\n" + "=" * 60)
    print("📊 SPLITTING IMAGES BY CLASS")
    print("=" * 60)
    
    total_train = 0
    total_test = 0

    for cls in DEFECT_CLASSES:
        test_cls_path = os.path.join(TEST_DIR, cls)
        train_cls_path = os.path.join(TRAIN_DIR, cls)
        test_cls_path_new = os.path.join(TEST_DIR, cls)
        
        train_count, test_count = split_class_images(
            test_cls_path, 
            train_cls_path,
            test_cls_path_new,
            cls
        )
        total_train += train_count
        total_test += test_count

    # Summary
    print("\n" + "=" * 60)
    print("✅ RESTRUCTURING COMPLETE")
    print("=" * 60)
    print(f"Total images moved to train: {total_train}")
    print(f"Total images kept in test: {total_test}")
    print(f"Total images processed: {total_train + total_test}")
    print()
    print("📁 Final Dataset Structure:")
    print(f"   {TRAIN_DIR}/")
    print(f"      good/")
    for cls in DEFECT_CLASSES:
        train_path = os.path.join(TRAIN_DIR, cls)
        count = len([f for f in os.listdir(train_path) 
                     if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tiff'))])
        print(f"      {cls}/ ({count} images)")
    
    print(f"\n   {TEST_DIR}/")
    print(f"      good/")
    for cls in DEFECT_CLASSES:
        test_path = os.path.join(TEST_DIR, cls)
        count = len([f for f in os.listdir(test_path) 
                     if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tiff'))])
        print(f"      {cls}/ ({count} images)")
    
    print("\n✨ Ready for training!")

if __name__ == "__main__":
    main()
