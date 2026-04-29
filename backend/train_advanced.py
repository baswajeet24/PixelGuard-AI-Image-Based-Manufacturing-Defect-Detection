import torch
import torchvision.models as models
import torchvision.transforms as T
import cv2
import numpy as np
import os
from sklearn.neighbors import NearestNeighbors
import pickle
import tqdm

# Setup
device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"Using device: {device}")

# 1. Load Pre-trained ResNet-18 (Feature Extractor)
resnet = models.resnet18(pretrained=True).to(device)
resnet.eval()

# Hooks to extract features from intermediate layers
activation = {}
def get_activation(name):
    def hook(model, input, output):
        activation[name] = output.detach()
    return hook

resnet.layer2.register_forward_hook(get_activation('layer2'))
resnet.layer3.register_forward_hook(get_activation('layer3'))

# Image Preprocessing (ImageNet Standards)
transform = T.Compose([
    T.ToPILImage(),
    T.Resize((224, 224)),
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

TRAIN_DATA_PATH = r"C:\VIT\College\Course projects\MFAI\dataset\capsule\train\good"

def extract_patch_features(img_path):
    img = cv2.imread(img_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img_t = transform(img).unsqueeze(0).to(device)
    
    with torch.no_grad():
        resnet(img_t)
        
    feat2 = activation['layer2'] # Shape: (1, 128, 28, 28)
    feat3 = activation['layer3'] # Shape: (1, 256, 14, 14)
    
    # Upsample feat3 to match feat2 spatial dimensions
    feat3 = torch.nn.functional.interpolate(feat3, size=feat2.shape[2:], mode='bilinear', align_corners=False)
    
    # Concatenate features
    features = torch.cat([feat2, feat3], dim=1) # Shape: (1, 384, 28, 28)
    
    # Flatten spatial dimensions into patches: Shape: (28*28, 384)
    features = features.squeeze(0).permute(1, 2, 0).reshape(-1, features.shape[1]).cpu().numpy()
    
    return features

if __name__ == "__main__":
    print("=" * 60)
    print(" ADVANCED PATCH FEATURE EXTRACTION (MVTec SOTA)")
    print("=" * 60)
    
    patch_features_list = []
    
    files = [f for f in os.listdir(TRAIN_DATA_PATH) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
    print(f"Found {len(files)} normal images for training.")
    
    # Randomly subsample to save memory if needed (we'll use all 219 for now)
    for file in tqdm.tqdm(files, desc="Extracting features"):
        path = os.path.join(TRAIN_DATA_PATH, file)
        patches = extract_patch_features(path)
        patch_features_list.append(patches)
        
    # Stack all patches into a giant memory bank
    memory_bank = np.vstack(patch_features_list)
    print(f"\nMemory Bank Shape: {memory_bank.shape}")
    print("This represents tens of thousands of 'Normal' image patches.")
    
    # Randomly subsample the memory bank by 10% to speed up inference (Coreset Subsampling)
    np.random.seed(42)
    indices = np.random.choice(memory_bank.shape[0], size=int(memory_bank.shape[0] * 0.1), replace=False)
    memory_bank_coreset = memory_bank[indices]
    print(f"Coreset Memory Bank Shape: {memory_bank_coreset.shape}")
    
    print("\nFitting K-Nearest Neighbors model...")
    nbrs = NearestNeighbors(n_neighbors=1, algorithm='ball_tree', n_jobs=-1).fit(memory_bank_coreset)
    
    print("Saving model to 'anomaly_memory_bank.pkl'...")
    with open('anomaly_memory_bank.pkl', 'wb') as f:
        pickle.dump(nbrs, f)
        
    print("✅ Training Complete! The API is ready to use this advanced model.")
