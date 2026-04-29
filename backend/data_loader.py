import os
import cv2
import numpy as np

IMG_SIZE = 128

def load_images(folder):
    images = []
    
    for file in os.listdir(folder):
        img_path = os.path.join(folder, file)
        
        img = cv2.imread(img_path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
        
        img = img / 255.0
        
        images.append(img)
    
    images = np.array(images)
    images = images.reshape(-1, IMG_SIZE, IMG_SIZE, 1)
    
    return images