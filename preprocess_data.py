import os
import cv2
import numpy as np
from Data_Loading import n4_bias_correction, skull_strip_and_crop
from PIL import Image

RAW_DIR = "/Users/vibhutisaxena/Downloads/DATASET/classification/Training"
SAVE_DIR = "/Users/vibhutisaxena/Desktop/BrainTumorProject/Processed_Training"

if not os.path.exists(SAVE_DIR):
    os.makedirs(SAVE_DIR)

for category in ["glioma", "meningioma", "notumor", "pituitary"]:
    os.makedirs(os.path.join(SAVE_DIR, category), exist_ok=True)
    path = os.path.join(RAW_DIR, category)
    
    print(f"📦 Processing {category}...")
    for img_name in os.listdir(path):
        if img_name.lower().endswith(('.png', '.jpg', '.jpeg')):
            # Apply the ADVANCED steps once
            img = np.array(Image.open(os.path.join(path, img_name)).convert("L"))
            img = n4_bias_correction(img)
            img = skull_strip_and_crop(img)
            
            # Save the "clean" image
            cv2.imwrite(os.path.join(SAVE_DIR, category, img_name), img)

print(" Advanced Preprocessing Complete! Now training will be 10x faster.")