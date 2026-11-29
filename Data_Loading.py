import os
import cv2
import numpy as np
import albumentations as A
from albumentations.pytorch import ToTensorV2
from torch.utils.data import Dataset, DataLoader

# --- PHASE 1: SIMPLIFIED AUGMENTATIONS ---
# We keep the augmentations because they help the model generalize, 
# but they are much faster than N4/Skull-Stripping.
def get_augmentations():
    return A.Compose([
        A.ShiftScaleRotate(shift_limit=0.05, scale_limit=0.05, rotate_limit=15, p=0.5),
        A.HorizontalFlip(p=0.5),
        A.RandomBrightnessContrast(p=0.2),
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ToTensorV2()
    ])

# --- DATASET CLASS: FAST LOADING ---
class BrainTumorDataset(Dataset):
    def __init__(self, image_dir, transform=None):
        if not os.path.exists(image_dir):
            raise FileNotFoundError(f"❌ Directory not found: {image_dir}")

        self.images = []
        self.labels = []
        self.transform = transform
        self.label_map = {"glioma": 0, "meningioma": 1, "notumor": 2, "pituitary": 3}

        # Loop through categories in the PROCESSED folder
        for folder_name in os.listdir(image_dir):
            folder_path = os.path.join(image_dir, folder_name)
            if not os.path.isdir(folder_path) or folder_name.startswith('.'):
                continue

            clean_label = folder_name.lower().strip()
            if clean_label in self.label_map:
                for file in os.listdir(folder_path):
                    if file.lower().endswith(('.png', '.jpg', '.jpeg')):
                        self.images.append(os.path.join(folder_path, file))
                        self.labels.append(self.label_map[clean_label])

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_path = self.images[idx]
        label = self.labels[idx]

        # FAST LOAD: Use OpenCV to read the already processed image
        image = cv2.imread(img_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB) # Ensure 3 channels for CNN

        if self.transform:
            image = self.transform(image=image)['image']

        return image, label

# --- PATH RESOLUTION ---
def load_data():
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    
    # POINT THIS TO YOUR NEW PROCESSED FOLDER
    processed_path = os.path.join(BASE_DIR, "Processed_Training")

    if not os.path.exists(processed_path):
        print(f"❌ Could not find {processed_path}. Check your preprocess script folder name.")
        return None

    print(f"🚀 Loading PRE-PROCESSED data from: {processed_path}")
    dataset = BrainTumorDataset(image_dir=processed_path, transform=get_augmentations())
    
    # num_workers=4 helps Mac load images in the background while GPU is training
    return DataLoader(dataset, batch_size=32, shuffle=True, num_workers=4)

if __name__ == "__main__":
    train_loader = load_data()
    if train_loader:
        print(f"✅ Success! Loaded {len(train_loader.dataset)} pre-processed images.")