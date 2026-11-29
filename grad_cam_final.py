import torch
import torch.nn as nn
import cv2
import numpy as np
import matplotlib.pyplot as plt
from torchvision import transforms, models
from PIL import Image
from collections import OrderedDict

# --- CONFIGURATION ---
DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
MODEL_TYPE = 'efficientnet' # Your winner (99.79%)
WEIGHTS_PATH = 'best_efficientnet_b0.pth'
TEST_IMAGE = "/Users/vibhutisaxena/Desktop/BrainTumorProject/Processed_Training/pituitary/Tr-pi_0010.jpg" 
CLASSES = ["Glioma", "Meningioma", "No Tumor", "Pituitary"]

class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        self.target_layer.register_forward_hook(self.save_activation)
        self.target_layer.register_full_backward_hook(self.save_gradient)

    def save_activation(self, module, input, output): self.activations = output
    def save_gradient(self, module, grad_input, grad_output): self.gradients = grad_output[0]

    def generate(self, input_tensor, class_idx):
        self.model.zero_grad()
        output = self.model(input_tensor)
        loss = output[0, class_idx]
        loss.backward()
        weights = torch.mean(self.gradients, dim=(2, 3), keepdim=True)
        heatmap = torch.sum(weights * self.activations, dim=1).squeeze()
        heatmap = np.maximum(heatmap.detach().cpu().numpy(), 0)
        heatmap /= (np.max(heatmap) + 1e-8)
        return heatmap

import os
import glob

def run_explainability():
    # --- AUTO-FIND AN IMAGE ---
    folder_path = "/Users/vibhutisaxena/Desktop/BrainTumorProject/Processed_Training/pituitary/"
    # This looks for ANY .jpg or .png in that folder
    available_images = glob.glob(os.path.join(folder_path, "*.[jp][pn]g")) 
    
    if not available_images:
        print(f"❌ Error: No images found in {folder_path}. Please check your path!")
        return
    
    selected_image = available_images[0] # Grab the first one it finds
    print(f"📸 Explaining image: {os.path.basename(selected_image)}")
    # --------------------------

    # 1. Load RAW Model
    model = models.efficientnet_b0()
    model.classifier[1] = nn.Sequential(nn.Dropout(0.3), nn.Linear(1280, 4))
    
    # 2. Clean and Load Weights
    state_dict = torch.load(WEIGHTS_PATH, map_location=DEVICE)
    new_state_dict = OrderedDict()
    for k, v in state_dict.items(): new_state_dict[k.replace('base.', '')] = v
    model.load_state_dict(new_state_dict)
    model.to(DEVICE).eval()

    # 3. Target the Final Convolutional Layer
    target_layer = model.features[-1]
    cam = GradCAM(model, target_layer)

    # 4. Process Image (Using the selected_image variable now)
    img_pil = Image.open(selected_image).convert('RGB')
    transform = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(),
                                    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
    input_tensor = transform(img_pil).unsqueeze(0).to(DEVICE)

    # 5. Predict & Generate Heatmap
    output = model(input_tensor)
    _, pred = torch.max(output, 1)
    heatmap = cam.generate(input_tensor, pred.item())

    # 6. Visualization
    img_cv = cv2.imread(selected_image)
    img_cv = cv2.resize(img_cv, (224, 224))
    heatmap_resize = cv2.resize(heatmap, (224, 224))
    heatmap_color = cv2.applyColorMap(np.uint8(255 * heatmap_resize), cv2.COLORMAP_JET)
    result = cv2.addWeighted(img_cv, 0.6, heatmap_color, 0.4, 0)

    plt.figure(figsize=(10, 5))
    plt.subplot(1, 2, 1); plt.imshow(cv2.cvtColor(img_cv, cv2.COLOR_BGR2RGB)); plt.title("Input MRI")
    plt.subplot(1, 2, 2); plt.imshow(cv2.cvtColor(result, cv2.COLOR_BGR2RGB)); plt.title(f"XAI: {CLASSES[pred.item()]}")
    plt.savefig('clinical_explainability_proof.png')
    print("✅ Heatmap saved as 'clinical_explainability_proof.png'")
    plt.show()

if __name__ == "__main__":
    run_explainability()