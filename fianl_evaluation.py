import torch
import torch.nn as nn
import torchvision.models as models
from collections import OrderedDict
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import time
from sklearn.metrics import confusion_matrix

# --- ADD THESE TWO LINES ---
from Data_Loading import load_data 
import os

# --- CONFIGURATION ---
DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
MODELS = {
    'ResNet-50': 'best_resnet50.pth',
    'EfficientNet-B0': 'best_efficientnet_b0.pth',
    'MobileNet-V3': 'best_mobilenet.pth'
}
CLASSES = ["Glioma", "Meningioma", "No Tumor", "Pituitary"]

def evaluate_all():
    # This will now work because of the import above
    train_loader = load_data() 
    results = {}

    for name, path in MODELS.items():
        if not os.path.exists(path):
            print(f"⚠️ Skipping {name}: {path} not found.")
            continue
            
        print(f"\n🔍 Evaluating {name}...")
        
        # Initialize the RAW architecture
        if 'ResNet' in name:
            model = models.resnet50()
            in_features = model.fc.in_features
            model.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(in_features, 4))
        elif 'EfficientNet' in name:
            model = models.efficientnet_b0()
            in_features = model.classifier[1].in_features
            model.classifier[1] = nn.Sequential(nn.Dropout(0.3), nn.Linear(in_features, 4))
        elif 'MobileNet' in name:
            model = models.mobilenet_v3_large()
            in_features = model.classifier[3].in_features
            model.classifier[3] = nn.Sequential(nn.Dropout(0.2), nn.Linear(in_features, 4))
            
        model = model.to(DEVICE)
        
        # Clean the state_dict (Removing the 'base.' prefix)
        state_dict = torch.load(path, map_location=DEVICE)
        new_state_dict = OrderedDict()
        for k, v in state_dict.items():
            clean_key = k.replace('base.', '') 
            new_state_dict[clean_key] = v
            
        model.load_state_dict(new_state_dict)
        model.eval()
        
        all_preds, all_labels = [], []
        with torch.no_grad():
            for images, labels in train_loader:
                images, labels = images.to(DEVICE), labels.to(DEVICE)
                outputs = model(images)
                _, preds = torch.max(outputs, 1)
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
        
        acc = 100. * np.sum(np.array(all_preds) == np.array(all_labels)) / len(all_labels)
        results[name] = {'acc': acc, 'preds': all_preds, 'labels': all_labels}
        print(f"✅ {name} Accuracy: {acc:.2f}%")

    return results

# ... [Keep your plot_comparisons function the same] ...
def plot_comparisons(results):
    names = list(results.keys())
    accs = [results[n]['acc'] for n in names]
    
    # 1. Accuracy Bar Chart
    plt.figure(figsize=(10, 5))
    bars = plt.bar(names, accs, color=['#3498db', '#e74c3c', '#2ecc71'])
    plt.ylim(95, 100)
    plt.title('Final Model Accuracy Comparison', fontsize=14, fontweight='bold')
    plt.ylabel('Accuracy (%)')
    for bar in bars:
        yval = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2, yval + 0.1, f'{yval:.2f}%', ha='center', va='bottom')
    plt.savefig('comparison_accuracy.png')
    plt.show()

    # 2. Confusion Matrices (Subplots)
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    for i, name in enumerate(names):
        cm = confusion_matrix(results[name]['labels'], results[name]['preds'])
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[i], 
                    xticklabels=CLASSES, yticklabels=CLASSES, cbar=False)
        axes[i].set_title(f'CM: {name}')
        axes[i].set_xlabel('Predicted')
        axes[i].set_ylabel('Actual')
    
    plt.tight_layout()
    plt.savefig('comparison_confusion_matrices.png')
    plt.show()

if __name__ == "__main__":
    final_results = evaluate_all()
    plot_comparisons(final_results)
    print("\n✅ Evaluation Complete. Graphs saved as 'comparison_accuracy.png' and 'comparison_confusion_matrices.png'")