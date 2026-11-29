import torch
import torch.nn as nn
import torchvision.models as models

class TumorModel(nn.Module):
    def __init__(self, model_name, num_classes=4):
        super(TumorModel, self).__init__()
        
        # 1. RESNET-50 (Residual Specialist)
        if model_name == 'resnet50':
            self.base = models.resnet50(weights='IMAGENET1K_V1')
            in_features = self.base.fc.in_features
            self.base.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(in_features, num_classes))
            
        # 2. EFFICIENTNET-B0 (Efficiency Specialist)
        elif model_name == 'efficientnet_b0':
            self.base = models.efficientnet_b0(weights='IMAGENET1K_V1')
            in_features = self.base.classifier[1].in_features
            self.base.classifier[1] = nn.Sequential(nn.Dropout(0.3), nn.Linear(in_features, num_classes))
            
        # 3. MOBILENET-V3 (The Edge/Hardware Specialist)
        # Replacing Xception/DenseNet with this for Mac compatibility
        elif model_name == 'mobilenet':
            self.base = models.mobilenet_v3_large(weights='IMAGENET1K_V1')
            in_features = self.base.classifier[3].in_features
            self.base.classifier[3] = nn.Sequential(
                nn.Dropout(0.2), 
                nn.Linear(in_features, num_classes)
            )
            
    def forward(self, x):
        return self.base(x)

def get_model(name):
    return TumorModel(model_name=name)

if __name__ == "__main__":
    # Test your final trio
    models_to_test = ['resnet50', 'efficientnet_b0', 'mobilenet']
    
    for m_name in models_to_test:
        try:
            model = get_model(m_name)
            print(f"✅ {m_name.upper()} loaded successfully.")
        except Exception as e:
            print(f"❌ Failed to load {m_name}: {e}")