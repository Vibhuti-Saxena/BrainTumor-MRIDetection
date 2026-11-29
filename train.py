import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
from Data_Loading import load_data
from models import get_model
import time

# --- CONFIGURATION ---
# Using MPS is correct, but we'll add a 'catch' for memory
DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
EPOCHS = 10 
BATCH_SIZE = 32
LEARNING_RATE = 0.0001
MODEL_NAMES = ['mobilenet']

def train_model(model_name, train_loader):
    print(f"\n🚀 Phase 3: Training {model_name.upper()}...")
    model = get_model(model_name).to(DEVICE)
    
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    
    # NEW: Gradient Scaler for Mixed Precision (speeds up Mac training)
    scaler = torch.amp.GradScaler('mps') 
    
    history = {'loss': [], 'acc': []}
    best_acc = 0.0
    
    start_time = time.time()

    for epoch in range(EPOCHS):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        
        for images, labels in train_loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            
            optimizer.zero_grad()
            
            # NEW: Wrap forward pass in autocast for better memory management
            with torch.amp.autocast(device_type='mps', enabled=True):
                outputs = model(images)
                loss = criterion(outputs, labels)
            
            # Scaled backward pass
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            
            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
        
        epoch_loss = running_loss / len(train_loader)
        epoch_acc = 100. * correct / total
        
        history['loss'].append(epoch_loss)
        history['acc'].append(epoch_acc)
        
        print(f"Epoch [{epoch+1}/{EPOCHS}] - Loss: {epoch_loss:.4f} - Acc: {epoch_acc:.2f}%")
        
        if epoch_acc > best_acc:
            best_acc = epoch_acc
            torch.save(model.state_dict(), f"best_{model_name}.pth")
            
    end_time = time.time()
    print(f"✅ {model_name.upper()} Finished. Time: {(end_time - start_time)/60:.2f} mins. Best Acc: {best_acc:.2f}%")
    return history

# ... [Keep your plot_results function the same] ...

if __name__ == "__main__":
    # Ensure num_workers is set to 0 if it still hangs, or keep 4 if it moves
    train_loader = load_data()
    
    if train_loader:
        all_results = {}
        for name in MODEL_NAMES:
            all_results[name] = train_model(name, train_loader)
        
        plot_results(all_results)