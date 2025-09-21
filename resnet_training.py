import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, models, transforms
from torch.optim import lr_scheduler
import torch.nn.functional as F
from PIL import Image
import os
from state_clean import AgentState

"""
Original training code for the model.

data_dir="C://Users//ataoz//Desktop//hack//skin_images"  # Resimlerin bulunduğu klasör
# -----------------------------
# 1. Data Augmentation & Normalization
# -----------------------------
data_transforms = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(15),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])  # Imagenet mean/std
])

# -----------------------------
# 2. Dataset & Train/Val/Test Split
# -----------------------------
full_dataset = datasets.ImageFolder(root=data_dir, transform=data_transforms)

# Toplam veri sayısı
dataset_size = len(full_dataset)
train_size = int(0.7 * dataset_size)   # %70 train
val_size = int(0.15 * dataset_size)    # %15 validation
test_size = dataset_size - train_size - val_size  # %15 test

train_dataset, val_dataset, test_dataset = random_split(full_dataset, [train_size, val_size, test_size])

dataloaders = {
    "train": DataLoader(train_dataset, batch_size=32, shuffle=True, num_workers=2),
    "val": DataLoader(val_dataset, batch_size=32, shuffle=False, num_workers=2),
    "test": DataLoader(test_dataset, batch_size=32, shuffle=False, num_workers=2)
}

class_names = full_dataset.classes
num_classes = len(class_names)
print("Sınıflar:", class_names)

# -----------------------------
# 3. Model: ResNet50 Transfer Learning
# -----------------------------
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

model = models.resnet50(pretrained=True)

# Son katmanı değiştiriyoruz (6 sınıf için)
in_features = model.fc.in_features
model.fc = nn.Linear(in_features, num_classes)

model = model.to(device)

# -----------------------------
# 4. Loss, Optimizer, Scheduler
# -----------------------------
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=1e-4, weight_decay=1e-4)
scheduler = lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.1)

# -----------------------------
# 5. Training Loop
# -----------------------------
num_epochs = 15

for epoch in range(num_epochs):
    print(f"Epoch {epoch+1}/{num_epochs}")
    print("-" * 20)

    for phase in ["train", "val"]:
        if phase == "train":
            model.train()
        else:
            model.eval()

        running_loss = 0.0
        running_corrects = 0

        for inputs, labels in dataloaders[phase]:
            inputs = inputs.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()

            with torch.set_grad_enabled(phase == "train"):
                outputs = model(inputs)
                _, preds = torch.max(outputs, 1)
                loss = criterion(outputs, labels)

                if phase == "train":
                    loss.backward()
                    optimizer.step()

            running_loss += loss.item() * inputs.size(0)
            running_corrects += torch.sum(preds == labels.data)

        epoch_loss = running_loss / len(dataloaders[phase].dataset)
        epoch_acc = running_corrects.double() / len(dataloaders[phase].dataset)

        print(f"{phase} Loss: {epoch_loss:.4f} Acc: {epoch_acc:.4f}")

    scheduler.step()

print("✅ Eğitim bitti!")

# -----------------------------
# 6. Test Evaluation
# -----------------------------
model.eval()
correct = 0
total = 0
with torch.no_grad():
    for inputs, labels in dataloaders["test"]:
        inputs, labels = inputs.to(device), labels.to(device)
        outputs = model(inputs)
        _, preds = torch.max(outputs, 1)
        total += labels.size(0)
        correct += (preds == labels).sum().item()

print(f"🎯 Test Accuracy: {100 * correct / total:.2f}%")

# -----------------------------
# 7. Modeli Kaydet
# -----------------------------
torch.save(model.state_dict(), "resnet50_skin.pth")
print("✅ Model kaydedildi!")
"""

# -----------------------------
# Skin Classification Node for LangGraph
# -----------------------------

# Define the class names for skin classification
class_names = ["Acne", "Carcinoma", "Eczema", "Keratosis", "Milia", "Rosacea"]

# Image transformation pipeline for inference
test_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

def load_skin_model():
    """Load the pre-trained skin classification model."""
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    
    # Model architecture definition
    num_classes = len(class_names)  # 6 classes
    model = models.resnet50(pretrained=False)
    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, num_classes)
    
    # Load pre-trained weights
    model_path = os.path.join("resources", "skin_classifier_resnet50.pth")
    try:
        model.load_state_dict(torch.load(model_path, map_location=device))
        print(f"✅ Successfully loaded model from {model_path}")
    except Exception as e:
        print(f"❌ Failed to load model: {e}")
        # Return None to indicate failure
        return None
    
    model = model.to(device)
    model.eval()
    return model, device

def predict_skin_image(model, device, image_path, topk=3):
    """
    Predict skin condition from image.
    
    Args:
        model: The loaded PyTorch model
        device: The device to run inference on
        image_path: Path to the image file
        topk: Number of top predictions to return
        
    Returns:
        A list of tuples (label, confidence) sorted by confidence
    """
    try:
        image = Image.open(image_path).convert("RGB")
        img_tensor = test_transform(image).unsqueeze(0)
        img_tensor = img_tensor.to(device)
        
        with torch.no_grad():
            outputs = model(img_tensor)
            probs = F.softmax(outputs, dim=1)
            top_probs, top_idxs = probs.topk(topk, dim=1)
        
        results = []
        for i in range(topk):
            label = class_names[top_idxs[0][i].item()]
            prob = top_probs[0][i].item()  # As a decimal, not percentage
            results.append((label, prob))
        
        return results
    except Exception as e:
        print(f"❌ Error predicting image: {e}")
        return [("Error", 0.0)]

def skin_classification_node(state):
    """
    Node function for skin classification in the workflow graph.
    
    Args:
        state: The current state containing image_path
        
    Returns:
        Updated state with classification result and confidence
    """
    print("🔍 Starting skin classification...")
    
    # Get the image path from state
    image_path = state.get("image_path")
    if not image_path:
        print("❌ No image path provided in state")
        return {
            **state,
            "classification": "No image",
            "confidence": 0.0,
            "answer": "I need an image to analyze your skin condition."
        }
    
    # Load the model
    model_result = load_skin_model()
    if model_result is None:
        print("❌ Failed to load skin classification model")
        return {
            **state,
            "classification": "Model error",
            "confidence": 0.0,
            "answer": "I'm sorry, there was an error loading the skin classification model."
        }
    
    model, device = model_result
    
    # Predict using the model
    try:
        predictions = predict_skin_image(model, device, image_path)
        top_label, top_confidence = predictions[0]  # Get the top prediction
        
        print(f"✅ Classification successful: {top_label} with confidence {top_confidence:.2f}")
        
        # Include all predictions in state for reference
        all_predictions = [{
            "label": label,
            "confidence": conf
        } for label, conf in predictions]
        
        return {
            **state,
            "classification": top_label,
            "confidence": top_confidence,
            "all_predictions": all_predictions
        }
    except Exception as e:
        print(f"❌ Error during skin classification: {e}")
        return {
            **state,
            "classification": "Error",
            "confidence": 0.0,
            "answer": f"An error occurred while analyzing the image: {str(e)}"
        }