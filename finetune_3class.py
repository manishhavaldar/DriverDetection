# -*- coding: utf-8 -*-
"""
Transfer learning fine-tune: convert 2-class model to 3-class by:
1. Load existing 2-class checkpoint and weights
2. Expand output layer to 3 classes (initialize new output randomly)
3. Fine-tune on full 3-class dataset
"""
import os
import sys
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import timm
from tqdm import tqdm

# Fix for Windows UTF-8 encoding
if sys.stdout.encoding != 'utf-8':
    sys.stdout.reconfigure(encoding='utf-8')

# ============================================================
# CONFIGURATION
# ============================================================
DATA_DIR = r"C:\Users\manis\OneDrive\Desktop\mini project\DATASET"
OLD_MODEL_PATH = r"C:\Users\manis\OneDrive\Desktop\mini project\classifier_best.pth"
MODEL_OUTPUT = r"C:\Users\manis\OneDrive\Desktop\mini project\classifier_best.pth"

NUM_CLASSES = 3
BATCH_SIZE = 16
IMG_SIZE = 224
EPOCHS = 5  # less epochs needed since we're fine-tuning
LR = 1e-4
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SEED = 42

# ============================================================
# SEED FIX
# ============================================================
torch.manual_seed(SEED)
if DEVICE.startswith("cuda"):
    torch.cuda.manual_seed(SEED)

print(f"[INFO] Device: {DEVICE}")

# ============================================================
# LOAD OLD 2-CLASS CHECKPOINT
# ============================================================
print("[INFO] Loading old 2-class checkpoint...")
old_ckpt = torch.load(OLD_MODEL_PATH, map_location="cpu")
old_classes = old_ckpt.get("classes", ["sleepy", "yawn"])
old_state = old_ckpt.get("model_state", {})
print(f"[INFO] Old checkpoint classes: {old_classes}")

# ============================================================
# CREATE NEW 3-CLASS MODEL
# ============================================================
print("[INFO] Creating new 3-class EfficientNet-B0...")
model = timm.create_model("efficientnet_b0", pretrained=False, num_classes=NUM_CLASSES)

# Load old weights
try:
    # Load all layers except the classifier head
    incompatible = model.load_state_dict(old_state, strict=False)
    print(f"[INFO] Loaded old weights. Incompatible keys: {len(incompatible.missing_keys)}")
    print(f"[INFO] Missing keys (expected, these are new): {incompatible.missing_keys[:3]}")
except Exception as e:
    print(f"[WARN] Could not load state dict: {e}. Using pretrained init instead.")
    # If state loading fails, just use random init

model.to(DEVICE)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=LR)

# ============================================================
# LOAD DATASETS
# ============================================================
print("[INFO] Loading 3-class datasets...")
train_transforms = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(8),
    transforms.ColorJitter(brightness=0.1, contrast=0.1),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

val_transforms = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

train_ds = datasets.ImageFolder(os.path.join(DATA_DIR, "train"), transform=train_transforms)
val_ds = datasets.ImageFolder(os.path.join(DATA_DIR, "val"), transform=val_transforms)

train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

print(f"[INFO] Classes (train): {train_ds.classes}")
print(f"[INFO] Train samples: {len(train_ds)}, Val samples: {len(val_ds)}")

# ============================================================
# FINE-TUNE
# ============================================================
best_val_acc = 0.0

for epoch in range(EPOCHS):
    print(f"\n[EPOCH] Epoch {epoch + 1}/{EPOCHS}")

    # TRAIN
    model.train()
    train_loss = 0.0
    correct = 0
    total = 0

    for images, labels in tqdm(train_loader, desc="Training", ncols=80):
        images = images.to(DEVICE, non_blocking=True)
        labels = labels.to(DEVICE, non_blocking=True)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        train_loss += loss.item()
        _, preds = torch.max(outputs, 1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    train_acc = correct / total if total > 0 else 0.0
    print(f"[TRAIN] Train Loss: {train_loss/len(train_loader):.4f} | Train Acc: {train_acc:.4f}")

    # VALIDATE
    model.eval()
    val_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in tqdm(val_loader, desc="Validating", ncols=80):
            images = images.to(DEVICE, non_blocking=True)
            labels = labels.to(DEVICE, non_blocking=True)

            outputs = model(images)
            loss = criterion(outputs, labels)

            val_loss += loss.item()
            _, preds = torch.max(outputs, 1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

    val_acc = correct / total if total > 0 else 0.0
    print(f"[VAL] Val Loss: {val_loss/len(val_loader):.4f} | Val Acc: {val_acc:.4f}")

    # save best
    if val_acc > best_val_acc:
        best_val_acc = val_acc
        torch.save({
            "model_state": model.state_dict(),
            "classes": train_ds.classes
        }, MODEL_OUTPUT)
        print(f"[SAVE] Saved Best Model to {MODEL_OUTPUT} (Val Acc {val_acc:.4f})")

print(f"\n[DONE] Fine-tuning Completed! Best Val Acc: {best_val_acc:.4f}")
print(f"[INFO] New 3-class checkpoint saved to: {MODEL_OUTPUT}")
