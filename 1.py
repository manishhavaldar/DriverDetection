# -*- coding: utf-8 -*-
import os
import sys
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import timm
from tqdm import tqdm

# Fix for Windows UTF-8 encoding with emoji
if sys.stdout.encoding != 'utf-8':
    sys.stdout.reconfigure(encoding='utf-8')

# ============================================================
# CONFIGURATION
# ============================================================
DATA_DIR = r"C:\Users\manis\OneDrive\Desktop\mini project\DATASET"
MODEL_OUTPUT = r"C:\Users\manis\OneDrive\Desktop\mini project\classifier_best.pth"

# NOTE: you have 3 classes in your screenshot: normal, sleepy, yawn
NUM_CLASSES = 3
BATCH_SIZE = 16
IMG_SIZE = 224
EPOCHS = 10
LR = 1e-4
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SEED = 42
PRINT_EVERY = 1

# ============================================================
# SEED FIX FOR REPRODUCIBILITY
# ============================================================
torch.manual_seed(SEED)
if DEVICE.startswith("cuda"):
    torch.cuda.manual_seed(SEED)

# ============================================================
# CHECK DATASET FOLDERS
# Expect:
# DATASET/
#   train/
#     normal/
#     sleepy/
#     yawn/
#   val/
#     normal/
#     sleepy/
#     yawn/
# ============================================================
print(f"[*] Using dataset path: {DATA_DIR}")

required_folders = [
    os.path.join(DATA_DIR, "train", "normal"),
    os.path.join(DATA_DIR, "train", "sleepy"),
    os.path.join(DATA_DIR, "train", "yawn"),
    os.path.join(DATA_DIR, "val", "normal"),
    os.path.join(DATA_DIR, "val", "sleepy"),
    os.path.join(DATA_DIR, "val", "yawn"),
]

for folder in required_folders:
    if not os.path.exists(folder):
        raise FileNotFoundError(f"[ERROR] Missing folder: {folder}  \nMake sure your dataset structure matches the script.")
    else:
        print(f"[OK] Found: {folder}")

# ============================================================
# DATA TRANSFORMS
# ============================================================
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

# ============================================================
# LOAD DATASETS & DATALOADERS
# ============================================================
train_ds = datasets.ImageFolder(os.path.join(DATA_DIR, "train"), transform=train_transforms)
val_ds = datasets.ImageFolder(os.path.join(DATA_DIR, "val"), transform=val_transforms)

train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

print(f"[INFO] Classes found (train): {train_ds.classes}")  # will show order used by ImageFolder

# ============================================================
# MODEL: EfficientNet-B0 (replaced head to NUM_CLASSES)
# ============================================================
model = timm.create_model("efficientnet_b0", pretrained=True, num_classes=NUM_CLASSES)
model.to(DEVICE)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=LR)

# ============================================================
# TRAINING LOOP
# ============================================================
best_val_acc = 0.0

for epoch in range(EPOCHS):
    print(f"\n[EPOCH] Epoch {epoch + 1}/{EPOCHS}")
    # ---------- TRAIN ----------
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

    # ---------- VALIDATE ----------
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

print("\n[DONE] Training Completed! Best Val Acc:", best_val_acc)
