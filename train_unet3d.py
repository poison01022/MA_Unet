# train_unet3d.py
import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np
import matplotlib.pyplot as plt
from dataset3d import BraTSDataset3D
from unet3d import UNet3D

# ==============================
# Toggle debug mode here
DEBUG = True
# ==============================

def dice(pred, target, eps=1e-6):
    pred = (pred > 0.5).float()
    inter = (pred * target).sum()
    return (2*inter + eps) / (pred.sum() + target.sum() + eps)

def iou(pred, target, eps=1e-6):
    pred = (pred > 0.5).float()
    inter = (pred * target).sum()
    union = pred.sum() + target.sum() - inter
    return (inter + eps) / (union + eps)

if __name__ == "__main__":
    train_root = r"E:\Final_year\BraTS2020\BraTS2020_TrainingData\MICCAI_BraTS2020_TrainingData"
    val_root   = train_root

    target = (64,64,64) if DEBUG else (128,128,128)

    train_ds = BraTSDataset3D(train_root, target_size=target)
    val_ds   = BraTSDataset3D(val_root, target_size=target)

    if DEBUG:
        train_ds.cases = train_ds.cases[:5]
        val_ds.cases   = val_ds.cases[:2]

    train_loader = DataLoader(train_ds, batch_size=1, shuffle=True)
    val_loader   = DataLoader(val_ds, batch_size=1)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = UNet3D(in_channels=4, out_channels=1).to(device)

    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-4)

    os.makedirs("results_unet3d", exist_ok=True)
    best_dice = 0.0

    epochs = 10 if DEBUG else 50
    for ep in range(1, epochs+1):
        model.train()
        running = 0.0
        for imgs, masks in train_loader:
            imgs = imgs.to(device)
            masks = masks.to(device)
            logits = model(imgs)
            loss = criterion(logits, masks)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            running += loss.item()
        avg_loss = running / len(train_loader)

        model.eval()
        dices, ious = [], []
        with torch.no_grad():
            for i, (imgs, masks) in enumerate(val_loader):
                imgs = imgs.to(device)
                masks = masks.to(device)
                probs = torch.sigmoid(model(imgs))
                dices.append(dice(probs, masks).item())
                ious.append(iou(probs, masks).item())

        mean_dice = np.mean(dices) if dices else 0.0
        mean_iou  = np.mean(ious) if ious else 0.0
        print(f"[UNet3D] Epoch {ep}/{epochs}  Loss: {avg_loss:.4f}  Val Dice: {mean_dice:.4f}  Val IoU: {mean_iou:.4f}")

        if mean_dice > best_dice:
            best_dice = mean_dice
            torch.save(model.state_dict(), "best_unet3d.pth")
            print("✅ Saved best_unet3d.pth")
