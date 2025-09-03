# train_maunet3d.py (quick test mode)
import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
import numpy as np
import matplotlib.pyplot as plt
from dataset3d import BraTSDataset3D
from maunet3d import MAUNet3D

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

    # smaller patch for quick test
    target = (64,64,64)

    # datasets
    train_ds_full = BraTSDataset3D(train_root, target_size=target)
    val_ds_full   = BraTSDataset3D(val_root, target_size=target)

    # use subset for quick training/validation
    train_ds = Subset(train_ds_full, range(min(5, len(train_ds_full))))
    val_ds   = Subset(val_ds_full, range(min(2, len(val_ds_full))))

    train_loader = DataLoader(train_ds, batch_size=1, shuffle=True)
    val_loader   = DataLoader(val_ds, batch_size=1)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = MAUNet3D(in_channels=4, out_channels=1).to(device)

    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-4)

    os.makedirs("results_maunet3d", exist_ok=True)
    best_dice = 0.0

    epochs = 10  # keep very small for test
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

        # validation (limit to 2 cases max)
        model.eval()
        dices, ious = [], []
        with torch.no_grad():
            for i, (imgs, masks) in enumerate(val_loader):
                if i >= 2:  # limit validation
                    break
                imgs = imgs.to(device)
                masks = masks.to(device)
                probs = torch.sigmoid(model(imgs))
                dices.append(dice(probs, masks).item())
                ious.append(iou(probs, masks).item())
                if ep == epochs and i < 2:
                    vol_img = imgs[0,0].cpu().numpy()
                    vol_mask = masks[0,0].cpu().numpy()
                    vol_pred = probs[0,0].cpu().numpy()
                    cz = vol_img.shape[0] // 2
                    plt.imsave(f"results_maunet3d/case{i}_img_ep{ep}.png", vol_img[cz,:,:], cmap='gray')
                    plt.imsave(f"results_maunet3d/case{i}_mask_ep{ep}.png", vol_mask[cz,:,:], cmap='gray')
                    plt.imsave(f"results_maunet3d/case{i}_pred_ep{ep}.png", (vol_pred[cz,:,:] > 0.5).astype(np.uint8), cmap='gray')

        mean_dice = np.mean(dices) if dices else 0.0
        mean_iou  = np.mean(ious) if ious else 0.0
        print(f"[MAUNet3D] Epoch {ep}/{epochs}  Loss: {avg_loss:.4f}  Val Dice: {mean_dice:.4f}  Val IoU: {mean_iou:.4f}")

        if mean_dice > best_dice:
            best_dice = mean_dice
            torch.save(model.state_dict(), "best_maunet3d.pth")
            print("✅ Saved best_maunet3d.pth")
