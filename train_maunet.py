import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from torchvision.utils import save_image
from PIL import Image
from maunet import MA   # <- your MA-UNet implementation

# ---------------- Dataset ----------------
class BrainDataset(Dataset):
    def __init__(self, image_dir, mask_dir, transform=None):
        self.image_dir = image_dir
        self.mask_dir = mask_dir
        self.images = os.listdir(image_dir)
        self.transform = transform

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_path = os.path.join(self.image_dir, self.images[idx])
        mask_path = os.path.join(self.mask_dir, self.images[idx].replace("img_", "mask_"))
        
        img = Image.open(img_path).convert("L")
        mask = Image.open(mask_path).convert("L")

        if self.transform:
            img = self.transform(img)
            mask = self.transform(mask)

        mask = (mask > 0).float()
        return img, mask

# ---------------- Metrics ----------------
def dice_coeff(pred, target, eps=1e-6):
    pred = (pred > 0.5).float()
    target = (target > 0.5).float()
    intersection = (pred * target).sum()
    return (2. * intersection + eps) / (pred.sum() + target.sum() + eps)

def iou_score(pred, target, eps=1e-6):
    pred = (pred > 0.5).float()
    target = (target > 0.5).float()
    intersection = (pred * target).sum()
    union = pred.sum() + target.sum() - intersection
    return (intersection + eps) / (union + eps)

# ---------------- Training ----------------
transform = transforms.Compose([
    transforms.Resize((128,128)),
    transforms.ToTensor()
])

train_data = BrainDataset("data/train/images", "data/train/masks", transform)
val_data   = BrainDataset("data/val/images", "data/val/masks", transform)

train_loader = DataLoader(train_data, batch_size=2, shuffle=True)
val_loader   = DataLoader(val_data, batch_size=2)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = MA(in_channels=1, out_channels=1).to(device)

criterion = nn.BCEWithLogitsLoss()  # more stable than BCELoss
optimizer = optim.Adam(model.parameters(), lr=1e-3)

os.makedirs("results/maunet", exist_ok=True)

print("🚀 Training MA-UNet...")
for epoch in range(3):
    model.train()
    total_loss = 0
    for imgs, masks in train_loader:
        imgs, masks = imgs.to(device), masks.to(device)
        preds = model(imgs)                     # raw logits
        loss = criterion(preds, masks)          # BCEWithLogitsLoss expects logits
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    
    # Validation
    model.eval()
    dice_scores, iou_scores = [], []
    with torch.no_grad():
        for idx, (imgs, masks) in enumerate(val_loader):
            imgs, masks = imgs.to(device), masks.to(device)
            preds = torch.sigmoid(model(imgs))  # convert logits -> probabilities
            dice_scores.append(dice_coeff(preds, masks).item())
            iou_scores.append(iou_score(preds, masks).item())

            # Save first batch of predictions
            if epoch == 2 and idx < 3:
                for i in range(imgs.size(0)):
                    save_image(imgs[i], f"results/maunet/epoch3_img_{idx}_{i}.png")
                    save_image(masks[i], f"results/maunet/epoch3_mask_{idx}_{i}.png")
                    save_image((preds[i] > 0.5).float(), f"results/maunet/epoch3_pred_{idx}_{i}.png")

    print(f"Epoch {epoch+1}, Loss: {total_loss/len(train_loader):.4f}, "
          f"Dice: {sum(dice_scores)/len(dice_scores):.4f}, "
          f"IoU: {sum(iou_scores)/len(iou_scores):.4f}")

torch.save(model.state_dict(), "maunet_brats.pth")
print("✅ MA-UNet training finished, model saved as maunet_brats.pth")
