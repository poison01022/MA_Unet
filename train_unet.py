import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from torchvision.utils import save_image
from PIL import Image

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

# ---------------- Baseline U-Net ----------------
class UNet(nn.Module):
    def __init__(self):
        super(UNet, self).__init__()
        def CBR(in_c, out_c):
            return nn.Sequential(
                nn.Conv2d(in_c, out_c, 3, padding=1),
                nn.BatchNorm2d(out_c),
                nn.ReLU(inplace=True)
            )
        self.enc1 = CBR(1, 32)
        self.enc2 = CBR(32, 64)
        self.pool = nn.MaxPool2d(2)
        self.up   = nn.ConvTranspose2d(64, 32, 2, stride=2)
        self.dec1 = CBR(64, 32)
        self.final= nn.Conv2d(32, 1, 1)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        d1 = self.up(e2)
        d1 = torch.cat([d1, e1], dim=1)
        d1 = self.dec1(d1)
        return torch.sigmoid(self.final(d1))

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
model = UNet().to(device)
criterion = nn.BCELoss()
optimizer = optim.Adam(model.parameters(), lr=1e-3)

os.makedirs("results/unet", exist_ok=True)

print("🚀 Training baseline U-Net...")
for epoch in range(3):
    model.train()
    total_loss = 0
    for imgs, masks in train_loader:
        imgs, masks = imgs.to(device), masks.to(device)
        preds = model(imgs)
        loss = criterion(preds, masks)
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
            preds = model(imgs)
            dice_scores.append(dice_coeff(preds, masks).item())
            iou_scores.append(iou_score(preds, masks).item())

            # Save first batch of predictions
            if epoch == 2 and idx < 3:  
                for i in range(imgs.size(0)):
                    save_image(imgs[i], f"results/unet/epoch3_img_{idx}_{i}.png")
                    save_image(masks[i], f"results/unet/epoch3_mask_{idx}_{i}.png")
                    save_image((preds[i] > 0.5).float(), f"results/unet/epoch3_pred_{idx}_{i}.png")
    
    print(f"Epoch {epoch+1}, Loss: {total_loss/len(train_loader):.4f}, "
          f"Dice: {sum(dice_scores)/len(dice_scores):.4f}, "
          f"IoU: {sum(iou_scores)/len(iou_scores):.4f}")

torch.save(model.state_dict(), "unet_brats.pth")
print("✅ U-Net training finished, model saved as unet_brats.pth")
