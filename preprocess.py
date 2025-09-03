import os
import nibabel as nib
import numpy as np
import imageio

# folder where patient files are stored
subject_dir = r"E:\Final_year\BraTS2020\BraTS2020_TrainingData\MICCAI_BraTS2020_TrainingData\BraTS20_Training_001"

# use full filenames (note: no .gz extension here)
flair_path = os.path.join(subject_dir, "BraTS20_Training_001_flair.nii")
seg_path   = os.path.join(subject_dir, "BraTS20_Training_001_seg.nii")

# load MRI and segmentation
flair = nib.load(flair_path).get_fdata()
seg   = nib.load(seg_path).get_fdata()

# make save dirs
os.makedirs("data/images", exist_ok=True)
os.makedirs("data/masks", exist_ok=True)

# loop over slices (axial)
for i in range(flair.shape[2]):  
    img = flair[:, :, i]
    mask = seg[:, :, i]

    # normalize image
    img = (img - img.mean()) / (img.std() + 1e-8)

    # save only slices with tumor
    if mask.sum() > 0:
        imageio.imwrite(f"data/images/img_{i}.png", (img * 255).astype(np.uint8))
        imageio.imwrite(f"data/masks/mask_{i}.png", (mask > 0).astype(np.uint8) * 255)

print("✅ Preprocessing done. PNG slices saved in data/images and data/masks.")
