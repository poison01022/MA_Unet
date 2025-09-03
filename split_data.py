import os, shutil
from sklearn.model_selection import train_test_split

# Paths
images = sorted(os.listdir("data/images"))
masks  = sorted(os.listdir("data/masks"))

# Split into train/val (80/20)
train_imgs, val_imgs, train_masks, val_masks = train_test_split(
    images, masks, test_size=0.2, random_state=42
)

def move_files(file_list, src_folder, dst_folder):
    os.makedirs(dst_folder, exist_ok=True)
    for f in file_list:
        shutil.copy(os.path.join(src_folder, f), os.path.join(dst_folder, f))

# Move images and masks
move_files(train_imgs, "data/images", "data/train/images")
move_files(val_imgs,   "data/images", "data/val/images")
move_files(train_masks,"data/masks",  "data/train/masks")
move_files(val_masks,  "data/masks",  "data/val/masks")

print("✅ Data split done. Check data/train and data/val folders.")
