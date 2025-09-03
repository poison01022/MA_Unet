# dataset3d.py
import os
import glob
import nibabel as nib
import numpy as np
import torch
from torch.utils.data import Dataset

MODS = {"flair": "flair", "t1": "t1", "t1ce": "t1ce", "t2": "t2"}

def center_crop_3d(volume, target=(128,128,128)):
    D,H,W = volume.shape
    td, th, tw = target
    sd = max(0, (D - td)//2)
    sh = max(0, (H - th)//2)
    sw = max(0, (W - tw)//2)
    cropped = volume[sd:sd+td, sh:sh+th, sw:sw+tw]
    # if volume smaller, pad
    pad = ((0, max(0, td - cropped.shape[0])),
           (0, max(0, th - cropped.shape[1])),
           (0, max(0, tw - cropped.shape[2])))
    if any(p[1] > 0 for p in pad):
        cropped = np.pad(cropped, pad, mode='constant', constant_values=0)
    return cropped

class BraTSDataset3D(Dataset):
    """
    Expects train_root containing many case folders, each folder containing:
      <case>_flair.nii  <case>_t1.nii  <case>_t1ce.nii  <case>_t2.nii  <case>_seg.nii
    Loads all 4 modalities, normalizes per modality (nonzero zscore), returns tensors:
      img: torch.FloatTensor [C, D, H, W]  (C=4)
      seg: torch.FloatTensor [1, D, H, W]  binary (0/1)
    center_crop to target_size to keep memory bounded.
    """
    def __init__(self, root_dir, case_list=None, modalities=("flair","t1","t1ce","t2"), target_size=(128,128,128)):
        self.root_dir = root_dir
        self.modalities = modalities
        self.target_size = target_size
        # build list of case directories or case prefixes
        if case_list is None:
            # find folders that contain *_flair.nii or *_flair.nii.gz
            pattern = os.path.join(root_dir, "*")
            candidates = [p for p in glob.glob(pattern) if os.path.isdir(p)]
            # filter those containing flair file
            self.cases = []
            for c in candidates:
                files = os.listdir(c)
                if any("flair" in f.lower() for f in files):
                    self.cases.append(c)
        else:
            self.cases = [os.path.join(root_dir, c) for c in case_list]

        self.cases = sorted(self.cases)
        if len(self.cases) == 0:
            raise RuntimeError(f"No cases found in {root_dir}")

    def _load_nii(self, path):
        img = nib.load(path).get_fdata().astype(np.float32)
        return img

    def _find_mod_file(self, case_dir, mod_key):
        # try typical names: <case>_<mod>.nii or .nii.gz or mod.nii
        files = os.listdir(case_dir)
        for ext in [".nii", ".nii.gz"]:
            candidates = [f for f in files if f.lower().endswith(ext) and mod_key in f.lower()]
            if candidates:
                return os.path.join(case_dir, candidates[0])
        # fallback: try exact mod.nii
        for ext in [".nii", ".nii.gz"]:
            p = os.path.join(case_dir, mod_key + ext)
            if os.path.exists(p):
                return p
        raise FileNotFoundError(f"Modality {mod_key} not found in {case_dir}")

    def __len__(self):
        return len(self.cases)

    def __getitem__(self, idx):
        case_dir = self.cases[idx]
        # load modalities
        mod_vols = []
        for m in self.modalities:
            p = self._find_mod_file(case_dir, MODS[m])
            vol = self._load_nii(p)  # shape H,W,D or H,W,S; ensure order (D,H,W) -> check and transpose if needed
            # nibabel loads as (X, Y, Z) where Z is depth. We'll assume vol.shape = (H,W,D)
            # Convert to (D,H,W)
            if vol.ndim == 3:
                vol = np.transpose(vol, (2,0,1))
            vol = center_crop_3d(vol, self.target_size)
            # z-score non-zero
            nz = vol != 0
            if nz.sum() > 0:
                mu = vol[nz].mean()
                sd = vol[nz].std() + 1e-8
                vol[nz] = (vol[nz] - mu) / sd
            mod_vols.append(vol)
        img = np.stack(mod_vols, axis=0)  # C, D, H, W

        # load seg
        seg_p = None
        # find seg file
        for ext in [".nii", ".nii.gz"]:
            segs = [f for f in os.listdir(case_dir) if f.lower().endswith(ext) and ("seg" in f.lower() or "mask" in f.lower())]
            if segs:
                seg_p = os.path.join(case_dir, segs[0]); break
        if seg_p is None:
            # fallback: any file with 'seg' substring
            raise FileNotFoundError(f"Segmentation not found in {case_dir}")
        seg = self._load_nii(seg_p)
        if seg.ndim == 3:
            seg = np.transpose(seg, (2,0,1))
        seg = center_crop_3d(seg, self.target_size)
        seg = (seg > 0).astype(np.float32)[None, ...]  # 1, D, H, W

        return torch.from_numpy(img).float(), torch.from_numpy(seg).float()
