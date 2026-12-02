import os
import random
import torch
from torch.utils.data import Dataset
import torch.nn as nn
import cv2
import numpy as np
from PIL import Image
from torchvision import transforms
import torch.nn.functional as F

# IMAGE_PATH = "HDR Images for Training"

class HDRI_Degradation(Dataset):
    def __init__(self,path, patch_size =25):
        self.path = path
        self.patch_size = patch_size
        self.img_paths = []
        fileScanner = os.scandir(path)
        for files in fileScanner:
            self.img_paths.append(files.path)
        print("Loaded:", len(self.img_paths), "Images (in trainer class)")
        self.to_tensor = transforms.ToTensor()


    def __len__(self):
        return len(self.img_paths)


    # resizes all images so they can stack during training
    def _crop_and_resize(self, sdr_tensor: torch.Tensor, hdr_tensor: torch.Tensor):
        p = self.patch_size
        _, h, w = hdr_tensor.shape

        # Resize first if either dimension is smaller than patch_size
        if h < p or w < p:
            new_h = max(h, p)
            new_w = max(w, p)
            hdr_tensor = F.interpolate(
                hdr_tensor.unsqueeze(0), size=(new_h, new_w), mode="bilinear", align_corners=False
            ).squeeze(0)
            sdr_tensor = F.interpolate(
                sdr_tensor.unsqueeze(0), size=(new_h, new_w), mode="bilinear", align_corners=False
            ).squeeze(0)
            _, h, w = hdr_tensor.shape

        # Random crop at the same position for both tensors
        top = random.randint(0, h - p)
        left = random.randint(0, w - p)

        sdr_crop = sdr_tensor[:, top: top + p, left: left + p]
        hdr_crop = hdr_tensor[:, top: top + p, left: left + p]
        return sdr_crop, hdr_crop

    def __getitem__(self, index):
        print("\nindex:", index)
        # img_path = self.img_paths[index]
        # img = Image.open(img_path)
        img_path = self.img_paths[index]
        img = cv2.imread(img_path, cv2.IMREAD_UNCHANGED)

        print(img.shape)
        if len(img.shape) == 3:
            # convert to workable color space
            # convert to a float tensor
            print("images have 3 channels")
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            hdr_tensor = self.to_tensor(img)
            print(hdr_tensor.shape)


        else:
            print("images has more than 3 channels")


        # simulates a 2.2 gamma curve, can be changed
        # 2.2 is just the standard
        sdr_tensor = torch.pow(torch.clamp(hdr_tensor, min=0, max=1), 1 / 2.2)
        sdr_tensor, hdr_tensor = self._crop_and_resize(sdr_tensor, hdr_tensor)
        return sdr_tensor, hdr_tensor


