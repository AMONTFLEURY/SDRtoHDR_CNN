import os
import torch
from torch.utils.data import Dataset
import torch.nn as nn
import cv2
import numpy as np
from PIL import Image
from torchvision import transforms
def check_tensor_set(dataset):
    for  i in range(len(dataset)):
        sdr_tensor, hdr_tensor = dataset[i]


