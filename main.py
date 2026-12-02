import torch
import torchvision.transforms.transforms as tf
import torch.nn as nn
import cv2
import os

from jinja2 import optimizer
from numpy.ma.extras import average
from torch.utils.data import DataLoader

import Trainer


# the each step for a u net
class DoubleConvolutionLayer(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size =3, stride=1, padding=1):
        super(DoubleConvolutionLayer, self).__init__()
        self.conv1 = nn.Sequential(
            # Convolution 1
            nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            # Convolution 2/ changed to "out_channels, out_channels"
            nn.Conv2d(out_channels, out_channels, kernel_size, stride, padding, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )
    def forward(self, x):
        return self.conv1(x)

class UNet(nn.Module):
    def __init__(self, in_channels =3 , out_channels = 3, features =[64,128,256,512]):
        super(UNet, self).__init__()
        self.down = nn.ModuleList()
        self.up = nn.ModuleList()
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        # Down part of the U Net, left side
        for feature in features:
            self.down.append(DoubleConvolutionLayer(
                in_channels, feature, kernel_size=3, padding=1, stride=1))
            in_channels = feature
        # Going up the U, so it reverses the features
        # Not using convolution here because we want to upscale back up
        # idk why its time 2
        for feature in reversed(features):
            self.up.append(nn.ConvTranspose2d(
                feature*2, feature, kernel_size=2, stride=2))
            self.up.append(DoubleConvolutionLayer(feature*2, feature, kernel_size=3, padding=1))

        self.bottleneck = DoubleConvolutionLayer(features[-1], features[-1]*2)
        self.final = DoubleConvolutionLayer(features[0], out_channels, kernel_size=1)

    # might skip
    def forward(self, x):
        skips = []
        # Encoder
        for down in self.down:
            x = down(x)
            skips.append(x)
            x = self.pool(x)
        x = self.bottleneck(x)
        skips = skips[::-1]

        # Decoder
        for index in range(0, len(self.up), 2):
            x = self.up[index](x)
            cur_skip = skips[index//2]

            if x.shape != cur_skip.shape:
                x = tf.resize(x, x.shape[2:])
            concat = torch.cat([cur_skip, x], dim=1)
            x = self.up[index+1](concat)

        return self.final(x)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
criterion = nn.L1Loss() # Charbonnier or L1 loss in PQ domain

# orig_img = cv2.imread(IMAGE_PATH)
img_paths =[]
def test():
    net = UNet()

# def train_sdr_to_hdr():
#     device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
#     batch_size = 4
#     learning_rate = 2e-4
#     epochs = 50
#     patch_size = 256
#
#     fileScanner = os.scandir("HDR Images for Training")
#     for files in fileScanner:
#         img_paths.append(files.path)
#     print("Loaded:",len(img_paths), "Images")


    UNet().to(device)
folder_path = "HDR Images for Training"
dataset = Trainer.HDRI_Degradation(folder_path, patch_size=512)
sdr_tensor, hdr_tensor = dataset[-1]
print("Number of Tensor Sets:",len(dataset))
print("SDR Shape:", sdr_tensor.shape)
print("HDR Shape:", hdr_tensor.shape)
print(average(sdr_tensor[0][0]), average(hdr_tensor[0][0]))
print(average(sdr_tensor[1][0]), average(hdr_tensor[1][0]))

dataset = Trainer.HDRI_Degradation(folder_path, patch_size=512)
sdr_tensor, hdr_tensor = dataset[5]

train_loader = DataLoader(dataset, batch_size=8, shuffle=True, num_workers=0, pin_memory=False)
# Adjust batch size based on VRAM (512x512 patches use ~4x memory of 256x256)
# Adjust workers based on your CPU
print("Total samples:", len(dataset))
print("Batch size:", train_loader.batch_size)
print("Batches per epoch (len(train_loader)):", len(train_loader))
print(device)




def train_SDR2HDR_model(loaded_dataset, epochs= 30):
    # one epochs is one pass through of the dataset
    model = UNet().to(device)
    criterion = nn.L1Loss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    print("\nTraining...")
    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        for sdr_set, hdr_set in loaded_dataset:
            sdr_set = sdr_set.to(device)
            hdr_set = hdr_set.to(device)
            print(sdr_set.shape, hdr_set.shape)

            # Always call function below it clears the gradient from last batch
            # Gradients determine the weight used in each epoch
            optimizer.zero_grad()
            # predicts what an hdr image from the SDR image
            predicted_hdri = model(sdr_set)
            print("predict shape: ",predicted_hdri.shape)
            # finds the loss/ inaccuracy from ground truth
            if predicted_hdri.shape[-2:] != hdr_set.shape[-2:]:
                predicted_hdri = predicted_hdri[..., : hdr_set.shape[-2], : hdr_set.shape[-1]]
            loss = criterion(predicted_hdri, hdr_set)
            # loss = criterion(predicted_hdri, hdr_set)
            # RuntimeError: The size of tensor a (516) must match the size of tensor b (512) at non-singleton dimension 3
            # the predicted shape is coming back as 516x516, HDR_set is 512x512
            loss.backward()
            optimizer.step()
            print("loss: ", loss.item())
            total_loss+= loss.item()
        avg_loss = total_loss/len(loaded_dataset)
        print(f"Epoch [{epoch}/{epochs}] - L1 Loss: {avg_loss:.6f}")
    return model
the_model = train_SDR2HDR_model(train_loader, epochs=30)
torch.save(the_model.state_dict(), "sdr2hdr_unet_model.pth")




