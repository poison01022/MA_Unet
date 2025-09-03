# unet3d.py
import torch
import torch.nn as nn
import torch.nn.functional as F

def conv_block(in_ch, out_ch):
    return nn.Sequential(
        nn.Conv3d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm3d(out_ch),
        nn.ReLU(inplace=True),
        nn.Conv3d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm3d(out_ch),
        nn.ReLU(inplace=True),
    )

class UNet3D(nn.Module):
    def __init__(self, in_channels=4, out_channels=1, features=(16,32,64,128)):
        super().__init__()
        self.encs = nn.ModuleList()
        self.pools = nn.ModuleList()
        ch = in_channels
        for f in features:
            self.encs.append(conv_block(ch, f))
            self.pools.append(nn.MaxPool3d(2))
            ch = f
        self.bottleneck = conv_block(features[-1], features[-1]*2)
        # ups
        self.up_trans = nn.ModuleList()
        self.dec = nn.ModuleList()
        rev_features = list(reversed(features))
        ch_up = features[-1]*2
        for f in rev_features:
            self.up_trans.append(nn.ConvTranspose3d(ch_up, f, kernel_size=2, stride=2))
            self.dec.append(conv_block(ch_up, f))
            ch_up = f
        self.final = nn.Conv3d(features[0], out_channels, kernel_size=1)

    def forward(self, x):
        skips = []
        for enc, pool in zip(self.encs, self.pools):
            x = enc(x)
            skips.append(x)
            x = pool(x)
        x = self.bottleneck(x)
        for up, dec, skip in zip(self.up_trans, self.dec, reversed(skips)):
            x = up(x)
            x = torch.cat([skip, x], dim=1)
            x = dec(x)
        return self.final(x)


