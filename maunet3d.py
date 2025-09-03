# maunet3d.py
import torch
import torch.nn as nn
import torch.nn.functional as F

# -------------------------
# Attention & small helpers
# -------------------------
class ChannelAttention3D(nn.Module):
    def __init__(self, in_planes, ratio=8):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool3d(1)
        self.max_pool = nn.AdaptiveMaxPool3d(1)
        mid = max(1, in_planes // ratio)
        self.fc = nn.Sequential(
            nn.Conv3d(in_planes, mid, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv3d(mid, in_planes, 1, bias=False)
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        a = self.fc(self.avg_pool(x))
        m = self.fc(self.max_pool(x))
        out = a + m
        return self.sigmoid(out) * x

class SpatialAttention3D(nn.Module):
    def __init__(self, kernel_size=7):
        super().__init__()
        pad = kernel_size // 2
        # input 2 channels (avg + max) -> 1 channel map
        self.conv = nn.Conv3d(2, 1, kernel_size=kernel_size, padding=pad, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        cat = torch.cat([avg_out, max_out], dim=1)
        att = self.conv(cat)
        return self.sigmoid(att) * x

# small 3x3x3 conv block
def conv3_block(in_ch, out_ch):
    return nn.Sequential(
        nn.Conv3d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm3d(out_ch),
        nn.ReLU(inplace=True),
        nn.Conv3d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm3d(out_ch),
        nn.ReLU(inplace=True),
    )

# Multi-head self-attention block adapted to 3D
class MultiHeadSelfAttentionBlock3D(nn.Module):
    def __init__(self, in_channels, embed_dim, num_heads=4):
        super().__init__()
        assert embed_dim % num_heads == 0, "embed_dim must be divisible by num_heads"
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.embed_dim = embed_dim
        self.in_channels = in_channels

        # project to embed_dim then split into heads
        self.query = nn.Conv3d(in_channels, embed_dim, 1)
        self.key   = nn.Conv3d(in_channels, embed_dim, 1)
        self.value = nn.Conv3d(in_channels, embed_dim, 1)

        # gamma scales the attention contribution
        self.gamma = nn.Parameter(torch.zeros(1))

        # project attention output back to input channels for residual addition
        self.proj_attn = nn.Sequential(
            nn.Conv3d(embed_dim, in_channels, 1, bias=False),
            nn.BatchNorm3d(in_channels),
            nn.ReLU(inplace=True)
        )

        # small normalization for stability on input
        self.bn = nn.BatchNorm3d(in_channels)
        self.act = nn.ReLU(inplace=True)

        # learnable temperature (avoid dividing by zero)
        self.temperature = nn.Parameter(torch.tensor(float(self.head_dim)**0.5))

    def forward(self, x):
        # x: B, C, D, H, W
        B, C, D, H, W = x.shape
        seq_len = D * H * W

        x_norm = self.bn(x)
        x_act  = self.act(x_norm)

        # produce Q,K,V -> shape B, num_heads, seq_len, head_dim
        q = self.query(x_act).view(B, self.num_heads, self.head_dim, seq_len).permute(0,1,3,2)  # B,Nh,Seq,Hd
        k = self.key(x_act).view(B, self.num_heads, self.head_dim, seq_len).permute(0,1,3,2)    # B,Nh,Seq,Hd
        v = self.value(x_act).view(B, self.num_heads, self.head_dim, seq_len).permute(0,1,3,2)  # B,Nh,Seq,Hd

        attn_scores = torch.matmul(q, k.transpose(-2, -1)) / (self.temperature + 1e-8)   # B,Nh,Seq,Seq
        attn = F.softmax(attn_scores, dim=-1)
        out = torch.matmul(attn, v)   # B,Nh,Seq,Hd

        # reshape back to (B, embed_dim, D, H, W)
        out = out.permute(0,1,3,2).contiguous().view(B, self.embed_dim, D, H, W)

        # project attention output to in_channels, then residual-add to original input
        proj_attn = self.proj_attn(out)   # B, in_channels, D, H, W
        return x + self.gamma * proj_attn

# -------------------------
# Multi-scale and encoder blocks
# -------------------------
class FEM3D(nn.Module):
    """Feature Enhancement Module (3D) - multi-dilation + channel/spatial attention"""
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv1x1 = nn.Conv3d(in_ch, out_ch, kernel_size=1)
        self.conv3_1 = nn.Conv3d(out_ch, out_ch, kernel_size=3, padding=1, dilation=1, bias=False)
        self.conv3_3 = nn.Conv3d(out_ch, out_ch, kernel_size=3, padding=3, dilation=3, bias=False)
        self.conv3_5 = nn.Conv3d(out_ch, out_ch, kernel_size=3, padding=5, dilation=5, bias=False)
        self.br = nn.Sequential(
            nn.Conv3d(out_ch, out_ch, kernel_size=1, bias=False),
            nn.BatchNorm3d(out_ch),
            nn.ReLU(inplace=True)
        )
        self.ca = ChannelAttention3D(out_ch)
        self.sa = SpatialAttention3D()

    def forward(self, x):
        x = self.conv1x1(x)
        y = self.sa(self.conv3_1(x))
        z = self.ca(self.conv3_3(x + y))
        x = self.sa(self.conv3_5(x + z))
        x = x + y + z
        return self.br(x)

class REM3D(nn.Module):
    """Residual Enhancement Module (3D) - two branches: small dynamic-like + standard convs (simpler than dynamic conv)"""
    def __init__(self, in_ch, out_ch):
        super().__init__()
        # "dynamic-like" path: two conv3 blocks
        self.path1 = nn.Sequential(
            conv3_block(in_ch, out_ch),
        )
        # standard conv path
        self.path2 = nn.Sequential(
            nn.Conv3d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm3d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv3d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm3d(out_ch),
            nn.ReLU(inplace=True),
        )
    def forward(self, x):
        return self.path1(x) + self.path2(x)

class UpDoubleConv3D(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        # two branches: 3x3 and 5x5 then fuse (similar to 2D code)
        self.conv3 = nn.Sequential(
            nn.Conv3d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm3d(out_ch),
            nn.ReLU(inplace=True),
            ChannelAttention3D(out_ch),
            nn.Conv3d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm3d(out_ch),
            nn.ReLU(inplace=True),
        )
        self.conv5 = nn.Sequential(
            nn.Conv3d(in_ch, out_ch, kernel_size=5, padding=2, bias=False),
            nn.BatchNorm3d(out_ch),
            nn.ReLU(inplace=True),
            SpatialAttention3D(),
            nn.Conv3d(out_ch, out_ch, kernel_size=5, padding=2, bias=False),
            nn.BatchNorm3d(out_ch),
            nn.ReLU(inplace=True),
        )
        self.br = nn.Sequential(
            nn.Conv3d(out_ch*2, out_ch, kernel_size=1, bias=False),
            nn.BatchNorm3d(out_ch),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        y = self.conv3(x)
        z = self.conv5(x)
        cat = torch.cat([y, z], dim=1)
        return self.br(cat)

# -------------------------
# Main MA-UNet3D
# -------------------------
class MAUNet3D(nn.Module):
    def __init__(self, in_channels=4, out_channels=1, features=(32, 64, 128, 256), sa_embed_mult=2, num_heads=4):
        """
        in_channels: input modalities (e.g. 4 for BraTS)
        features: channel widths for encoder stages (kept modest for CPU)
        sa_embed_mult: factor to multiply feature dim for self-attention embedding
        """
        super().__init__()
        self.features = features
        self.pool = nn.MaxPool3d(2)

        # encoder - use shallow REM for small features, FEM for deeper features
        self.downs = nn.ModuleList()
        ch_in = in_channels
        for f in features:
            if f <= 64:
                self.downs.append(REM3D(ch_in, f))
            else:
                self.downs.append(FEM3D(ch_in, f))
            ch_in = f

        # bottleneck
        self.shuffleconv = nn.Sequential(
            conv3_block(features[-1], features[-1]),
            nn.Conv3d(features[-1], features[-1]*2, kernel_size=1)
        )
        # small self-attention at bottleneck
        self.sa = MultiHeadSelfAttentionBlock3D(in_channels=features[-1]*2,
                                                embed_dim=features[-1]*2 * sa_embed_mult,
                                                num_heads=num_heads)

        # skip attention modules for upsampling (AT)
        self.sk_at = nn.ModuleList([nn.Sequential(ChannelAttention3D(f), SpatialAttention3D()) for f in reversed(features)])

        # up-convolutions (transpose + double conv)
        self.up_trans = nn.ModuleList()
        self.up_double = nn.ModuleList()
        for f in reversed(features):
            self.up_trans.append(nn.ConvTranspose3d((features[-1]*2) if f==features[-1] else prev_f, f, kernel_size=2, stride=2))
            # prev_f will be set below
            prev_f = f
            self.up_double.append(UpDoubleConv3D(f*2, f))

        self.final_conv = nn.Conv3d(features[0], out_channels, kernel_size=1)

    def forward(self, x):
        # Encoder
        skips = []
        out = x
        for down in self.downs:
            out = down(out)
            skips.append(out)
            out = self.pool(out)

        # bottleneck + self-attention
        out = self.shuffleconv(out)
        out_sa = self.sa(out)
        out = out + out_sa

        # Prepare skip list reversed
        skips = skips[::-1]

        # Upsampling path: for each stage, transpose conv -> add skip -> apply up double conv.
        for i in range(len(self.up_trans)):
            up = self.up_trans[i]
            updouble = self.up_double[i]
            out = up(out)
            skip = skips[i]
            # if spatial sizes mismatch by 1 due to pooling, center-crop or pad
            if out.shape[-3:] != skip.shape[-3:]:
                # simple pad or crop to match spatial dims
                sd = skip.shape[-3] - out.shape[-3]
                sh = skip.shape[-2] - out.shape[-2]
                sw = skip.shape[-1] - out.shape[-1]
                pad = (0, max(0, sw), 0, max(0, sh), 0, max(0, sd))  # (W_left,W_right,H_left,H_right,D_left,D_right)
                out = F.pad(out, pad)
                # if negative dims (out larger), crop skip
                if skip.shape[-3] > out.shape[-3]:
                    skip = skip[:, :, :out.shape[-3], :out.shape[-2], :out.shape[-1]]
            out = torch.cat([skip, out], dim=1)
            out = updouble(out)

        logits = self.final_conv(out)
        return logits

# -------------------------
# Quick self-test
# -------------------------
if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # small smoke test with 4-ch input, 64^3 volume
    x = torch.randn(1, 4, 64, 64, 64).to(device)
    model = MAUNet3D(in_channels=4, out_channels=1, features=(16,32,64,128), sa_embed_mult=1, num_heads=4).to(device)
    with torch.no_grad():
        out = model(x)
    print("Input shape:", x.shape)
    print("Output shape:", out.shape)  # expected [1,1,D,H,W]
