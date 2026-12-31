from functools import partial

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1)

    def forward(self, x):
        x = F.relu(self.conv1(x), inplace=True)
        return F.relu(self.conv2(x), inplace=True)


class UpConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.ConvTranspose2d(in_channels, out_channels, 2, stride=2)

    def forward(self, x):
        return self.conv(x)


class UNet(nn.Module):
    def __init__(self, in_channels, out_channels, width=64):
        super().__init__()
        self.conv1 = ConvBlock(in_channels, width)
        self.conv2 = ConvBlock(width, 2 * width)
        self.conv3 = ConvBlock(2 * width, 4 * width)
        self.conv4 = ConvBlock(4 * width, 8 * width)
        self.conv5 = ConvBlock(8 * width, 16 * width)
        self.upconv1 = UpConv(16 * width, 8 * width)
        self.conv6 = ConvBlock(16 * width, 8 * width)
        self.upconv2 = UpConv(8 * width, 4 * width)
        self.conv7 = ConvBlock(8 * width, 4 * width)
        self.upconv3 = UpConv(4 * width, 2 * width)
        self.conv8 = ConvBlock(4 * width, 2 * width)
        self.upconv4 = UpConv(2 * width, width)
        self.conv9 = ConvBlock(2 * width, width)
        self.outconv = nn.Conv2d(width, out_channels, 1)

    def forward(self, x):
        x1 = self.conv1(x)
        x2 = self.conv2(F.max_pool2d(x1, 2))
        x3 = self.conv3(F.max_pool2d(x2, 2))
        x4 = self.conv4(F.max_pool2d(x3, 2))
        x = self.conv5(F.max_pool2d(x4, 2))
        x = self.upconv1(x)
        x = torch.cat((x4, x), dim=1)
        x = self.conv6(x)
        x = self.upconv2(x)
        x = torch.cat((x3, x), dim=1)
        x = self.conv7(x)
        x = self.upconv3(x)
        x = torch.cat((x2, x), dim=1)
        x = self.conv8(x)
        x = self.upconv4(x)
        x = torch.cat((x1, x), dim=1)
        x = self.conv9(x)
        return self.outconv(x)


class GhostModule(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        half = out_channels // 2
        self.primary = nn.Sequential(
            nn.Conv2d(in_channels, half, 3, padding=1, bias=False),
            nn.InstanceNorm2d(half, affine=True),
            nn.ReLU(inplace=True),
        )
        self.cheap = nn.Sequential(
            nn.Conv2d(half, half, 3, padding=1, groups=half, bias=False),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        primary = self.primary(x)
        return torch.cat((primary, self.cheap(primary)), dim=1)


class GhostBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.block = nn.Sequential(GhostModule(in_channels, out_channels), GhostModule(out_channels, out_channels))

    def forward(self, x):
        return self.block(x)


class ECABlock(nn.Module):
    def __init__(self, channels, kernel_size=3):
        super().__init__()
        self.conv = nn.Conv1d(1, 1, kernel_size, padding=kernel_size // 2, bias=False)

    def forward(self, x):
        pooled = F.adaptive_avg_pool2d(x, 1).squeeze(-1).transpose(1, 2)
        weights = torch.sigmoid(self.conv(pooled)).transpose(1, 2).unsqueeze(-1)
        return x * weights


class SEBlock(nn.Module):
    def __init__(self, channels, reduction=16):
        super().__init__()
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, channels // reduction, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // reduction, channels, 1, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return x * self.fc(x)


class HalfUNet(nn.Module):
    def __init__(self, in_channels, out_channels, attention=nn.Identity, width=64, scales=5):
        super().__init__()
        self.encoders = nn.ModuleList(GhostBlock(in_channels if scale == 0 else width, width) for scale in range(scales))
        self.branch_attention = nn.ModuleList(attention(width) for _ in range(scales))
        self.fusion_refine = nn.Sequential(GhostModule(width, width), GhostModule(width, width))
        self.head = nn.Conv2d(width, out_channels, 1)

    def forward(self, x):
        size = x.shape[-2:]
        features = [self.encoders[0](x)]
        for encoder in self.encoders[1:]:
            features.append(encoder(F.max_pool2d(features[-1], 2)))
        fused = self.branch_attention[0](features[0])
        for attention, feature in zip(self.branch_attention[1:], features[1:]):
            fused = fused + F.interpolate(attention(feature), size=size, mode="bilinear", align_corners=False)
        return self.head(self.fusion_refine(fused))


class RecursiveRefinementNetwork(nn.Module):
    def __init__(self, base, refinement, iterations):
        super().__init__()
        self.first_u = base
        self.second_u = refinement
        self.iterations = iterations

    def forward(self, x):
        stages = [self.first_u(x)]
        vessel_logits = stages[0][:, 2:]
        x = torch.sigmoid(stages[0])
        vessels = x[:, 2:]
        for _ in range(self.iterations):
            x = self.second_u(x)
            stages.append(torch.cat((x, vessel_logits), dim=1))
            x = torch.sigmoid(x)
            x = torch.cat((x, vessels), dim=1)
        return stages


HalfUNetECA = partial(HalfUNet, attention=ECABlock)
HalfUNetSE = partial(HalfUNet, attention=SEBlock)
HalfUNet32 = partial(HalfUNet, width=32)
HalfUNet96 = partial(HalfUNet, width=96)
HalfUNet4S = partial(HalfUNet, scales=4)
HalfUNet6S = partial(HalfUNet, scales=6)

SUBNETWORKS = {
    "Half-UNet": (HalfUNet, None),
    "Half-UNet-ECA": (HalfUNetECA, None),
    "RRWNet": (UNet, UNet),
    "H-RRWNet": (HalfUNet, HalfUNet),
    "H-RRWNet-SE": (HalfUNetSE, HalfUNetSE),
    "HE-RRWNet": (HalfUNetECA, HalfUNetECA),
    "HE-RRWNet-B": (HalfUNetECA, HalfUNet),
    "HE-RRWNet-RR": (HalfUNet, HalfUNetECA),
    "Half-UNet-and-U-Net": (HalfUNet, UNet),
    "U-Net-and-Half-UNet": (UNet, HalfUNet),
    "Half-RRWNet-32": (HalfUNet32, HalfUNet32),
    "Half-RRWNet-96": (HalfUNet96, HalfUNet96),
    "Half-RRWNet-4S": (HalfUNet4S, HalfUNet4S),
    "Half-RRWNet-6S": (HalfUNet6S, HalfUNet6S),
}


def build_model(name, iterations):
    base, refinement = SUBNETWORKS[name]
    if refinement is None:
        return RecursiveRefinementNetwork(base(3, 3), None, 0)
    return RecursiveRefinementNetwork(base(3, 3), refinement(3, 2), iterations)
