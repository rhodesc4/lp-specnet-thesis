"""
ric_resnet18.py — RIC-ResNet-18 (Mo & Zhao, "RIC-CNN: Rotation-Invariant
Coordinate Convolutional Neural Network", Pattern Recognition 146:109994, 2024;
arXiv:2211.11812).

Adapted from the official implementation:
  https://github.com/HanlinMo/Rotation-Invariant-Coordinate-Convolutional-Neural-Network
  (file ResNet18/RIC_ResNet18.py)

Requires: torchvision (deform_conv2d). No CUDA op build needed.
"""

import math

import torch
import torch.nn as nn
import torchvision


def ric_offsets(height: int, width: int) -> torch.Tensor:
    """(1, 18, H, W) fixed RIC-C offsets for a 3x3 kernel at output resolution
    HxW. Replicates Mo & Zhao's generate_coordinates(batch_size, H, W)
    (without the .cuda() call and batch expansion, which happen later)."""
    center_r, center_c = height / 2.0 - 0.5, width / 2.0 - 0.5
    rows = torch.arange(height, dtype=torch.float32)
    cols = torch.arange(width, dtype=torch.float32)
    grid_r, grid_c = torch.meshgrid(rows, cols, indexing="ij")
    theta = torch.atan2(grid_c - center_c, grid_r - center_r) % (2.0 * math.pi)
    theta = torch.round(10000.0 * theta) / 10000.0  # keep their quantization

    # standard 3x3 grid positions in row-major order, center point 4th+1
    grid_pos = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 0),
                (0, 1), (1, -1), (1, 0), (1, 1)]
    ring = [0, 1, 2, 3, None, 4, 5, 6, 7]  # ring angle index k per grid pos
    coords = torch.zeros(height, width, 18)
    for pos, ((gr, gc), k) in enumerate(zip(grid_pos, ring)):
        if k is None:  # center tap: zero offset
            continue
        ang = theta + k * (math.pi / 4.0)
        coords[:, :, 2 * pos] = torch.cos(ang) - gr
        coords[:, :, 2 * pos + 1] = torch.sin(ang) - gc
    return coords.permute(2, 0, 1).unsqueeze(0).contiguous()  # (1,18,H,W)


class _RICBasicBlock(nn.Module):
    """ResNet basic block with both convs replaced by RIC-C
    (torchvision deform_conv2d with fixed rotation-invariant offsets)."""

    def __init__(self, in_ch, out_ch, res, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, stride=stride, padding=1,
                               bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, stride=1, padding=1,
                               bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.relu = nn.ReLU(inplace=True)
        self.down = (nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 1, stride=stride, bias=False),
            nn.BatchNorm2d(out_ch)) if stride != 1 or in_ch != out_ch
            else nn.Sequential())
        out_res = res // stride
        self.register_buffer("offsets", ric_offsets(out_res, out_res))

    def _ric(self, x, conv):
        off = self.offsets
        if off.shape[0] != x.shape[0]:
            off = off.expand(x.shape[0], -1, -1, -1)
        return torchvision.ops.deform_conv2d(
            x, off.contiguous(), conv.weight, stride=conv.stride,
            padding=conv.padding)

    def forward(self, x):
        idt = self.down(x)
        out = self.relu(self.bn1(self._ric(x, self.conv1)))
        out = self.bn2(self._ric(out, self.conv2))
        return self.relu(out + idt)


class RICResNet18(nn.Module):
    """RIC-ResNet-18 on 128x128 grayscale (CIFAR-style stem, as in the
    official implementation): stem 3x3/s1 -> maxpool -> 4 stages of 2 RIC
    basic blocks -> global avgpool -> fc. Zero extra parameters vs. the
    corresponding ResNet-18 (RIC-C reuses the same weights)."""

    def __init__(self, num_classes, in_channels=1, img_size=128):
        super().__init__()
        self.stem_conv = nn.Conv2d(in_channels, 64, 3, stride=1, padding=1,
                                   bias=False)
        self.stem_bn = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(2)
        self.register_buffer("stem_offsets",
                             ric_offsets(img_size, img_size))
        r = img_size // 2
        self.layer1 = nn.Sequential(_RICBasicBlock(64, 64, r),
                                    _RICBasicBlock(64, 64, r))
        self.layer2 = nn.Sequential(_RICBasicBlock(64, 128, r, stride=2),
                                    _RICBasicBlock(128, 128, r // 2))
        self.layer3 = nn.Sequential(_RICBasicBlock(128, 256, r // 2, stride=2),
                                    _RICBasicBlock(256, 256, r // 4))
        self.layer4 = nn.Sequential(_RICBasicBlock(256, 512, r // 4, stride=2),
                                    _RICBasicBlock(512, 512, r // 8))
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512, num_classes)
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out",
                                        nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        off = self.stem_offsets
        if off.shape[0] != x.shape[0]:
            off = off.expand(x.shape[0], -1, -1, -1)
        out = torchvision.ops.deform_conv2d(x, off.contiguous(),
                                            self.stem_conv.weight, padding=1)
        out = self.maxpool(self.relu(self.stem_bn(out)))
        out = self.layer4(self.layer3(self.layer2(self.layer1(out))))
        return self.fc(self.avgpool(out).flatten(1))


if __name__ == "__main__":
    for nc in (24, 11):
        m = RICResNet18(num_classes=nc)
        n = sum(p.numel() for p in m.parameters())
        print(f"RIC-ResNet18 (nc={nc}): {n/1e6:.4f}M params")
    x = torch.randn(2, 1, 128, 128)
    print("forward OK:", tuple(RICResNet18(24)(x).shape))
