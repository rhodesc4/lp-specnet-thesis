"""LP-SpecNet model components."""

import torch
import torch.nn as nn
import torch.nn.functional as F


def _pad_or_wrap(x, pads, wrap):
    """Circular pad if wrap=True, else zero pad (one axis at a time)."""
    if wrap:
        return F.pad(x, pads, mode="circular")
    return F.pad(x, pads, mode="constant", value=0)


class CircularConv2d(nn.Module):
    """Convolution with independent wrap control for theta and log-radius."""

    def __init__(self, in_ch, out_ch, kernel_size=3, stride=1,
                 wrap_theta=True, wrap_r=False):
        super().__init__()
        self.p = kernel_size // 2
        self.wrap_theta = wrap_theta
        self.wrap_r = wrap_r
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size, stride=stride, padding=0)

    def forward(self, x):
        p = self.p
        x = _pad_or_wrap(x, (0, 0, p, p), self.wrap_theta)  # theta (top/bottom)
        x = _pad_or_wrap(x, (p, p, 0, 0), self.wrap_r)      # log-r (left/right)
        return self.conv(x)


def make_conv(in_ch, out_ch, k, stride=1, circular=False, circular_r=False):
    if circular or circular_r:
        return CircularConv2d(in_ch, out_ch, k, stride=stride,
                              wrap_theta=circular, wrap_r=circular_r)
    return nn.Conv2d(in_ch, out_ch, k, stride=stride, padding=k // 2)


class BlurPool2d(nn.Module):
    """Fixed Tri-3 low-pass filter followed by stride-2 subsampling.

    Adapted from the official BlurPool implementation
    (https://github.com/adobe/antialiased-cnns); Tri-3 filter only, padding
    reworked for log-polar geometry (circular along theta, reflect along
    log-radius).

    Theta uses circular padding when enabled; log-radius uses reflection unless
    circular_r is enabled. See Zhang, Making CNNs Shift-Invariant Again
    (ICML 2019).
    """

    def __init__(self, channels: int, circular: bool = True, circular_r: bool = False):
        super().__init__()
        self.channels = channels
        self.circular = circular
        self.circular_r = circular_r
        k = torch.tensor([1.0, 2.0, 1.0])
        k2 = torch.outer(k, k)
        k2 = k2 / k2.sum()
        self.register_buffer("filt", k2.expand(channels, 1, 3, 3).clone())

    def forward(self, x):
        theta_mode = "circular" if self.circular else "reflect"
        r_mode = "circular" if self.circular_r else "reflect"
        # A singleton axis has no reflected neighbor; extend its sole value.
        if x.shape[-2] == 1 and theta_mode == "reflect": theta_mode = "replicate"
        if x.shape[-1] == 1 and r_mode == "reflect": r_mode = "replicate"
        x = F.pad(x, (0, 0, 1, 1), mode=theta_mode)  # H = theta
        x = F.pad(x, (1, 1, 0, 0), mode=r_mode)      # W = log-r
        return F.conv2d(x, self.filt, stride=2, groups=self.channels)


class DownBlock(nn.Module):
    """Downsample with a strided convolution or Conv-BN-ReLU-BlurPool."""

    def __init__(self, in_ch, out_ch, k=3, circular=False, blurpool=False,
                 circular_r=False):
        super().__init__()
        self.blurpool = blurpool
        if blurpool:
            self.conv = make_conv(in_ch, out_ch, k, stride=1, circular=circular,
                                  circular_r=circular_r)
            self.bn = nn.BatchNorm2d(out_ch)
            self.pool = BlurPool2d(out_ch, circular=circular, circular_r=circular_r)
        else:
            self.conv = make_conv(in_ch, out_ch, k, stride=2, circular=circular,
                                  circular_r=circular_r)
            self.bn = nn.BatchNorm2d(out_ch)
            self.pool = None

    def forward(self, x):
        x = F.relu(self.bn(self.conv(x)))
        if self.pool is not None:
            x = self.pool(x)
        return x


class ResBlock(nn.Module):
    """Simple residual block: two conv layers with a skip connection."""

    def __init__(self, channels, circular=False, circular_r=False, k=3):
        super().__init__()
        self.conv1 = make_conv(channels, channels, k, circular=circular,
                               circular_r=circular_r)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = make_conv(channels, channels, k, circular=circular,
                               circular_r=circular_r)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x):
        residual = x
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.bn2(self.conv2(x))
        x = F.relu(x + residual)
        return x


class CNNBranch(nn.Module):
    """Deeper CNN with residual blocks for processing FFT magnitude spectra.

    Input: (B, in_channels, H, W)
    Output: (B, feat_dim)
    """

    def __init__(
        self,
        in_channels: int = 1,
        feat_dim: int = 256,
        circular: bool = False,
        circular_r: bool = False,
        blurpool: bool = False,
        blurpool_stem: bool = False,
        kernel_size: int = 3,
    ):
        super().__init__()
        # The stem remains 5x5; kernel_size applies only to residual stages.
        self.stem = DownBlock(
            in_channels, 32, k=5, circular=circular, blurpool=blurpool_stem,
            circular_r=circular_r,
        )
        self.stage1 = nn.Sequential(
            ResBlock(32, circular=circular, circular_r=circular_r, k=kernel_size),
            DownBlock(32, 64, kernel_size, circular=circular, blurpool=blurpool,
                      circular_r=circular_r),
        )
        self.stage2 = nn.Sequential(
            ResBlock(64, circular=circular, circular_r=circular_r, k=kernel_size),
            DownBlock(64, 128, kernel_size, circular=circular, blurpool=blurpool,
                      circular_r=circular_r),
        )
        self.stage3 = nn.Sequential(
            ResBlock(128, circular=circular, circular_r=circular_r, k=kernel_size),
            DownBlock(128, 256, kernel_size, circular=circular, blurpool=blurpool,
                      circular_r=circular_r),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(256, feat_dim),
            nn.ReLU(),
            nn.Dropout(0.4),
        )

    def forward(self, x):
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.pool(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        return x


class MLPBranch(nn.Module):
    """MLP for processing the DSP feature vector (46-dim grayscale / 144-dim RGB)."""

    def __init__(self, input_dim: int = 80, feat_dim: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.BatchNorm1d(input_dim),
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, feat_dim),
            nn.ReLU(),
            nn.Dropout(0.3),
        )

    def forward(self, x):
        return self.net(x)


class GatedFusion(nn.Module):
    """Gated Multimodal Unit for the CNN and spectral-statistics branches."""

    def __init__(self, cnn_dim: int, mlp_dim: int, fused_dim: int = 256):
        super().__init__()
        self.proj_cnn = nn.Linear(cnn_dim, fused_dim)
        self.proj_mlp = nn.Linear(mlp_dim, fused_dim)
        self.gate = nn.Linear(cnn_dim + mlp_dim, fused_dim)
        self.fused_dim = fused_dim

    def forward(self, cnn_feat: torch.Tensor, mlp_feat: torch.Tensor):
        h_cnn = torch.tanh(self.proj_cnn(cnn_feat))
        h_mlp = torch.tanh(self.proj_mlp(mlp_feat))
        z = torch.sigmoid(self.gate(torch.cat([cnn_feat, mlp_feat], dim=1)))
        return z * h_cnn + (1 - z) * h_mlp


class TextureClassifier(nn.Module):
    """Hybrid CNN+MLP model for texture classification.

    Args:
        num_classes: Number of material classes (11 for KTH-TIPS2).
        in_channels: 1 for grayscale FFT, 3 for RGB FFT.
        use_dsp: Whether to include the DSP feature branch.
        dsp_dim: Dimensionality of DSP feature vector (46 grayscale, 144 RGB).
        cnn_feat_dim: CNN branch output dimension.
        mlp_feat_dim: MLP branch output dimension.
        circular: Circular padding along theta in the CNN (log-polar only).
        blurpool: Use anti-aliased downsampling at stage transitions.
        blurpool_stem: Use anti-aliased downsampling in the 5x5 stem.
        fusion: ``concat`` or ``gated``; single-branch models use concatenation.
    """

    def __init__(
        self,
        num_classes: int = 11,
        in_channels: int = 1,
        use_cnn: bool = True,
        use_dsp: bool = True,
        dsp_dim: int = 46,
        cnn_feat_dim: int = 256,
        mlp_feat_dim: int = 64,
        circular: bool = False,
        circular_r: bool = False,
        blurpool: bool = False,
        blurpool_stem: bool = False,
        fusion: str = "concat",
        kernel_size: int = 3,
    ):
        super().__init__()
        assert use_cnn or use_dsp, "Model needs at least one branch (CNN or DSP)."
        assert fusion in ("concat", "gated"), f"Unknown fusion mode: {fusion}"
        self.use_cnn = use_cnn
        self.use_dsp = use_dsp
        # Gated fusion requires both branches.
        self.fusion = fusion if (use_cnn and use_dsp) else "concat"

        fusion_dim = 0
        if use_cnn:
            self.cnn = CNNBranch(
                in_channels=in_channels,
                feat_dim=cnn_feat_dim,
                circular=circular,
                circular_r=circular_r,
                blurpool=blurpool,
                blurpool_stem=blurpool_stem,
                kernel_size=kernel_size,
            )
            fusion_dim += cnn_feat_dim
        else:
            self.cnn = None

        if use_dsp:
            self.mlp = MLPBranch(input_dim=dsp_dim, feat_dim=mlp_feat_dim)
            fusion_dim += mlp_feat_dim
        else:
            self.mlp = None

        if self.fusion == "gated":
            self.gated_fusion = GatedFusion(
                cnn_dim=cnn_feat_dim, mlp_dim=mlp_feat_dim, fused_dim=cnn_feat_dim
            )
            fusion_dim = self.gated_fusion.fused_dim
        else:
            self.gated_fusion = None

        self.classifier = nn.Sequential(
            nn.Linear(fusion_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(128, num_classes),
        )

    def forward(
        self, spectrum: torch.Tensor = None, dsp: torch.Tensor = None
    ) -> torch.Tensor:
        feats = []
        if self.use_cnn:
            assert spectrum is not None, (
                "use_cnn=True but spectrum is None (check dataset compute_spectrum "
                "and batch collation)."
            )
            feats.append(self.cnn(spectrum))
        if self.use_dsp:
            assert dsp is not None, (
                "use_dsp=True but dsp is None (check dataset use_dsp and batch "
                "collation)."
            )
            feats.append(self.mlp(dsp))

        if self.fusion == "gated":
            assert len(feats) == 2, (
                "Gated fusion requires both spectrum and spectral-stats inputs "
                "at forward time."
            )
            fused = self.gated_fusion(feats[0], feats[1])
        else:
            fused = feats[0] if len(feats) == 1 else torch.cat(feats, dim=1)
        logits = self.classifier(fused)
        return logits
