"""ResNet34 U-Net for the backbone comparison (B0+): ImageNet initialized or random, 5 terrain channels in,
full resolution logits out. Encoder = HF transformers ResNetModel (microsoft/resnet-34, Apache 2.0), so no new
dependency beyond what train_dino_next.py already imports.

First conv (Archaeoscape, NeurIPS 2024, style): the pretrained RGB weights are kept and summed onto channel 0
(hillshade, the channel that looks like a gray photo), the other input channels start at N(0, 0.01). Hillshade is
normalized with the ImageNet gray statistics, the other channels (already in [0, 1]) with mean 0.5, std 0.25.

Decoder: standard U-Net (bilinear up, concat skip, two conv3x3 + BN + ReLU) over the ResNet stages
(strides 32, 16, 8, 4), then stride 2 and 1 without skips, fused with the same 3 layer full resolution
"detail" stem as DinoFaultNetV8 before the head. About 24.5M parameters, all trainable.

Used by train_dino_next.py (ARCH=unet_r34, UNET_PRETRAINED=1|0, N_HEADS) and predict_region_v8.py (arch and
n_heads read from test_results.json). Both scripts call build(arch, in_ch=5, pretrained=..., n_heads=...).
N_HEADS=2 adds a second small head on the shared trunk for coarse labels (B3, 2026-10-15); inference uses head 0.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import ResNetConfig, ResNetModel

R34_CONFIG = dict(embedding_size=64, hidden_sizes=[64, 128, 256, 512], depths=[3, 4, 6, 3],
                  layer_type="basic", num_channels=3)
HUB_ID = "microsoft/resnet-34"
IMNET_GRAY_MEAN, IMNET_GRAY_STD = 0.449, 0.226


class ConvBlock(nn.Sequential):
    def __init__(self, cin, cout):
        super().__init__(nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
                         nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


def _up(x):
    return F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)


class UNetR34(nn.Module):
    def __init__(self, in_ch=5, pretrained=True, stem_ch=32, n_heads=1):
        super().__init__()
        self.pretrained = pretrained
        self.n_heads = n_heads
        if pretrained:
            self.encoder = ResNetModel.from_pretrained(HUB_ID)
        else:
            self.encoder = ResNetModel(ResNetConfig(**R34_CONFIG))
        old = self.encoder.embedder.embedder.convolution          # (64, 3, 7, 7)
        new = nn.Conv2d(in_ch, old.out_channels, old.kernel_size, stride=old.stride, padding=old.padding, bias=False)
        with torch.no_grad():
            if pretrained:
                new.weight.zero_()
                new.weight[:, 0] = old.weight.sum(1)                       # gray response on the hillshade channel
                new.weight[:, 1:] = 0.01 * torch.randn_like(new.weight[:, 1:])
        self.encoder.embedder.embedder.convolution = new
        self.encoder.embedder.num_channels = in_ch                   # HF checks pixel_values.shape[1] against this
        self.encoder.config.num_channels = in_ch
        self.encoder.pooler = nn.Identity()
        c1, c2, c3, c4 = R34_CONFIG["hidden_sizes"]
        self.up16 = ConvBlock(c4 + c3, 256)
        self.up8 = ConvBlock(256 + c2, 128)
        self.up4 = ConvBlock(128 + c1, 64)
        self.up2 = ConvBlock(64, 32)
        self.up1 = ConvBlock(32, 16)
        self.stem = nn.Sequential(                                   # same detail branch as DinoFaultNetV8
            nn.Conv2d(in_ch, stem_ch, 3, padding=1), nn.GELU(),
            nn.Conv2d(stem_ch, stem_ch, 3, padding=1), nn.GELU(),
            nn.Conv2d(stem_ch, stem_ch, 3, padding=1), nn.GELU(),
        )
        self.head = nn.Sequential(ConvBlock(16 + stem_ch, 32), nn.Conv2d(32, 1, 1))
        # extra heads on the shared trunk (Luo and Yang, ECCV 2020: one head per label quality). Head 0 is the
        # precise label head and the one used at inference; head 1 trains on coarse labels (California CGS).
        self.extra_heads = nn.ModuleList([nn.Sequential(ConvBlock(16 + stem_ch, 32), nn.Conv2d(32, 1, 1))
                                          for _ in range(n_heads - 1)])
        mean = torch.full((1, in_ch, 1, 1), 0.5); std = torch.full((1, in_ch, 1, 1), 0.25)
        mean[0, 0] = IMNET_GRAY_MEAN; std[0, 0] = IMNET_GRAY_STD
        self.register_buffer("mean", mean)
        self.register_buffer("std", std)

    def forward(self, x, all_heads=False):                           # x: (B, in_ch, H, W) in [0, 1]
        xn = (x - self.mean) / self.std
        hs = self.encoder(pixel_values=xn, output_hidden_states=True).hidden_states   # embedder, s1 (/4), s2 (/8), s3 (/16), s4 (/32)
        e1, e2, e3, e4 = hs[1], hs[2], hs[3], hs[4]
        d = self.up16(torch.cat([_up(e4), e3], 1))
        d = self.up8(torch.cat([_up(d), e2], 1))
        d = self.up4(torch.cat([_up(d), e1], 1))
        d = self.up2(_up(d))
        d = self.up1(_up(d))
        f = torch.cat([d, self.stem(x)], 1)
        if not all_heads:
            return self.head(f).squeeze(1)                           # (B, H, W), precise head
        return torch.stack([self.head(f).squeeze(1)] + [h(f).squeeze(1) for h in self.extra_heads], 1)   # (B, n_heads, H, W)

    def feature_maps(self, x):
        """stride 16 encoder feature (B, 256, H/16, W/16) for a later token level fusion (proposal Objective 1C)."""
        xn = (x - self.mean) / self.std
        return self.encoder(pixel_values=xn, output_hidden_states=True).hidden_states[3]


def build(arch, in_ch=5, pretrained=True, n_heads=1):
    if arch == "unet_r34":
        return UNetR34(in_ch=in_ch, pretrained=pretrained, n_heads=n_heads)
    raise ValueError(f"unknown arch {arch}")
