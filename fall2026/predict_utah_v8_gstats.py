"""
Full-region fault probability map with the v8 model
(frozen DINOv2 + full-resolution detail branch).

Model definition copied verbatim from train_dino_wgf_v8.py so the
state_dict loads and the forward pass matches. Inference machinery
(percentile normalization, 256/128 sliding window, Hann blending,
GeoTIFF output) is unchanged from predict_wgf_v7.py.

Writes:
  * wgf_pred_prob_v8.tif  -- float32 fault probability [0,1]
  * wgf_pred_bin_v8.tif   -- uint8 mask at THRESHOLD (v8 best_t 0.41)

Utah pilot copy for MacBook (run from ~/Desktop/phrithvi/utah):
    python predict_utah_v8_mac.py
Normalization test: channel percentiles (1, 99) are taken from the GARLOCK
channel tifs (STATS_DIR, same sampler and seed as predict_wgf_v8.py) instead of Utah.
Changes vs predict_wgf_v8.py: input/output paths, device (cuda > mps > cpu),
autocast only on cuda (fp32 on mps/cpu), progress timing. Model code unchanged.
"""

import time
import numpy as np
import rasterio
from rasterio.windows import Window
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import Dinov2Model

# ----------------------------- config ---------------------------------
TIF_DIR = Path("pilot_b/ch")
FILES = ["hillshade.tif", "slope.tif", "aspect_sin.tif",
         "aspect_cos.tif", "roughness.tif"]
CKPT = Path("model/best.pth")
OUT_PROB = Path("pilot_b/utah_pred_prob_v8_gstats.tif")
OUT_BIN = Path("pilot_b/utah_pred_bin_v8_gstats.tif")
STATS_DIR = Path("../profDEM/ground")

BACKBONE = "facebook/dinov2-base"
VIT_SIZE = 252
N_LAST_LAYERS = 4
DINO_PROJ = 128
STEM_CH = 32

PATCH = 256
STRIDE = 128
BATCH = 8                 # v8 holds a 128ch full-res tensor; halved from v7
THRESHOLD = 0.41          # outputs_wgf_v8/test_results.json best_threshold
SAMPLE_ROWS = 200
SEED = 42
# ----------------------------------------------------------------------

if torch.cuda.is_available():
    device = torch.device("cuda")
elif torch.backends.mps.is_available():
    device = torch.device("mps")
else:
    device = torch.device("cpu")
IMNET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMNET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


class DinoFaultNetV8(nn.Module):
    """Mirrors train_dino_wgf_v8.py exactly for state_dict load."""

    def __init__(self):
        super().__init__()
        self.adapter = nn.Conv2d(5, 3, 1, bias=True)
        self.backbone = Dinov2Model.from_pretrained(BACKBONE)
        for p in self.backbone.parameters():
            p.requires_grad = False
        self.backbone.eval()
        hid = self.backbone.config.hidden_size

        self.proj = nn.Sequential(
            nn.Conv2d(hid * N_LAST_LAYERS, DINO_PROJ, 1), nn.GELU(),
            nn.Conv2d(DINO_PROJ, DINO_PROJ, 3, padding=1), nn.GELU(),
        )
        self.stem = nn.Sequential(
            nn.Conv2d(5, STEM_CH, 3, padding=1), nn.GELU(),
            nn.Conv2d(STEM_CH, STEM_CH, 3, padding=1), nn.GELU(),
            nn.Conv2d(STEM_CH, STEM_CH, 3, padding=1), nn.GELU(),
        )
        self.head = nn.Sequential(
            nn.Conv2d(DINO_PROJ + STEM_CH, 64, 3, padding=1), nn.GELU(),
            nn.Conv2d(64, 64, 3, padding=1), nn.GELU(),
            nn.Conv2d(64, 1, 1),
        )
        self.register_buffer("mean", IMNET_MEAN)
        self.register_buffer("std", IMNET_STD)

    def forward(self, x):
        B, _, H, W = x.shape
        x3 = (self.adapter(x) - self.mean) / self.std
        x3 = F.interpolate(x3, size=(VIT_SIZE, VIT_SIZE),
                           mode="bilinear", align_corners=False)
        out = self.backbone(pixel_values=x3, output_hidden_states=True)
        g = VIT_SIZE // 14
        feats = [hs[:, 1:, :].transpose(1, 2).reshape(B, -1, g, g)
                 for hs in out.hidden_states[-N_LAST_LAYERS:]]
        f = self.proj(torch.cat(feats, dim=1))
        f = F.interpolate(f, size=(H, W), mode="bilinear", align_corners=False)
        d = self.stem(x)
        return self.head(torch.cat([f, d], dim=1)).squeeze(1)


def channel_stats(path, n_rows, rng):
    with rasterio.open(path) as src:
        H, W = src.height, src.width
        nodata = src.nodata
        rows = rng.choice(H, size=min(n_rows, H), replace=False)
        vals = []
        for r in sorted(rows):
            band = src.read(1, window=Window(0, int(r), W, 1)).astype(np.float32)
            v = np.isfinite(band)
            if nodata is not None:
                v &= band != nodata
            vals.append(band[v])
        vals = np.concatenate(vals)
    return float(np.percentile(vals, 1)), float(np.percentile(vals, 99)), nodata


def hann2d(n):
    w = np.hanning(n + 2)[1:-1].astype(np.float32)
    return np.outer(w, w) + 1e-3


def main():
    rng = np.random.default_rng(SEED)
    paths = [TIF_DIR / f for f in FILES]
    for p in paths:
        assert p.exists(), f"missing {p}"

    print("computing channel stats...", flush=True)
    own = [channel_stats(p, SAMPLE_ROWS, np.random.default_rng(SEED)) for p in paths]
    gpaths = [STATS_DIR / f for f in FILES]
    for p in gpaths:
        assert p.exists(), f"missing {p}"
    garlock = [channel_stats(p, SAMPLE_ROWS, rng) for p in gpaths]
    for f, (ulo, uhi, _), (glo, ghi, _) in zip(FILES, own, garlock):
        print(f"{f:15s} utah p1/p99 {ulo:9.3f} {uhi:9.3f} | garlock p1/p99 {glo:9.3f} {ghi:9.3f}", flush=True)
    # use Garlock range, keep each Utah file's own nodata value
    stats = [(g[0], g[1], u[2]) for g, u in zip(garlock, own)]

    model = DinoFaultNetV8().to(device)
    state = torch.load(CKPT, map_location=device)
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing or unexpected:
        print(f"WARNING state_dict mismatch: missing={list(missing)[:8]} "
              f"unexpected={list(unexpected)[:8]}", flush=True)
    else:
        print("state_dict loaded with no missing or unexpected keys", flush=True)
    model.eval()
    print(f"loaded {CKPT}", flush=True)

    srcs = [rasterio.open(p) for p in paths]
    H, W = srcs[0].height, srcs[0].width
    prof = srcs[0].profile.copy()
    print(f"grid {W}x{H}", flush=True)

    acc = np.zeros((H, W), dtype=np.float32)
    wgt = np.zeros((H, W), dtype=np.float32)
    hann = hann2d(PATCH)

    ys = list(range(0, max(H - PATCH, 0) + 1, STRIDE))
    xs = list(range(0, max(W - PATCH, 0) + 1, STRIDE))
    if ys[-1] != H - PATCH:
        ys.append(H - PATCH)
    if xs[-1] != W - PATCH:
        xs.append(W - PATCH)

    batch_imgs, batch_pos = [], []

    def flush_batch():
        nonlocal batch_imgs, batch_pos
        if not batch_imgs:
            return
        x = torch.from_numpy(np.stack(batch_imgs)).to(device)
        with torch.no_grad():
            if device.type == "cuda":
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    p = torch.sigmoid(model(x).float()).cpu().numpy()
            else:
                p = torch.sigmoid(model(x).float()).cpu().numpy()
        for prob, (y0, x0) in zip(p, batch_pos):
            acc[y0:y0 + PATCH, x0:x0 + PATCH] += prob * hann
            wgt[y0:y0 + PATCH, x0:x0 + PATCH] += hann
        batch_imgs, batch_pos = [], []

    total = len(ys) * len(xs)
    t0 = time.time()
    print(f"device {device}", flush=True)
    done = 0
    for y in ys:
        for x in xs:
            win = Window(x, y, PATCH, PATCH)
            chans = np.zeros((5, PATCH, PATCH), dtype=np.float32)
            valid = np.ones((PATCH, PATCH), dtype=bool)
            for i, src in enumerate(srcs):
                lo, hi, nodata = stats[i]
                a = src.read(1, window=win).astype(np.float32)
                v = np.isfinite(a)
                if nodata is not None:
                    v &= a != nodata
                valid &= v
                a = np.clip(a, lo, hi)
                a = (a - lo) / (hi - lo + 1e-8)
                a[~v] = 0.0
                chans[i] = a
            if valid.mean() < 0.05:
                done += 1
                continue
            batch_imgs.append(chans)
            batch_pos.append((y, x))
            if len(batch_imgs) >= BATCH:
                flush_batch()
            done += 1
        if (ys.index(y)) % 5 == 0:
            print(f"row y={y} ({done}/{total} windows) {time.time() - t0:.0f}s", flush=True)
    flush_batch()

    for s in srcs:
        s.close()

    prob = np.where(wgt > 0, acc / np.maximum(wgt, 1e-8), 0.0).astype(np.float32)

    prof.update(dtype="float32", count=1, compress="lzw", nodata=None)
    with rasterio.open(OUT_PROB, "w", **prof) as dst:
        dst.write(prob, 1)
    prof.update(dtype="uint8")
    with rasterio.open(OUT_BIN, "w", **prof) as dst:
        dst.write((prob > THRESHOLD).astype(np.uint8), 1)
    print(f"saved {OUT_PROB} and {OUT_BIN} (threshold {THRESHOLD})", flush=True)


if __name__ == "__main__":
    main()
