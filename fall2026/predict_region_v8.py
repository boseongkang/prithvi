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

Any region, MacBook (run from ~/Desktop/phrithvi/utah):
    python predict_region_v8.py <channel_dir> <out_prefix> [checkpoint]
    e.g. python predict_region_v8.py pilot_c/ch pilot_c/pred_v8 model/best.pth
Changes vs predict_wgf_v8.py: input/output paths, device (cuda > mps > cpu),
autocast only on cuda (fp32 on mps/cpu), progress timing. Model code unchanged.
"""

import os
import time
import numpy as np
import rasterio
from rasterio.windows import Window
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import Dinov2Model, AutoModel

# ----------------------------- config ---------------------------------
import sys
TIF_DIR = Path(sys.argv[1])
FILES = ["hillshade.tif", "slope.tif", "aspect_sin.tif",
         "aspect_cos.tif", "roughness.tif"]
CKPT = Path(sys.argv[3]) if len(sys.argv) > 3 else Path("model/best.pth")
OUT_PROB = Path(sys.argv[2] + "_prob.tif")
OUT_BIN = Path(sys.argv[2] + "_bin.tif")

BACKBONE = os.environ.get("BACKBONE", "facebook/dinov2-base")
VIT_SIZE = int(os.environ.get("VIT_SIZE", "252"))
N_LAST_LAYERS = 4
DINO_PROJ = 128
STEM_CH = 32

PATCH = int(os.environ.get("PATCH", "256"))
STRIDE = int(os.environ.get("STRIDE", str(PATCH // 2)))
BATCH = 8                 # v8 holds a 128ch full-res tensor; halved from v7
THRESHOLD = 0.41          # outputs_wgf_v8/test_results.json best_threshold
SAMPLE_ROWS = 200
# MODEL=segformer: SegFormer checkpoints (v5, v6, v6c). SEG_SCRIPT = the training script
# that produced the checkpoint; its forward_logits() is reused so inference matches training.
MODEL = os.environ.get("MODEL", "dino")
SEG_SCRIPT = os.environ.get("SEG_SCRIPT", "")
# STATS_DIR: take the (1, 99) percentile normalization from another channel folder
# (e.g. the training region) instead of the region being predicted
STATS_DIR = os.environ.get("STATS_DIR", "")
# GRAD: slope weighted aspect input (train_dino_next.py GRAD=1). Default: read from test_results.json next to the checkpoint.
def _cfg():
    try:
        import json
        return json.load(open(CKPT.parent / "test_results.json"))["config"]
    except Exception:
        return {}
_C = _cfg()
GRAD = os.environ.get("GRAD", "1" if _C.get("grad") else "0") == "1"
# DROP_HS: hillshade replaced by the constant 0.5, as in training with DROP_HS=1 (train_dino_next.py). Default: from the checkpoint's config.
DROP_HS = os.environ.get("DROP_HS", "1" if _C.get("drop_hs") else "0") == "1"
# ARCH: dino (DinoFaultNetV8) or unet_r34 (unet_models.py). Default: from test_results.json next to the checkpoint.
ARCH = os.environ.get("ARCH", _C.get("arch", "dino"))
# TTA=1 (2026-10-19): 8 dihedral views per window (same loop as train_dino_next.py collect_probs), aspect vectors
# transformed with the view when the checkpoint was trained with AUG_ASPECT (config aug_aspect, env override).
# Also writes <out>_std.tif, the Hann weighted standard deviation of the 8 views: where the views disagree, the
# prediction depends on the orientation of the input (one of the shortcut diagnostics). Inference cost x 8.
TTA = os.environ.get("TTA", "0") == "1"
AUG_ASPECT = os.environ.get("AUG_ASPECT", "1" if _C.get("aug_aspect") else "0") == "1"
DIHEDRAL = [(k, f) for k in range(4) for f in (False, True)]
OUT_STD = Path(sys.argv[2] + "_std.tif")
# VIEW=k,f (2026-10-19): a single dihedral view instead of the plain pass: every channel rotated by k x 90 degrees
# (then flipped left right when f=1), the aspect vectors transformed with it, the prediction mapped back. This is
# exactly the training augmentation (AUG_ASPECT=1), so scoring the 8 views one by one asks whether the model is
# indifferent to a consistent rotation of the terrain; rotating the aspect channel alone (channel_variants.py)
# cannot ask that, because it makes the aspect inconsistent with the slope field.
VIEW = tuple(int(v) for v in os.environ["VIEW"].split(",")) if os.environ.get("VIEW") else None


def aspect_torch(x, k, fl):
    """copy of train_dino_next.py: x (B, 5, H, W) after torch.rot90(k, dims=(2, 3)) then flip(dims=(3,)) when fl."""
    s, c = 2 * x[:, 2] - 1, 2 * x[:, 3] - 1
    for _ in range(k % 4):
        s, c = -c, s
    if fl:
        s = -s
    x = x.clone()
    x[:, 2], x[:, 3] = (s + 1) / 2, (c + 1) / 2
    return x


def predict_views(model, x):
    """returns (mean prob, std over views) as (B, H, W) tensors; one view when TTA is off (std 0)."""
    def one(xt):
        if device.type == "cuda":
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                return torch.sigmoid(model(xt).float())
        return torch.sigmoid(model(xt).float())
    if VIEW is not None:
        k, fl = VIEW
        xt = torch.rot90(x, k, dims=(2, 3))
        if fl:
            xt = torch.flip(xt, dims=(3,))
        if AUG_ASPECT and (k or fl):
            xt = aspect_torch(xt, k, fl)
        pt = one(xt)
        if fl:
            pt = torch.flip(pt, dims=(2,))
        pt = torch.rot90(pt, -k, dims=(1, 2))
        return pt, torch.zeros_like(pt)
    if not TTA:
        p = one(x)
        return p, torch.zeros_like(p)
    acc = torch.zeros(x.shape[0], x.shape[2], x.shape[3], device=device)
    acc2 = torch.zeros_like(acc)
    for k, fl in DIHEDRAL:
        xt = torch.rot90(x, k, dims=(2, 3))
        if fl:
            xt = torch.flip(xt, dims=(3,))
        if AUG_ASPECT and (k or fl):
            xt = aspect_torch(xt, k, fl)
        pt = one(xt)
        if fl:
            pt = torch.flip(pt, dims=(2,))
        pt = torch.rot90(pt, -k, dims=(1, 2))
        acc += pt; acc2 += pt * pt
    n = len(DIHEDRAL)
    mean = acc / n
    return mean, torch.sqrt(torch.clamp(acc2 / n - mean * mean, min=0.0))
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
        self.backbone = AutoModel.from_pretrained(BACKBONE)
        self.n_skip = 1 + int(getattr(self.backbone.config, "num_register_tokens", 0) or 0)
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
        if GRAD:
            g = x[:, 1:2]
            x = torch.cat([x[:, :2], (g * (2 * x[:, 2:4] - 1) + 1) / 2, x[:, 4:]], dim=1)
        B, _, H, W = x.shape
        x3 = (self.adapter(x) - self.mean) / self.std
        x3 = F.interpolate(x3, size=(VIT_SIZE, VIT_SIZE),
                           mode="bilinear", align_corners=False)
        out = self.backbone(pixel_values=x3, output_hidden_states=True)
        g = VIT_SIZE // 14
        feats = [hs[:, self.n_skip:, :].transpose(1, 2).reshape(B, -1, g, g)
                 for hs in out.hidden_states[-N_LAST_LAYERS:]]
        f = self.proj(torch.cat(feats, dim=1))
        f = F.interpolate(f, size=(H, W), mode="bilinear", align_corners=False)
        d = self.stem(x)
        return self.head(torch.cat([f, d], dim=1)).squeeze(1)


class SegWrap(nn.Module):
    """SegFormer built and run exactly as in the training script given by SEG_SCRIPT."""

    def __init__(self):
        super().__init__()
        import importlib.util
        from transformers import SegformerForSemanticSegmentation
        spec = importlib.util.spec_from_file_location("seg_train", SEG_SCRIPT)
        self.mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.mod)
        self.net = SegformerForSemanticSegmentation.from_pretrained(
            self.mod.MODEL_NAME, num_labels=1, num_channels=self.mod.IN_CHANNELS,
            ignore_mismatched_sizes=True)

    def load_state_dict(self, state, strict=True):
        return self.net.load_state_dict(state, strict=strict)

    def forward(self, x):
        out = self.mod.forward_logits(self.net, x)
        return out.squeeze(1) if out.dim() == 4 else out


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
    stat_paths = [Path(STATS_DIR) / f for f in FILES] if STATS_DIR else paths
    stats = [channel_stats(p, SAMPLE_ROWS, rng) for p in stat_paths]
    nod = [channel_stats(p, 1, np.random.default_rng(0))[2] for p in paths]   # nodata of the predicted region
    stats = [(lo, hi, nd) for (lo, hi, _), nd in zip(stats, nod)]
    print("normalization from " + (STATS_DIR or str(TIF_DIR)) + ": "
          + ", ".join(f"{f.split('.')[0]} {lo:.3g}..{hi:.3g}" for f, (lo, hi, _) in zip(FILES, stats)), flush=True)

    if MODEL == "segformer":
        model = SegWrap().to(device)
    elif ARCH != "dino":
        from unet_models import build
        model = build(ARCH, in_ch=5, pretrained=False, n_heads=int(_C.get("n_heads", 1))).to(device)   # weights come from the checkpoint; head 0 is used
    else:
        model = DinoFaultNetV8().to(device)
    state = torch.load(CKPT, map_location=device)
    # newer transformers renamed DINOv2 attention weights; map old checkpoint names
    if any(".attention.q_proj." in k for k in model.state_dict()):
        ren = [(".attention.attention.query.", ".attention.q_proj."),
               (".attention.attention.key.", ".attention.k_proj."),
               (".attention.attention.value.", ".attention.v_proj."),
               (".attention.output.dense.", ".attention.o_proj.")]
        new = {}
        for k, v in state.items():
            for x, y in ren:
                k = k.replace(x, y)
            new[k] = v
        state = new
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing or unexpected:
        print(f"WARNING state_dict mismatch: missing={list(missing)[:8]} "
              f"unexpected={list(unexpected)[:8]}", flush=True)
    else:
        print("state_dict loaded with no missing or unexpected keys", flush=True)
    model.eval()
    print(f"loaded {CKPT} | arch {ARCH} | GRAD input {GRAD} | DROP_HS {DROP_HS}", flush=True)

    srcs = [rasterio.open(p) for p in paths]
    H, W = srcs[0].height, srcs[0].width
    prof = srcs[0].profile.copy()
    print(f"grid {W}x{H}", flush=True)

    acc = np.zeros((H, W), dtype=np.float32)
    wgt = np.zeros((H, W), dtype=np.float32)
    sacc = np.zeros((H, W), dtype=np.float32) if TTA else None
    print(f"TTA {'8 dihedral views, aspect transformed ' + str(AUG_ASPECT) if TTA else 'off'}"
          + (f" | single view rot90 x{VIEW[0]}, flip {VIEW[1]}, aspect transformed {AUG_ASPECT}" if VIEW is not None else ""), flush=True)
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
            pm, ps = predict_views(model, x)
            p, sd = pm.cpu().numpy(), ps.cpu().numpy()
        for j, (prob, (y0, x0)) in enumerate(zip(p, batch_pos)):
            acc[y0:y0 + PATCH, x0:x0 + PATCH] += prob * hann
            wgt[y0:y0 + PATCH, x0:x0 + PATCH] += hann
            if TTA:
                sacc[y0:y0 + PATCH, x0:x0 + PATCH] += sd[j] * hann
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
            if DROP_HS:
                chans[0] = 0.5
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
    if TTA:
        std = np.where(wgt > 0, sacc / np.maximum(wgt, 1e-8), 0.0).astype(np.float32)
        prof.update(dtype="float32")
        with rasterio.open(OUT_STD, "w", **prof) as dst:
            dst.write(std, 1)
        v = wgt > 0
        print(f"saved {OUT_STD} (view std: mean {std[v].mean():.4f}, p99 {np.percentile(std[v], 99):.4f})", flush=True)


if __name__ == "__main__":
    main()
