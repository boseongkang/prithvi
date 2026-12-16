"""
Mixed training for the Utah transfer experiment: identical to train_dino_wgf_v8.py
(model, losses, sampler, augmentation, schedule, early stopping, threshold on val)
except for the data and the device handling.

  train = Garlock patches_wgf_v5/train.npz + Utah patches_utahB/train.npz
  val   = Garlock val.npz + Utah val.npz   (model selection and threshold)
  test  = Garlock test.npz only           (same test as v8, comparable)
Utah held out test = pilot_c full map, run afterwards with predict_region_v8.py
and eval_utah.py using the threshold printed here.

Device: cuda > mps > cpu. bfloat16 autocast only on cuda; fp32 elsewhere.
First run convert_patches.py (memory mapped .npy, needed on an 8.6 GB MacBook).
Run from ~/Desktop/phrithvi/utah:
    python train_dino_mix.py > train_mix.log 2>&1 &
Out: outputs_mix_v8/best.pth, outputs_mix_v8/test_results.json
"""

import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler, ConcatDataset
from transformers import Dinov2Model, AutoModel

# ----------------------------- config ---------------------------------
import os
# experiment switches (environment variables), defaults reproduce the mix run
GARLOCK_DIR = Path(os.environ.get("GARLOCK_DIR", "../patches_wgf_v5"))
UTAH_DIR = Path(os.environ.get("UTAH_DIR", "patches_utahB"))
OUT_DIR = Path(os.environ.get("OUT_DIR", "outputs_exp"))
USE_UTAH = os.environ.get("USE_UTAH", "1") == "1"   # 0 = Garlock only (v8 setting)
VAL_SET = os.environ.get("VAL", "all")              # kept for compatibility; selection is set by SELECT
# --- new switches (literature recipes, all default to the old behaviour except SELECT) ---
SAMPLER = os.environ.get("SAMPLER", "pool")         # pool = one weighted sampler over both regions; quota = fixed share per batch
QUOTA_G = float(os.environ.get("QUOTA_G", "0.5"))   # Garlock share of each batch when SAMPLER=quota (MSeg, DomainBed, Kalb 2022)
SELECT = os.environ.get("SELECT", "garlock")        # checkpoint chosen on: garlock | hmean | pooled | utah (threshold always on Garlock val)
INIT = os.environ.get("INIT", "")                   # warm start from a checkpoint (trainable parts only)
INIT_PARTS = os.environ.get("INIT_PARTS", "")       # comma list of top level module prefixes to warm start, e.g. encoder (B4r: pretrained
                                                     # trunk, fresh decoder and heads; Liu et al. IGARSS 2024: label noise settles in the decoder); "" = all
TEACHER = os.environ.get("TEACHER", "")             # frozen teacher for logit distillation on Garlock patches only
KD_ALPHA = float(os.environ.get("KD_ALPHA", "0"))   # 0 = off; DER++ used 0.5
TOPO = os.environ.get("TOPO", "cldice")             # cldice | skelrecall (Skeleton Recall, ECCV 2024) | tolerant (soft buffered F1 at TOL_PX)
TOPO_W = float(os.environ.get("TOPO_W", "0.5"))
BANDS = os.environ.get("BANDS", "0") == "1"           # class dependent ignore bands around labels (label relaxation)
BAND_CERT = int(os.environ.get("BAND_CERT", "10"))     # px around certain / Well (5 m, label error 2 to 5 m)
BAND_APPR = int(os.environ.get("BAND_APPR", "34"))     # px around approximate / Moderately (17 m, label error 15 to 17 m)
# PU learning: unlabeled pixels are "unknown", not "background" (fault inventories are incomplete)
STEPS = int(os.environ.get("STEPS", "0"))             # 0 = one pass over the train set per epoch; >0 caps batches per epoch
AUG_ASPECT = os.environ.get("AUG_ASPECT", "0") == "1"  # 1 = flips / rot90 also transform the aspect sin, cos channels (train aug and TTA)
GRAD = os.environ.get("GRAD", "0") == "1"              # 1 = channels 2, 3 become slope weighted aspect (gradient vector), see grad_input
# DROP_HS=1 (B5', 2026-10-19): the hillshade channel is replaced by the constant 0.5 in every training and validation
# item (predict_region_v8.py does the same at inference from the saved config). Track A found the hillshade reading
# tied to the 315 degree lighting (completeness fell up to 42 points when the hillshade was recomputed at another
# azimuth, while lighting parallel to the strike cost nothing), and a hillshade is a fixed function of the slope and
# aspect channels, so the model loses no information, only the lighting specific shortcut.
DROP_HS = os.environ.get("DROP_HS", "0") == "1"
# COARSE: a third patch folder with coarse labels (California CGS, about 10 m precise, GT in the appr mask), used
# without copying it (memory mapped, optional index exclusion and random subset). B3 (2026-10-15):
#   COARSE_MODE=pooled  coarse patches join the one weighted sampler like any other patch (the ca4k recipe)
#   COARSE_MODE=quota   every batch holds round(QUOTA_C * BATCH_SIZE) coarse rows (Luo and Yang 2020: fixed share),
#                       the rest comes from the precise pool (Garlock + Utah) exactly as without coarse data
#   N_HEADS=2           coarse rows train a second head on the shared trunk; precise rows and all evaluation use head 0
COARSE_DIR = os.environ.get("COARSE_DIR", "")
COARSE_EXCLUDE = os.environ.get("COARSE_EXCLUDE", "")      # .npy of train indices to leave out (e.g. the central Garlock test block)
COARSE_MAX = int(os.environ.get("COARSE_MAX", "0"))        # random subset size after exclusion (0 = all), rng seed 0
COARSE_MODE = os.environ.get("COARSE_MODE", "pooled")
QUOTA_C = float(os.environ.get("QUOTA_C", "0.5"))
N_HEADS = int(os.environ.get("N_HEADS", "1"))
# ALIGN: latent shift for coarse labels (California CGS patches, marked by <UTAH_DIR>/train_src.npy == 1).
# Translational noise model of Mnih and Hinton (ICML 2012, TABN): the true trace is the label moved by an unknown
# offset. E step per patch, no gradient: offset inside +-ALIGN_R px that puts the most predicted probability on the
# moved label line (FFT cross correlation). M step: normal loss on the moved label. Patches where the model does not
# see the trace (mean probability on the best moved line < ALIGN_GATE) get an unknown band instead: +-ALIGN_R px around
# the label is left out of every loss term, background beyond it stays negative (Wu et al. 2019 OSM centerlines).
# During the first ALIGN_WARM epochs every California patch uses the unknown band.
ALIGN = os.environ.get("ALIGN", "0") == "1"
ALIGN_R = int(os.environ.get("ALIGN_R", "30"))         # px, 15 m (CGS label offset median 8.5 m)
ALIGN_GATE = float(os.environ.get("ALIGN_GATE", "0.1"))   # mean probability on the moved label line
ALIGN_WARM = int(os.environ.get("ALIGN_WARM", "3"))
ALIGN_PRIOR = float(os.environ.get("ALIGN_PRIOR", "0.02"))  # score penalty per R of shift: prefers small shifts (Mnih p(t=0)),
                                                             # breaks ties for shifts along a straight trace (not identifiable)
PU = os.environ.get("PU", "off")                       # off | nnpu (Kiryo et al. NeurIPS 2017) | drop (ignore most confident unlabeled pixels)
PU_MULT = float(os.environ.get("PU_MULT", "1.5"))      # nnpu: class prior = PU_MULT x labeled positive fraction (assumption: 1/3 of fault pixels unmapped)
PU_DROP = float(os.environ.get("PU_DROP", "0.005"))    # drop: share of far unlabeled pixels left out of the loss each batch
PU_WARM = int(os.environ.get("PU_WARM", "5"))          # drop: epochs of normal training before dropping starts

BACKBONE = os.environ.get("BACKBONE", "facebook/dinov2-base")   # facebook/dinov2-with-registers-base for registers
VIT_SIZE = int(os.environ.get("VIT_SIZE", "252"))   # 252 for 256 px patches (7.1 m/token), 504 for 512 px
N_LAST_LAYERS = 4
DINO_PROJ = 128               # channels kept from the backbone before upsample
STEM_CH = 32                  # channels in the full-res detail branch

BATCH_SIZE = int(os.environ.get("BATCH_SIZE", "32"))
MAX_EPOCHS = int(os.environ.get("MAX_EPOCHS", "150"))
PATIENCE = int(os.environ.get("PATIENCE", "30"))
WEIGHT_DECAY = 1e-4

APPROX_W = 0.6
SOFT_SIGMA = 3
POS_WEIGHT = 10.0
TVERSKY_ALPHA = 0.3
TVERSKY_BETA = 0.7
CLDICE_W = 0.5
CLDICE_ITER = 6

FAULT_OVERSAMPLE = 15.0
TOL_PX = 3
THRESH_SWEEP = np.arange(float(os.environ.get("THRESH_MIN", "0.05")), float(os.environ.get("THRESH_MAX", "0.77")), 0.02)   # final thresholds (ca4k hit the 0.75 cap)
# VAL_T: threshold used for the per epoch validation bF1 that drives checkpoint selection.
#   fixed = 0.5 (all runs before 2026-10-10). best = best threshold per region each epoch (step 0.04, 0.05 to 0.93):
#   adding California positives inflates probabilities, and at a fixed 0.5 the selection then favors early epochs.
VAL_T = os.environ.get("VAL_T", "fixed")
VAL_SWEEP = np.arange(0.05, 0.95, 0.04)
SEED = int(os.environ.get("SEED", "42"))
NUM_WORKERS = int(os.environ.get("NUM_WORKERS", "0"))   # the GB10 deadlock with workers was most likely the torch conv2d (soft
                                                         # targets) running inside forked workers; since 2026-10-10 __getitem__ is numpy
                                                         # only and the Gaussian blur runs on the GPU, so NUM_WORKERS=6 is expected to work
# ---- B0+ backbone comparison (2026-10-10) ----
ARCH = os.environ.get("ARCH", "dino")                   # dino (frozen DINOv2 + detail branch) | unet_r34 (unet_models.py)
UNET_PRETRAINED = os.environ.get("UNET_PRETRAINED", "1") == "1"   # unet_r34: ImageNet (microsoft/resnet-34) or random init
ENC_LR_MULT = float(os.environ.get("ENC_LR_MULT", "1.0"))          # unet_r34: LR multiplier of the encoder (fine tuning: 0.3)
FIXED_EPOCHS = int(os.environ.get("FIXED_EPOCHS", "0"))            # >0: fixed length run, no early stopping, per step warmup + cosine to 0
WARMUP_STEPS = int(os.environ.get("WARMUP_STEPS", "600"))          # linear LR warmup (steps) when FIXED_EPOCHS > 0
EMA_DECAY = float(os.environ.get("EMA_DECAY", "0"))                # >0: validate and save an EMA of the weights (decay per step)
LR = float(os.environ.get("LR", "1e-3"))
# SEL_TOL_PX: buffer radius (px) of the per epoch validation bF1 used for checkpoint selection. Default 3 px = 1.5 m
# (all runs before 2026-10-10). The label noise ceiling on Utah C (label_ceiling.py, 2026-10-10) is 27% at 1.5 m
# but 61% at 5 m, so selection at 10 px = 5 m measures the model more than the labels. Test metrics keep TOL_PX.
SEL_TOL_PX = int(os.environ.get("SEL_TOL_PX", "3"))
# VAL_METRIC: bf1 = buffered F1 at a swept threshold (before 2026-10-11). area = the test metric on val: threshold set so
# that VAL_AREA % of val pixels are predicted, score = share of label pixels with a prediction within SEL_TOL_PX
# (area matched recall). No threshold range to hit (b0unet_s42 hit the 0.05 floor and stopped improving at ep 2).
VAL_METRIC = os.environ.get("VAL_METRIC", "bf1")
VAL_AREA = float(os.environ.get("VAL_AREA", "2.0"))
SNAP_EVERY = int(os.environ.get("SNAP_EVERY", "0"))     # >0: also save the eval weights every N epochs (snap_epNN.pth)
if FIXED_EPOCHS > 0:
    MAX_EPOCHS, PATIENCE = FIXED_EPOCHS, 10 ** 9
# ----------------------------------------------------------------------

torch.manual_seed(SEED)
np.random.seed(SEED)
if torch.cuda.is_available():
    device = torch.device("cuda")
elif torch.backends.mps.is_available():
    device = torch.device("mps")
else:
    device = torch.device("cpu")
USE_AMP = device.type == "cuda"
if device.type != "cuda":
    NUM_WORKERS = 0
PIN = device.type == "cuda"
torch.backends.cudnn.benchmark = True

IMNET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMNET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


# ------------------ aspect channels under flips and rotations ------------------
# channels: 0 hillshade, 1 slope, 2 aspect_sin (east component of the downslope direction),
# 3 aspect_cos (north component), 4 roughness. Stored normalized to [0, 1] with lo ~ -1, hi ~ 1,
# so signed value v = 2 n - 1. Left-right flip: s -> -s. Up-down flip: c -> -c.
# rot90 counterclockwise (numpy / torch k = 1): (s, c) -> (-c, s). slope, roughness: unchanged.
# hillshade is left as is: a flipped or rotated hillshade equals the rotated terrain lit from the
# rotated azimuth, which is consistent with the transformed aspect (8 light directions in training).
def aspect_np(img, lr, ud, k):
    """img (5, H, W) already flipped / rotated; applies the matching vector transform in place."""
    s, c = 2 * img[2] - 1, 2 * img[3] - 1
    if lr:
        s = -s
    if ud:
        c = -c
    for _ in range(k % 4):
        s, c = -c, s
    img[2], img[3] = (s + 1) / 2, (c + 1) / 2
    return img


def aspect_torch(x, k, fl):
    """x (B, 5, H, W) after torch.rot90(k, dims=(2, 3)) then flip(dims=(3,)) when fl: same order for the vectors."""
    s, c = 2 * x[:, 2] - 1, 2 * x[:, 3] - 1
    for _ in range(k % 4):
        s, c = -c, s
    if fl:
        s = -s
    x = x.clone()
    x[:, 2], x[:, 3] = (s + 1) / 2, (c + 1) / 2
    return x


def grad_input(x):
    """x (B, 5, H, W) normalized. Replaces aspect sin, cos by g * (sin, cos), g = normalized slope (channel 1),
    i.e. the downslope gradient vector. Goes to 0 on flat ground where aspect is noise. Linear in (s, c), so the
    flip / rot90 vector transforms of aspect_np and aspect_torch stay valid, applied before or after this."""
    g = x[:, 1:2]
    v = (g * (2 * x[:, 2:4] - 1) + 1) / 2
    return torch.cat([x[:, :2], v, x[:, 4:]], dim=1)


# ------------------ labels / dataset (identical to v5/v7) --------------
def gaussian_kernel2d(sigma):
    r = int(4 * sigma)
    x = torch.arange(-r, r + 1, dtype=torch.float32)
    g = torch.exp(-(x ** 2) / (2 * sigma ** 2))
    k = torch.outer(g, g)
    return (k / k.max()).unsqueeze(0).unsqueeze(0), r


def soft_targets(cert, appr, sigma=SOFT_SIGMA, approx_w=APPROX_W):
    k, r = gaussian_kernel2d(sigma)
    base = torch.from_numpy(
        np.clip(cert.astype(np.float32) + approx_w * appr.astype(np.float32), 0, 1)
    ).unsqueeze(1)
    out = torch.zeros_like(base)
    for i in range(0, base.shape[0], 64):
        out[i:i + 64] = F.conv2d(base[i:i + 64], k, padding=r).clamp(0, 1)
    return out.squeeze(1).numpy().astype(np.float32)


def dilate_binary(t, r):
    if r <= 0:
        return t
    return F.max_pool2d(t.unsqueeze(1), 2 * r + 1, stride=1, padding=r).squeeze(1)


def has_fault_flags(cert, appr, chunk=256):
    """patch has any certain or approximate label pixel (what hard.sum() > 0 gave before); the memory mapped arrays
    are streamed once in chunks of 256 patches (64 MB per array at 512 px), so nothing stays in RAM."""
    out = np.zeros(len(cert), dtype=bool)
    for i in range(0, len(cert), chunk):
        c = np.asarray(cert[i:i + chunk]); a = np.asarray(appr[i:i + chunk])
        out[i:i + chunk] = c.reshape(len(c), -1).any(1) | a.reshape(len(a), -1).any(1)
    return out


class FaultPatchDataset(Dataset):
    """Memory mapped version (MacBook RAM). Reads <dir>/<split>_{images,cert,appr}.npy
    written by convert_patches.py. Soft targets are computed per item with the same
    Gaussian kernel as soft_targets(); identical values, computed lazily."""

    def __init__(self, data_dir, split, augment=False):
        self.images = np.load(Path(data_dir) / f"{split}_images.npy", mmap_mode="r")
        # labels are memory mapped as well (2026-10-16): held in RAM, cert + appr + hard of the 42,888 patch CGS pool
        # were about 34 GB in the main process, and on the GB10 the GPU shares that memory (b3mix_s42 stalled at
        # 0 % GPU with 110 of 121 GB used). The per patch masks are read from the page cache in item() instead.
        self.cert = np.load(Path(data_dir) / f"{split}_cert.npy", mmap_mode="r")
        self.appr = np.load(Path(data_dir) / f"{split}_appr.npy", mmap_mode="r")
        assert len(self.cert) == len(self.appr) == len(self.images), f"{data_dir} {split}: array lengths differ"
        inf_path = Path(data_dir) / f"{split}_inf.npy"
        self.inf = np.load(inf_path, mmap_mode="r") if inf_path.exists() else None   # Inferred traces, ignore band only
        t0 = time.time()
        self.has_fault = has_fault_flags(self.cert, self.appr)
        if len(self.cert) > 5000:
            print(f"{data_dir} {split}: has_fault of {len(self.cert)} patches streamed in {time.time() - t0:.0f}s", flush=True)
        src_path = Path(data_dir) / f"{split}_src.npy"
        self.src = np.load(src_path) if src_path.exists() else None   # 0 = precise labels, 1 = coarse (California CGS)
        self.augment = augment
        self.k, self.r = gaussian_kernel2d(SOFT_SIGMA)

    def soft(self, i):
        base = torch.from_numpy(np.clip(self.cert[i].astype(np.float32)
                                        + APPROX_W * self.appr[i].astype(np.float32), 0, 1))
        out = F.conv2d(base[None, None], self.k, padding=self.r).clamp(0, 1)
        return out[0, 0].numpy()

    def __len__(self):
        return len(self.images)

    def __getitem__(self, i):
        return self.item(i)[:3]

    def item(self, i):
        img = np.array(self.images[i], dtype=np.float32)
        # unblurred target; the Gaussian blur (soft()) is applied on the GPU per batch (blur_targets), which keeps
        # torch ops out of DataLoader workers. The kernel is symmetric, so blur and flips / rot90 commute.
        c = np.array(self.cert[i]); a = np.array(self.appr[i])      # one 256 KB read each from the memory maps
        sft = np.clip(c.astype(np.float32) + APPROX_W * a.astype(np.float32), 0, 1)
        hrd = ((c | a) > 0).astype(np.uint8)
        cls = (c > 0).astype(np.uint8) + 2 * ((a > 0) & (c == 0)).astype(np.uint8)
        if self.inf is not None:
            cls = np.where((cls == 0) & (np.array(self.inf[i]) > 0), 3, cls).astype(np.uint8)
        if self.augment:
            lr = np.random.rand() < 0.5
            if lr:
                img = img[:, :, ::-1]; sft = sft[:, ::-1]; hrd = hrd[:, ::-1]; cls = cls[:, ::-1]
            ud = np.random.rand() < 0.5
            if ud:
                img = img[:, ::-1, :]; sft = sft[::-1, :]; hrd = hrd[::-1, :]; cls = cls[::-1, :]
            k = np.random.randint(4)
            if k:
                img = np.rot90(img, k, axes=(1, 2))
                sft = np.rot90(sft, k); hrd = np.rot90(hrd, k); cls = np.rot90(cls, k)
            img = np.ascontiguousarray(img)
            if AUG_ASPECT and (lr or ud or k):
                img = aspect_np(img, lr, ud, k)
            sft = np.ascontiguousarray(sft); hrd = np.ascontiguousarray(hrd); cls = np.ascontiguousarray(cls)
            if np.random.rand() < 0.5:
                gamma = np.random.uniform(0.8, 1.2)
                bright = np.random.uniform(0.9, 1.1)
                img[0] = np.clip(img[0] ** gamma * bright, 0.0, 1.0)
            if np.random.rand() < 0.5:
                img = np.clip(
                    img + np.random.normal(0, 0.01, img.shape).astype(np.float32),
                    0, 1)
        if DROP_HS:
            img[0] = 0.5
        return (torch.from_numpy(img.astype(np.float32)),
                torch.from_numpy(sft.astype(np.float32)),
                torch.from_numpy(hrd.astype(np.int64)),
                torch.from_numpy(np.ascontiguousarray(cls).astype(np.int64)))


def worker_init(wid):
    """numpy RNG differs per worker and per epoch (torch.initial_seed is set by the DataLoader); one thread per worker."""
    torch.set_num_threads(1)
    np.random.seed((torch.initial_seed() + wid) % (2 ** 32))


class EMA:
    """exponential moving average of the trainable weights (buffers copied); validated and saved instead of the live model."""
    def __init__(self, model, decay):
        import copy
        self.model = copy.deepcopy(model).eval()
        for p in self.model.parameters():
            p.requires_grad = False
        self.decay, self.n = decay, 0

    @torch.no_grad()
    def update(self, model):
        self.n += 1
        d = min(self.decay, (1 + self.n) / (10 + self.n))
        for pe, p in zip(self.model.parameters(), model.parameters()):
            if p.requires_grad:
                pe.mul_(d).add_(p.detach(), alpha=1 - d)
        for be, b in zip(self.model.buffers(), model.buffers()):
            be.copy_(b)


# ------------------------------- losses --------------------------------
class TverskyLoss(nn.Module):
    def __init__(self, alpha, beta, smooth=1.0):
        super().__init__()
        self.alpha, self.beta, self.smooth = alpha, beta, smooth

    def forward(self, probs, target):
        tp = (probs * target).sum()
        fp = (probs * (1 - target)).sum()
        fn = ((1 - probs) * target).sum()
        ti = (tp + self.smooth) / (tp + self.alpha * fp + self.beta * fn + self.smooth)
        return 1.0 - ti


def soft_erode(x):
    return -F.max_pool2d(-x, 3, stride=1, padding=1)


def soft_dilate(x):
    return F.max_pool2d(x, 3, stride=1, padding=1)


def soft_skel(x, iters):
    x1 = soft_dilate(soft_erode(x))
    skel = F.relu(x - x1)
    for _ in range(iters):
        x = soft_erode(x)
        x1 = soft_dilate(soft_erode(x))
        skel = skel + F.relu(F.relu(x - x1) - skel * F.relu(x - x1))
    return skel


class SoftClDice(nn.Module):
    def __init__(self, iters=CLDICE_ITER, smooth=1.0):
        super().__init__()
        self.iters, self.smooth = iters, smooth

    def forward(self, probs, hard_gt):
        p = probs.unsqueeze(1); g = hard_gt.unsqueeze(1)
        sp = soft_skel(p, self.iters); sg = soft_skel(g, self.iters)
        tprec = ((sp * g).sum() + self.smooth) / (sp.sum() + self.smooth)
        tsens = ((sg * p).sum() + self.smooth) / (sg.sum() + self.smooth)
        return 1.0 - 2.0 * tprec * tsens / (tprec + tsens)


# ------------------------------- model ---------------------------------
class DinoFaultNetV8(nn.Module):
    def __init__(self):
        super().__init__()
        self.adapter = nn.Conv2d(5, 3, 1, bias=True)
        with torch.no_grad():
            self.adapter.weight.zero_()
            self.adapter.weight[:, 0, 0, 0] = 1.0
            self.adapter.weight += 0.01 * torch.randn_like(self.adapter.weight)
            self.adapter.bias.zero_()

        self.backbone = AutoModel.from_pretrained(BACKBONE)
        self.n_skip = 1 + int(getattr(self.backbone.config, "num_register_tokens", 0) or 0)  # CLS (+ registers)
        for p in self.backbone.parameters():
            p.requires_grad = False
        self.backbone.eval()
        hid = self.backbone.config.hidden_size

        # squeeze the 4x768 token stack before paying for a full-res upsample
        self.proj = nn.Sequential(
            nn.Conv2d(hid * N_LAST_LAYERS, DINO_PROJ, 1), nn.GELU(),
            nn.Conv2d(DINO_PROJ, DINO_PROJ, 3, padding=1), nn.GELU(),
        )
        # the new bit: sees the raw DEM channels at the full 0.5 m grid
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

    def train(self, mode=True):
        super().train(mode)
        self.backbone.eval()      # frozen stays frozen, BN/dropout off
        return self

    def forward(self, x):                       # x: (B,5,256,256) in [0,1]
        if GRAD:
            x = grad_input(x)
        B, _, H, W = x.shape
        x3 = (self.adapter(x) - self.mean) / self.std
        x3 = F.interpolate(x3, size=(VIT_SIZE, VIT_SIZE),
                           mode="bilinear", align_corners=False)
        out = self.backbone(pixel_values=x3, output_hidden_states=True)
        g = VIT_SIZE // 14
        feats = [hs[:, self.n_skip:, :].transpose(1, 2).reshape(B, -1, g, g)
                 for hs in out.hidden_states[-N_LAST_LAYERS:]]
        f = self.proj(torch.cat(feats, dim=1))          # (B,128,18,18)
        f = F.interpolate(f, size=(H, W), mode="bilinear",
                          align_corners=False)          # (B,128,256,256)
        d = self.stem(x)                                # (B,32,256,256)
        return self.head(torch.cat([f, d], dim=1)).squeeze(1)


# ------------------------- eval (identical to v7) ----------------------
DIHEDRAL = [(k, f) for k in range(4) for f in (False, True)]


@torch.no_grad()
def collect_probs(model, loader, tta=False):
    model.eval()
    probs_all, tgt_all = [], []
    for x, _, hrd in loader:
        x = x.to(device, non_blocking=True)
        if not tta:
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=USE_AMP):
                p = torch.sigmoid(model(x).float())
        else:
            acc = torch.zeros(x.shape[0], x.shape[2], x.shape[3], device=device)
            for k, fl in DIHEDRAL:
                xt = torch.rot90(x, k, dims=(2, 3))
                if fl:
                    xt = torch.flip(xt, dims=(3,))
                if AUG_ASPECT and (k or fl):
                    xt = aspect_torch(xt, k, fl)
                with torch.autocast(device_type=device.type,
                                    dtype=torch.bfloat16, enabled=USE_AMP):
                    pt = torch.sigmoid(model(xt).float())
                if fl:
                    pt = torch.flip(pt, dims=(2,))
                acc += torch.rot90(pt, -k, dims=(1, 2))
            p = acc / len(DIHEDRAL)
        probs_all.append(p.cpu())
        tgt_all.append(hrd)
    return torch.cat(probs_all), torch.cat(tgt_all)


def strict_metrics(probs, gt, thresh, alpha=TVERSKY_ALPHA, beta=TVERSKY_BETA):
    pred = (probs > thresh).float(); t = gt.float(); eps = 1e-8
    tp = (pred * t).sum().item(); fp = (pred * (1 - t)).sum().item()
    fn = ((1 - pred) * t).sum().item()
    iou = tp / (tp + fp + fn + eps)
    prec = tp / (tp + fp + eps); rec = tp / (tp + fn + eps)
    f1 = 2 * prec * rec / (prec + rec + eps)
    ti = tp / (tp + alpha * fp + beta * fn + eps)
    return {"iou": iou, "f1": f1, "precision": prec, "recall": rec, "tversky": ti}


def buffered_metrics(probs, gt, thresh, r=TOL_PX):
    pred = (probs > thresh).float(); t = gt.float(); eps = 1e-8
    gt_d = dilate_binary(t, r); pred_d = dilate_binary(pred, r)
    prec = (pred * gt_d).sum().item() / (pred.sum().item() + eps)
    rec = (t * pred_d).sum().item() / (t.sum().item() + eps)
    f1 = 2 * prec * rec / (prec + rec + eps)
    return {"b_precision": prec, "b_recall": rec, "b_f1": f1}


def recall_by_class(probs, ds, thresh, r=TOL_PX):
    """certain vs approximate recall, the split that v7 showed matters."""
    d = {"mask_certain": ds.cert, "mask_approx": ds.appr}
    out = {}
    pred_d = dilate_binary((probs > thresh).float(), r) > 0
    for name, key in [("certain", "mask_certain"), ("approximate", "mask_approx")]:
        m = torch.from_numpy(d[key].astype(bool))
        if m.sum() == 0:
            continue
        out[name] = float((m & pred_d).sum().item() / m.sum().item())
    return out


# -------------------------------- main ----------------------------------
class DomainDS(Dataset):
    """Adds a region id (0 Garlock, 1 Utah, 2 coarse label source such as California CGS) to each training item."""

    def __init__(self, ds, dom):
        self.ds, self.dom = ds, dom

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, i):
        x, s, h, c = self.ds.item(i)
        d = 2 if (self.ds.src is not None and self.ds.src[i] > 0) else self.dom
        return x, s, h, c, d


class SubsetDS:
    """View of a FaultPatchDataset restricted to sorted indices (no copy of the memory mapped images)."""

    def __init__(self, ds, idx):
        self.ds, self.idx = ds, np.asarray(idx)
        self.has_fault = ds.has_fault[self.idx]
        self.src = None
        self.images = ds.images

    def __len__(self):
        return len(self.idx)

    def item(self, i):
        return self.ds.item(int(self.idx[i]))

    def __getitem__(self, i):
        return self.item(i)[:3]


def skeleton_recall_loss(probs, hard_gt):
    """Skeleton Recall: recall of the label skeleton widened to a thin tube.
    GT skeleton from the same soft_skel used by clDice (exact on binary masks),
    widened by a 3x3 max pool; no gradient through the target."""
    with torch.no_grad():
        tube = F.max_pool2d(soft_skel(hard_gt.unsqueeze(1), CLDICE_ITER), 3, 1, 1).squeeze(1)
        tube = (tube > 0.5).float()
    return 1.0 - ((probs * tube).sum() + 1.0) / (tube.sum() + 1.0)


def ignore_mask(cls):
    """1 inside the class dependent ignore band, 0 elsewhere; label cores stay trainable."""
    c = cls.unsqueeze(1).float()
    cert, appr, inf = (c == 1).float(), (c == 2).float(), (c == 3).float()
    band = torch.maximum(F.max_pool2d(cert, 2 * BAND_CERT + 1, 1, BAND_CERT),
                         F.max_pool2d(appr, 2 * BAND_APPR + 1, 1, BAND_APPR))
    band = torch.maximum(band, inf)
    core = torch.maximum(cert, appr)
    return (band * (1 - core)).squeeze(1)


def tolerant_f1_loss(probs, hard_gt, valid, r=TOL_PX):
    """Differentiable version of the evaluation metric: soft buffered precision and recall
    with the same square dilation (r px) as buffered_metrics."""
    with torch.no_grad():
        skel = (soft_skel(hard_gt.unsqueeze(1), CLDICE_ITER) > 0.5).float().squeeze(1)
        gt_d = F.max_pool2d(hard_gt.unsqueeze(1), 2 * r + 1, 1, r).squeeze(1)
    p = probs * valid
    p_d = F.max_pool2d(p.unsqueeze(1), 2 * r + 1, 1, r).squeeze(1)
    prec = ((p * gt_d).sum() + 1.0) / (p.sum() + 1.0)
    rec = ((skel * p_d).sum() + 1.0) / (skel.sum() + 1.0)
    return 1.0 - 2 * prec * rec / (prec + rec + 1e-8)


def nnpu_loss(logits, hard_gt, valid, mult=PU_MULT, pos_w=POS_WEIGHT):
    """Non negative PU risk (Kiryo et al. 2017) with logistic loss, per pixel.
    P = labeled fault pixels, U = all valid pixels (case control setting).
    risk = w * pi * R_P(+) + max(0, R_U(-) - pi * R_P(-)); pi = mult x labeled fraction of the batch.
    w = pos_weight keeps the same class rebalancing as the BCE it replaces."""
    P = hard_gt * valid
    n_p, n_u = P.sum(), valid.sum().clamp(min=1.0)
    if n_p < 1:
        return (F.softplus(logits) * valid).sum() / n_u
    pi = (mult * n_p / n_u).clamp(max=0.5)
    rp_plus = (F.softplus(-logits) * P).sum() / n_p
    rp_minus = (F.softplus(logits) * P).sum() / n_p
    ru_minus = (F.softplus(logits) * valid).sum() / n_u
    return pos_w * pi * rp_plus + torch.clamp(ru_minus - pi * rp_minus, min=0.0)


@torch.no_grad()
def shift2d(t, dy, dx):
    """t (H, W) moved by (dy, dx) px with zero fill: out[y, x] = t[y - dy, x - dx]."""
    H, W = t.shape
    out = torch.zeros_like(t)
    ys, yd = (slice(0, H - dy), slice(dy, H)) if dy >= 0 else (slice(-dy, H), slice(0, H + dy))
    xs, xd = (slice(0, W - dx), slice(dx, W)) if dx >= 0 else (slice(-dx, W), slice(0, W + dx))
    out[yd, xd] = t[ys, xs]
    return out


@torch.no_grad()
def align_coarse(probs, hrd, sft, valid, rows, epoch, R=ALIGN_R, gate=ALIGN_GATE):
    """Latent shift E step for the coarse label rows (see ALIGN). Edits hrd, sft, valid in place.
    Returns (n aligned, n unknown band, sum of |shift| in px over aligned rows)."""
    n_al, n_band, mag = 0, 0, 0.0
    idx = torch.nonzero(rows).flatten().tolist()
    if not idx:
        return n_al, n_band, mag
    H, W = hrd.shape[1:]
    lab = hrd[idx].float()
    has = lab.flatten(1).sum(1) > 0
    # scoring kernel: the Gaussian target (about +-3 sigma buffer) instead of the 1 px line, i.e. mean probability inside
    # a tolerance buffer (Jiang et al. 2021 ACM TIST, polyline labels on DEM)
    ker = sft[idx].float()
    best = [None] * len(idx)
    if epoch > ALIGN_WARM and bool(has.any()):
        P = F.pad(probs[idx].float(), (R, R, R, R)); L = F.pad(ker, (R, R, R, R))
        # c[d] = sum_x L(x) P(x + d): label at x lines up with prediction at x + d
        c = torch.fft.irfft2(torch.conj(torch.fft.rfft2(L)) * torch.fft.rfft2(P), s=P.shape[-2:])
        c = torch.roll(c, shifts=(R, R), dims=(1, 2))[:, :2 * R + 1, :2 * R + 1]
        c = c / ker.flatten(1).sum(1).clamp(min=1e-6)[:, None, None]
        d = torch.arange(-R, R + 1, device=c.device, dtype=c.dtype)
        dist = torch.sqrt(d[:, None] ** 2 + d[None, :] ** 2) / R
        v, a = (c - ALIGN_PRIOR * dist).flatten(1).max(1)
        v = c.flatten(1).gather(1, a[:, None]).squeeze(1)       # gate on the raw mean probability
        for j in range(len(idx)):
            if bool(has[j]) and float(v[j]) >= gate:
                best[j] = (int(a[j]) // (2 * R + 1) - R, int(a[j]) % (2 * R + 1) - R)
    for j, i in enumerate(idx):
        if not bool(has[j]):
            continue
        if best[j] is None:
            band = F.max_pool2d(lab[j][None, None], 2 * R + 1, 1, R)[0, 0]
            valid[i] = valid[i] * (1 - band)
            hrd[i] = hrd[i] * (1 - band); sft[i] = sft[i] * (1 - band)
            n_band += 1
        else:
            dy, dx = best[j]
            hrd[i] = shift2d(hrd[i], dy, dx); sft[i] = shift2d(sft[i], dy, dx)
            n_al += 1; mag += (dy * dy + dx * dx) ** 0.5
    return n_al, n_band, mag


def pu_drop_mask(probs, soft_gt, valid, frac=PU_DROP):
    """1 where an unlabeled pixel far from any label is among the most confident predictions
    of the batch (top frac, and above 0.5): these may be unmapped faults, so they are not
    pushed toward background. Labeled pixels and their Gaussian halo are never dropped."""
    far = (soft_gt < 0.01) & (valid > 0)
    n = int(frac * far.sum().item())
    if n < 1:
        return torch.zeros_like(probs)
    p = probs[far]
    thr = torch.topk(p, n, sorted=False).values.min()
    return (far & (probs >= thr) & (probs > 0.5)).float()


def load_trainable(model, path, parts=""):
    """Load only non backbone weights (the frozen DINOv2 is identical and its key names
    changed between transformers versions). parts: comma list of top level prefixes to load (e.g. "encoder");
    the other modules keep their fresh initialization. Returns the number of tensors loaded."""
    sd = torch.load(path, map_location="cpu")
    sd = {k: v for k, v in sd.items() if not k.startswith("backbone.")}
    pref = tuple(q.strip() + "." for q in parts.split(",") if q.strip())
    if pref:
        sd = {k: v for k, v in sd.items() if k.startswith(pref)}
        assert sd, f"{path}: no tensors start with {pref}"
    miss, unexp = model.load_state_dict(sd, strict=False)
    bad = [k for k in miss if not k.startswith("backbone.") and (not pref or k.startswith(pref))]
    assert not bad and not unexp, f"checkpoint mismatch: missing {bad[:5]} unexpected {unexp[:5]}"
    return len(sd)


@torch.no_grad()
def area_matched_recall(probs, gt, area_pct, r, chunk=128, n_sample=2_000_000, seed=0):
    """Threshold at the (100 - area_pct) percentile of all val pixels (random sample), then the share of label pixels
    with a predicted pixel within r px, and the share of predicted pixels within r px of a label (precision)."""
    dev = device
    flat = probs.reshape(-1)
    gen = torch.Generator().manual_seed(seed)
    idx = torch.randint(0, flat.numel(), (min(n_sample, flat.numel()),), generator=gen)
    thr = float(torch.quantile(flat[idx].float(), 1 - area_pct / 100.0))
    tp_r = torch.zeros((), dtype=torch.float64, device=dev); n_t = torch.zeros_like(tp_r)
    tp_p = torch.zeros_like(tp_r); n_p = torch.zeros_like(tp_r)
    for i in range(0, probs.shape[0], chunk):
        p = probs[i:i + chunk].to(dev, non_blocking=True).float()
        g = gt[i:i + chunk].to(dev, non_blocking=True).float()
        pr = (p > thr).float()
        pr_d = F.max_pool2d(pr.unsqueeze(1), 2 * r + 1, 1, r).squeeze(1) if r > 0 else pr
        g_d = F.max_pool2d(g.unsqueeze(1), 2 * r + 1, 1, r).squeeze(1) if r > 0 else g
        tp_r += (g * pr_d).sum(dtype=torch.float64); n_t += g.sum(dtype=torch.float64)
        tp_p += (pr * g_d).sum(dtype=torch.float64); n_p += pr.sum(dtype=torch.float64)
    rec = float(tp_r / (n_t + 1e-8)); prec = float(tp_p / (n_p + 1e-8))
    return thr, {"b_precision": prec, "b_recall": rec, "b_f1": rec}       # b_f1 slot carries the selection score


@torch.no_grad()
def sweep_buffered_f1(probs, gt, sweep, r, chunk=128):
    """Same numbers as buffered_metrics(probs, gt, t, r) for every t in sweep, but on the training device, with the
    label dilation done once and patch chunks (the CPU version took minutes per epoch at r = 10 px).
    Returns (best threshold, its metrics dict)."""
    dev = device
    ts = torch.as_tensor(np.asarray(sweep, dtype=np.float32), device=dev)
    k = len(ts)
    tp_p = torch.zeros(k, dtype=torch.float64, device=dev); n_p = torch.zeros_like(tp_p)
    tp_r = torch.zeros_like(tp_p); n_t = torch.zeros((), dtype=torch.float64, device=dev)
    for i in range(0, probs.shape[0], chunk):
        p = probs[i:i + chunk].to(dev, non_blocking=True).float()
        g = gt[i:i + chunk].to(dev, non_blocking=True).float()
        g_d = F.max_pool2d(g.unsqueeze(1), 2 * r + 1, 1, r).squeeze(1) if r > 0 else g
        n_t += g.sum(dtype=torch.float64)
        for j in range(k):
            pr = (p > ts[j]).float()
            pr_d = F.max_pool2d(pr.unsqueeze(1), 2 * r + 1, 1, r).squeeze(1) if r > 0 else pr
            tp_p[j] += (pr * g_d).sum(dtype=torch.float64); n_p[j] += pr.sum(dtype=torch.float64)
            tp_r[j] += (g * pr_d).sum(dtype=torch.float64)
    eps = 1e-8
    prec = (tp_p / (n_p + eps)).cpu().numpy(); rec = (tp_r / (n_t + eps)).cpu().numpy()
    f1 = 2 * prec * rec / (prec + rec + eps)
    j = int(np.argmax(f1))     # first maximum, same tie rule as pick_threshold
    return float(sweep[j]), {"b_precision": float(prec[j]), "b_recall": float(rec[j]), "b_f1": float(f1[j])}


def pick_threshold(probs, tgt, sweep=None, r=TOL_PX):
    """Final threshold sweep. Until 2026-10-18 this looped buffered_metrics() on the CPU: 48 thresholds x two
    dilations of the whole validation set (gigabytes of temporaries each), which is what the training process was
    doing when it "hung" for hours after the last epoch (b3two_s43, b4seq_s42: load average 15, GPU 0 %, the same
    sweep in a fresh process took minutes). Now the chunked GPU sweep used by the per epoch validation; same first
    maximum tie rule."""
    sweep = THRESH_SWEEP if sweep is None else sweep
    t, m = sweep_buffered_f1(probs, tgt, sweep, r)
    return float(t), float(m["b_f1"])


def endless(loader):
    while True:
        for b in loader:
            yield b


def main():
    OUT_DIR.mkdir(exist_ok=True)
    print(f"device: {device}", flush=True)
    print(f"experiment: SEED {SEED} | USE_UTAH {USE_UTAH} | SAMPLER {SAMPLER} QUOTA_G {QUOTA_G} | "
          f"SELECT {SELECT} | BANDS {BANDS} ({BAND_CERT}, {BAND_APPR} px) | BACKBONE {BACKBONE} | INIT {INIT or '-'} | KD {KD_ALPHA} {TEACHER or '-'} | TOPO {TOPO} {TOPO_W} | PU {PU} (mult {PU_MULT}, drop {PU_DROP}, warm {PU_WARM}) | "
          f"workers {NUM_WORKERS} | val select {VAL_T} at {SEL_TOL_PX} px | OUT_DIR {OUT_DIR}", flush=True)

    tr_g = FaultPatchDataset(GARLOCK_DIR, "train", augment=True)
    va_g = FaultPatchDataset(GARLOCK_DIR, "val")
    test_ds = FaultPatchDataset(GARLOCK_DIR, "test")
    tr_u = FaultPatchDataset(UTAH_DIR, "train", augment=True) if USE_UTAH else None
    va_u = FaultPatchDataset(UTAH_DIR, "val") if USE_UTAH else None
    tr_c = None
    if COARSE_DIR:
        assert USE_UTAH and SAMPLER != "quota", "COARSE_DIR needs USE_UTAH=1 and SAMPLER=pool"
        base_c = FaultPatchDataset(COARSE_DIR, "train", augment=True)
        keep = np.arange(len(base_c))
        if COARSE_EXCLUDE:
            keep = np.setdiff1d(keep, np.unique(np.load(COARSE_EXCLUDE).astype(np.int64)))
        n_ex = len(base_c) - len(keep)
        if COARSE_MAX > 0 and COARSE_MAX < len(keep):
            keep = np.sort(np.random.default_rng(0).choice(keep, COARSE_MAX, replace=False))
        tr_c = SubsetDS(base_c, keep)
        print(f"coarse: {COARSE_DIR} {len(base_c)} patches, excluded {n_ex}, using {len(tr_c)} ({int(tr_c.has_fault.sum())} fault) "
              f"| mode {COARSE_MODE} quota {QUOTA_C} | heads {N_HEADS}", flush=True)
    n_train = len(tr_g) + (len(tr_u) if USE_UTAH else 0) + (len(tr_c) if tr_c is not None else 0)
    if ALIGN:
        n_c = int((tr_u.src > 0).sum()) if (USE_UTAH and tr_u.src is not None) else 0
        assert n_c > 0, "ALIGN=1 needs <UTAH_DIR>/train_src.npy with coarse patches marked 1"
        print(f"ALIGN: {n_c} coarse label patches | R {ALIGN_R} px | gate {ALIGN_GATE} | warm {ALIGN_WARM} epochs", flush=True)
    print(f"patches: train Garlock {len(tr_g)} ({int(tr_g.has_fault.sum())} fault)"
          + (f" + Utah {len(tr_u)} ({int(tr_u.has_fault.sum())} fault)" if USE_UTAH else "")
          + f" | val Garlock {len(va_g)}" + (f" + Utah {len(va_u)}" if USE_UTAH else "")
          + f" | test Garlock {len(test_ds)}", flush=True)

    steps = n_train // BATCH_SIZE
    if STEPS > 0:
        steps = min(steps, STEPS)      # fixed epoch length for large patch sets (epoch = STEPS batches)

    def weighted(ds, n):
        w = np.where(ds.has_fault, FAULT_OVERSAMPLE, 1.0).astype(np.float64)
        return WeightedRandomSampler(torch.from_numpy(w), num_samples=n, replacement=True)

    wk = dict(worker_init_fn=worker_init, persistent_workers=True, prefetch_factor=4) if NUM_WORKERS > 0 else {}
    dl_kw = dict(num_workers=NUM_WORKERS, pin_memory=PIN, drop_last=True, **wk)
    if USE_UTAH and SAMPLER == "quota":
        bg = max(1, round(BATCH_SIZE * QUOTA_G)); bu = BATCH_SIZE - bg
        it_g = endless(DataLoader(DomainDS(tr_g, 0), bg, sampler=weighted(tr_g, steps * bg), **dl_kw))
        it_u = endless(DataLoader(DomainDS(tr_u, 1), bu, sampler=weighted(tr_u, steps * bu), **dl_kw))

        def batches():
            for _ in range(steps):
                a, b = next(it_g), next(it_u)
                yield tuple(torch.cat([u, v]) if torch.is_tensor(u) else None for u, v in zip(a, b))
        print(f"sampler: quota {bg} Garlock + {bu} Utah per batch, {steps} steps per epoch", flush=True)
    else:
        pooled_coarse = tr_c is not None and COARSE_MODE == "pooled"
        parts = [DomainDS(tr_g, 0)] + ([DomainDS(tr_u, 1)] if USE_UTAH else []) + ([DomainDS(tr_c, 2)] if pooled_coarse else [])
        hf = np.concatenate([tr_g.has_fault] + ([tr_u.has_fault] if USE_UTAH else []) + ([tr_c.has_fault] if pooled_coarse else []))
        w = np.where(hf, FAULT_OVERSAMPLE, 1.0).astype(np.float64)
        # expected batch composition (sanity check added after the wide512cb oversampling bug)
        src_u = (tr_u.src if (USE_UTAH and tr_u.src is not None) else np.zeros(len(tr_u) if USE_UTAH else 0, np.uint8))
        grp = np.concatenate([np.full(len(tr_g), "Garlock")] + ([np.where(src_u > 0, "coarse", "Utah")] if USE_UTAH else [])
                             + ([np.full(len(tr_c), "coarse")] if pooled_coarse else []))
        # coarse rows per batch: quota = round(BATCH_SIZE * QUOTA_C); only = the whole batch (B4 pretraining of the
        # trunk + coarse head on the CGS pool alone, Kaiser et al. 2017; the precise head is untouched and the
        # checkpoint is the last EMA weights, see the selection rule in the epoch loop)
        bc = BATCH_SIZE if (tr_c is not None and COARSE_MODE == "only") else (
            round(BATCH_SIZE * QUOTA_C) if (tr_c is not None and COARSE_MODE == "quota") else 0)
        bp = BATCH_SIZE - bc
        parts_txt = []
        for gname in ("Garlock", "Utah", "coarse"):
            for fault in (True, False):
                m = (grp == gname) & (hf == fault)
                if m.any():
                    parts_txt.append(f"{gname} {'fault' if fault else 'bg'} {100 * (bp / BATCH_SIZE) * w[m].sum() / w.sum():.0f}%")
        if bc > 0:
            wc = np.where(tr_c.has_fault, FAULT_OVERSAMPLE, 1.0)
            parts_txt.append(f"coarse fault {100 * (bc / BATCH_SIZE) * wc[tr_c.has_fault].sum() / wc.sum():.0f}%")
            parts_txt.append(f"coarse bg {100 * (bc / BATCH_SIZE) * wc[~tr_c.has_fault].sum() / wc.sum():.0f}%")
        print("expected batch share: " + ", ".join(parts_txt), flush=True)
        if bp > 0:
            dl = DataLoader(ConcatDataset(parts), bp,
                            sampler=WeightedRandomSampler(torch.from_numpy(w), num_samples=steps * bp, replacement=True),
                            **dl_kw)
        if bc > 0 and bp == 0:
            it_c = endless(DataLoader(DomainDS(tr_c, 2), bc, sampler=weighted(tr_c, steps * bc), **dl_kw))

            def batches():
                for _ in range(steps):
                    yield next(it_c)
            print(f"sampler: coarse only {bc} per batch (trunk + coarse head pretraining), {steps} steps per epoch", flush=True)
        elif bc > 0:
            it_p = endless(dl)
            it_c = endless(DataLoader(DomainDS(tr_c, 2), bc, sampler=weighted(tr_c, steps * bc), **dl_kw))

            def batches():
                for _ in range(steps):
                    a, b = next(it_p), next(it_c)
                    yield tuple(torch.cat([u, v]) if torch.is_tensor(u) else None for u, v in zip(a, b))
            print(f"sampler: pooled precise {bp} + coarse quota {bc} per batch, {steps} steps per epoch", flush=True)
        else:
            def batches():
                yield from dl
            print(f"sampler: pooled, {steps} steps per epoch", flush=True)

    vkw = dict(shuffle=False, num_workers=NUM_WORKERS, pin_memory=PIN, **wk)
    val_g = DataLoader(va_g, BATCH_SIZE, **vkw)
    val_u = DataLoader(va_u, BATCH_SIZE, **vkw) if USE_UTAH else None
    test_dl = DataLoader(test_ds, BATCH_SIZE, **vkw)

    def build_model():
        if ARCH == "dino":
            return DinoFaultNetV8()
        from unet_models import build
        return build(ARCH, in_ch=5, pretrained=UNET_PRETRAINED, n_heads=N_HEADS)

    assert N_HEADS == 1 or (ARCH != "dino" and tr_c is not None), "N_HEADS=2 needs ARCH=unet_r34 and COARSE_DIR"
    model = build_model().to(device)
    if INIT:
        n_init = load_trainable(model, INIT, INIT_PARTS); print(f"warm start from {INIT}: {n_init} tensors" + (f" (parts {INIT_PARTS})" if INIT_PARTS else " (all)"), flush=True)
    teacher = None
    if KD_ALPHA > 0:
        teacher = build_model().to(device)
        load_trainable(teacher, TEACHER); teacher.eval()
        for p in teacher.parameters():
            p.requires_grad = False
        print(f"teacher {TEACHER}, KD alpha {KD_ALPHA} on Garlock items only", flush=True)
    trainable = [p for p in model.parameters() if p.requires_grad]
    n_tr = sum(p.numel() for p in trainable)
    tok = VIT_SIZE // 14
    patch_m = tr_g.images.shape[-1] * 0.5
    if ARCH == "dino":
        print(f"trainable params: {n_tr/1e6:.2f} M (backbone frozen) | patch {patch_m:.0f} m | "
              f"token grid {tok}x{tok} -> {patch_m/tok:.1f} m per token", flush=True)
        groups = [{"params": trainable}]
    else:
        enc = [p for n, p in model.named_parameters() if n.startswith("encoder.") and p.requires_grad]
        rest = [p for n, p in model.named_parameters() if not n.startswith("encoder.") and p.requires_grad]
        groups = [{"params": enc, "lr": LR * ENC_LR_MULT}, {"params": rest}]
        print(f"arch {ARCH} | pretrained {UNET_PRETRAINED} | trainable params: {n_tr/1e6:.2f} M (encoder "
              f"{sum(p.numel() for p in enc)/1e6:.2f} M, lr x{ENC_LR_MULT}) | patch {patch_m:.0f} m", flush=True)

    opt = torch.optim.AdamW(groups, lr=LR, weight_decay=WEIGHT_DECAY)
    if FIXED_EPOCHS > 0:
        total = steps * MAX_EPOCHS
        def lr_lambda(t):
            if t < WARMUP_STEPS:
                return (t + 1) / WARMUP_STEPS
            return 0.5 * (1 + math.cos(math.pi * min(1.0, (t - WARMUP_STEPS) / max(1, total - WARMUP_STEPS))))
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)      # stepped per optimizer step
        print(f"schedule: fixed {MAX_EPOCHS} epochs x {steps} steps, warmup {WARMUP_STEPS} steps, cosine to 0, no early stop", flush=True)
    else:
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=MAX_EPOCHS)
    ema = EMA(model, EMA_DECAY) if EMA_DECAY > 0 else None
    eval_model = ema.model if ema is not None else model
    k_soft, r_soft = gaussian_kernel2d(SOFT_SIGMA)
    k_soft = k_soft.to(device)

    def blur_targets(base):
        return F.conv2d(base.unsqueeze(1), k_soft, padding=r_soft).clamp(0, 1).squeeze(1)
    bce = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(POS_WEIGHT, device=device))
    tversky = TverskyLoss(TVERSKY_ALPHA, TVERSKY_BETA)
    cldice = SoftClDice()
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")

    def topo(probs, hrd, valid):
        if TOPO == "skelrecall":
            return skeleton_recall_loss(probs, hrd)
        if TOPO == "tolerant":
            return tolerant_f1_loss(probs, hrd, valid)
        return cldice(probs, hrd)

    def region_metrics(p, t):
        if VAL_METRIC == "area":
            th, r = area_matched_recall(p, t, VAL_AREA, SEL_TOL_PX)
        else:
            th, r = sweep_buffered_f1(p, t, VAL_SWEEP if VAL_T == "best" else [0.5], SEL_TOL_PX)
        r["t"] = th
        return r
    vname = f"R{SEL_TOL_PX * 0.5:g}m@{VAL_AREA:g}%" if VAL_METRIC == "area" else "bF1"

    def val_scores():
        pg, tg = collect_probs(eval_model, val_g)
        out = {"garlock": region_metrics(pg, tg)}
        if USE_UTAH:
            pu, tu = collect_probs(eval_model, val_u)
            out["utah"] = region_metrics(pu, tu)
            out["pooled"] = buffered_metrics(torch.cat([pg, pu]), torch.cat([tg, tu]), 0.5)
        return out

    def score_for_selection(v):
        if SELECT == "utah" and USE_UTAH:
            return v["utah"]["b_f1"]
        if SELECT == "garlock" or not USE_UTAH:
            return v["garlock"]["b_f1"]
        if SELECT == "hmean":
            a, b = v["garlock"]["b_f1"], v["utah"]["b_f1"]
            return 2 * a * b / (a + b + 1e-8)
        return v["pooled"]["b_f1"]

    base_g = None
    if INIT:
        base_g = val_scores()["garlock"]["b_f1"]
        print(f"warm start Garlock val bF1 {base_g:.4f}", flush=True)

    best, best_epoch = -1.0, -1
    t0 = time.time()
    for epoch in range(1, MAX_EPOCHS + 1):
        model.train(); tr_loss = 0.0; kd_sum = 0.0; drop_sum = 0.0; al_n = al_b = 0; al_m = 0.0
        for x, sft, hrd, cls, dom in batches():
            x = x.to(device, non_blocking=True)
            sft = blur_targets(sft.to(device, non_blocking=True).float())
            hrd = hrd.to(device, non_blocking=True).float()
            dom = dom.to(device)
            valid = (1 - ignore_mask(cls.to(device))) if BANDS else torch.ones_like(hrd)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=USE_AMP):
                if N_HEADS > 1:
                    out = model(x, all_heads=True).float()                     # (B, heads, H, W)
                    logits = out[torch.arange(out.shape[0], device=device), (dom == 2).long()]   # coarse rows -> head 1
                else:
                    logits = model(x).float()
                probs = torch.sigmoid(logits)
                if ALIGN and bool((dom == 2).any()):
                    with torch.autocast(device_type=device.type, enabled=False):
                        a1, a2, a3 = align_coarse(probs.detach(), hrd, sft, valid, dom == 2, epoch)
                    al_n += a1; al_b += a2; al_m += a3
                if PU == "drop" and epoch > PU_WARM:
                    dropped = pu_drop_mask(probs.detach(), sft, valid)
                    valid = valid * (1 - dropped)
                    drop_sum += dropped.sum().item() / dropped.numel()
                if PU == "nnpu":
                    sup = nnpu_loss(logits, hrd, valid)
                else:
                    bce_px = F.binary_cross_entropy_with_logits(
                        logits, sft, pos_weight=torch.tensor(POS_WEIGHT, device=device), reduction="none")
                    sup = (bce_px * valid).sum() / valid.sum().clamp(min=1.0)
                if ALIGN:      # coarse rows: unknown band excluded from the overlap terms too (other rows have valid = 1)
                    loss = sup + tversky(probs * valid, sft * valid) + TOPO_W * topo(probs * valid, hrd * valid, valid)
                else:
                    loss = sup + tversky(probs * valid, sft * valid) + TOPO_W * topo(probs, hrd, valid)
                if teacher is not None and bool((dom == 0).any()):
                    g = dom == 0
                    with torch.no_grad():
                        zt = teacher(x[g]).float()
                    kd = F.mse_loss(logits[g], zt)
                    loss = loss + KD_ALPHA * kd
                    kd_sum += kd.item()
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            if ema is not None:
                ema.update(model)
            if FIXED_EPOCHS > 0:
                sched.step()
            tr_loss += loss.item()
        if FIXED_EPOCHS == 0:
            sched.step()
        tr_loss /= max(steps, 1)

        if tr_c is not None and COARSE_MODE == "only":
            # pretraining: the precise head is untrained, so there is nothing to select on; keep the last EMA weights
            z = {"b_f1": 0.0, "b_precision": 0.0, "b_recall": 0.0, "t": 0.0}
            v, s = {"garlock": z, "utah": z, "pooled": z}, float(epoch)
        else:
            v = val_scores()
            s = score_for_selection(v)
        marker = ""
        if s > best:
            best, best_epoch = s, epoch
            torch.save(eval_model.state_dict(), OUT_DIR / "best.pth"); marker = "  *saved*"
        if SNAP_EVERY > 0 and epoch % SNAP_EVERY == 0:
            torch.save(eval_model.state_dict(), OUT_DIR / f"snap_ep{epoch:02d}.pth")
        msg = (f"ep {epoch:3d} | {(time.time() - t0) / 60:6.1f} min | loss {tr_loss:.4f}" + (f" kd {kd_sum/max(steps,1):.4f}" if teacher is not None else "")
               + (f" dropped {100*drop_sum/max(steps,1):.3f}%" if PU == "drop" else "")
               + (f" | align {al_n} band {al_b} shift {0.5*al_m/max(al_n,1):.1f} m" if ALIGN else "")
               + f" | Garlock val {vname} {v['garlock']['b_f1']:.4f} (bP {v['garlock']['b_precision']:.3f} "
               f"bR {v['garlock']['b_recall']:.3f}" + (f" t {v['garlock']['t']:.3f}" if (VAL_T == "best" or VAL_METRIC == "area") else "") + ")")
        if USE_UTAH:
            msg += (f" | Utah val {vname} {v['utah']['b_f1']:.4f} (bP {v['utah']['b_precision']:.3f} bR {v['utah']['b_recall']:.3f}"
                    + (f" t {v['utah']['t']:.3f}" if (VAL_T == "best" or VAL_METRIC == "area") else "") + ")")
        print(msg + f" | select {s:.4f}{marker}", flush=True)
        if epoch - best_epoch >= PATIENCE:
            print(f"early stop at epoch {epoch} (best ep {best_epoch})"); break

    print(f"done in {(time.time()-t0)/60:.1f} min, best {SELECT} score {best:.4f} at ep {best_epoch}", flush=True)
    if os.environ.get("SKIP_FINAL_EVAL", "0") == "1":
        # The final evaluation hung inside the training process twice (b3two_s43 with persistent val workers,
        # b4seq_s42 with worker free val loaders), while the same evaluation in a fresh process took 5 minutes.
        # The queue therefore runs it as a separate process: MAX_EPOCHS=0 FIXED_EPOCHS=0 NUM_WORKERS=0 INIT= with
        # the same OUT_DIR loads best.pth and writes test_results.json (best_epoch there must be taken from this log).
        print("final evaluation skipped (SKIP_FINAL_EVAL=1); run again with MAX_EPOCHS=0 FIXED_EPOCHS=0 NUM_WORKERS=0 INIT=", flush=True)
        return

    model.load_state_dict(torch.load(OUT_DIR / "best.pth", map_location=device))
    # final evaluation with worker free loaders: b3two_s43 (2026-10-16) sat here for 2 hours with the persistent
    # worker loaders and finished in 4.5 minutes without workers (the per epoch validation above was unaffected)
    fkw = dict(shuffle=False, num_workers=0, pin_memory=PIN)
    val_g = DataLoader(va_g, BATCH_SIZE, **fkw)
    val_u = DataLoader(va_u, BATCH_SIZE, **fkw) if USE_UTAH else None
    test_dl = DataLoader(test_ds, BATCH_SIZE, **fkw)
    pg, tg = collect_probs(model, val_g, tta=True)
    t_g, v_g = pick_threshold(pg, tg)
    print(f"best threshold {t_g:.2f} (Garlock val bF1 {v_g:.4f}, TTA)")
    res_u = {}
    if USE_UTAH:
        pu, tu = collect_probs(model, val_u, tta=True)
        t_u, v_u = pick_threshold(pu, tu)
        res_u = {"threshold_utah": t_u, "utah_val_bf1_at_own_t": v_u,
                 "utah_val_bf1_at_garlock_t": buffered_metrics(pu, tu, t_g)["b_f1"]}
        print(f"Utah val: own threshold {t_u:.2f} bF1 {v_u:.4f} | at Garlock threshold "
              f"{res_u['utah_val_bf1_at_garlock_t']:.4f}")
    probs, tgt = collect_probs(model, test_dl, tta=True)
    by_cls = recall_by_class(probs, test_ds, t_g)
    res = {
        "config": {"version": "v8_dino_detail_next", "seed": SEED, "use_utah": USE_UTAH,
                   "sampler": SAMPLER, "quota_g": QUOTA_G, "select": SELECT, "init": INIT, "init_parts": INIT_PARTS,
                   "teacher": TEACHER, "kd_alpha": KD_ALPHA, "topo": TOPO, "topo_w": TOPO_W, "bands": BANDS, "band_cert": BAND_CERT, "band_appr": BAND_APPR, "backbone": BACKBONE, "aug_aspect": AUG_ASPECT, "grad": GRAD, "drop_hs": DROP_HS, "align": ALIGN, "align_r": ALIGN_R, "align_gate": ALIGN_GATE, "align_warm": ALIGN_WARM, "align_prior": ALIGN_PRIOR, "val_t": VAL_T, "sel_tol_px": SEL_TOL_PX, "val_metric": VAL_METRIC, "val_area": VAL_AREA, "snap_every": SNAP_EVERY, "thresh_min": float(THRESH_SWEEP[0]), "thresh_max": float(THRESH_SWEEP[-1]), "arch": ARCH, "unet_pretrained": UNET_PRETRAINED, "enc_lr_mult": ENC_LR_MULT, "lr": LR, "fixed_epochs": FIXED_EPOCHS, "warmup_steps": WARMUP_STEPS, "ema_decay": EMA_DECAY, "num_workers": NUM_WORKERS, "pu": PU, "pu_mult": PU_MULT, "pu_drop": PU_DROP, "pu_warm": PU_WARM,
                   "vit_size": VIT_SIZE, "batch_size": BATCH_SIZE, "m_per_token": round(patch_m / tok, 2),
                   "n_heads": N_HEADS, "coarse_dir": COARSE_DIR, "coarse_mode": COARSE_MODE, "coarse_max": COARSE_MAX,
                   "coarse_exclude": COARSE_EXCLUDE, "quota_c": QUOTA_C, "n_coarse": (len(tr_c) if tr_c is not None else 0),
                   "trainable_params_M": round(n_tr / 1e6, 2)},
        "best_epoch": best_epoch,
        "best_threshold": t_g,
        "garlock_val_bf1": v_g,
        "warm_start_garlock_val_bf1": base_g,
        **res_u,
        "test_buffered@best_t": buffered_metrics(probs, tgt, t_g),
        "test_strict@best_t": strict_metrics(probs, tgt, t_g),
        "test_recall_by_class@best_t": by_cls,
    }
    for k in ["test_buffered@best_t", "test_strict@best_t"]:
        print(k, {kk: round(vv, 4) for kk, vv in res[k].items()})
    print("test_recall_by_class", {k: round(v, 4) for k, v in by_cls.items()})
    with open(OUT_DIR / "test_results.json", "w") as f:
        json.dump(res, f, indent=2)
    print(f"saved -> {OUT_DIR/'test_results.json'}")


if __name__ == "__main__":
    main()
