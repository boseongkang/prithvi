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
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler, ConcatDataset
from transformers import Dinov2Model

# ----------------------------- config ---------------------------------
import os
# experiment switches (environment variables), defaults reproduce the mix run
GARLOCK_DIR = Path(os.environ.get("GARLOCK_DIR", "../patches_wgf_v5"))
UTAH_DIR = Path(os.environ.get("UTAH_DIR", "patches_utahB"))
OUT_DIR = Path(os.environ.get("OUT_DIR", "outputs_exp"))
USE_UTAH = os.environ.get("USE_UTAH", "1") == "1"   # 0 = Garlock only (v8 setting)
VAL_SET = os.environ.get("VAL", "all")              # all = Garlock + Utah val, garlock = Garlock val only

BACKBONE = "facebook/dinov2-base"
VIT_SIZE = int(os.environ.get("VIT_SIZE", "252"))   # 252 for 256 px patches (7.1 m/token), 504 for 512 px
N_LAST_LAYERS = 4
DINO_PROJ = 128               # channels kept from the backbone before upsample
STEM_CH = 32                  # channels in the full-res detail branch

BATCH_SIZE = int(os.environ.get("BATCH_SIZE", "32"))
MAX_EPOCHS = 150
PATIENCE = 30
LR = 1e-3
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
THRESH_SWEEP = np.arange(0.05, 0.77, 0.02)
SEED = int(os.environ.get("SEED", "42"))
NUM_WORKERS = 4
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


class FaultPatchDataset(Dataset):
    """Memory mapped version (MacBook RAM). Reads <dir>/<split>_{images,cert,appr}.npy
    written by convert_patches.py. Soft targets are computed per item with the same
    Gaussian kernel as soft_targets(); identical values, computed lazily."""

    def __init__(self, data_dir, split, augment=False):
        self.images = np.load(Path(data_dir) / f"{split}_images.npy", mmap_mode="r")
        self.cert = np.load(Path(data_dir) / f"{split}_cert.npy")
        self.appr = np.load(Path(data_dir) / f"{split}_appr.npy")
        self.hard = ((self.cert | self.appr) > 0).astype(np.uint8)
        self.has_fault = self.hard.reshape(len(self.hard), -1).sum(1) > 0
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
        img = np.array(self.images[i], dtype=np.float32)
        sft = self.soft(i)
        hrd = self.hard[i].copy()
        if self.augment:
            if np.random.rand() < 0.5:
                img = img[:, :, ::-1]; sft = sft[:, ::-1]; hrd = hrd[:, ::-1]
            if np.random.rand() < 0.5:
                img = img[:, ::-1, :]; sft = sft[::-1, :]; hrd = hrd[::-1, :]
            k = np.random.randint(4)
            if k:
                img = np.rot90(img, k, axes=(1, 2))
                sft = np.rot90(sft, k); hrd = np.rot90(hrd, k)
            img = np.ascontiguousarray(img)
            sft = np.ascontiguousarray(sft); hrd = np.ascontiguousarray(hrd)
            if np.random.rand() < 0.5:
                gamma = np.random.uniform(0.8, 1.2)
                bright = np.random.uniform(0.9, 1.1)
                img[0] = np.clip(img[0] ** gamma * bright, 0.0, 1.0)
            if np.random.rand() < 0.5:
                img = np.clip(
                    img + np.random.normal(0, 0.01, img.shape).astype(np.float32),
                    0, 1)
        return (torch.from_numpy(img.astype(np.float32)),
                torch.from_numpy(sft.astype(np.float32)),
                torch.from_numpy(hrd.astype(np.int64)))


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

        self.backbone = Dinov2Model.from_pretrained(BACKBONE)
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
        B, _, H, W = x.shape
        x3 = (self.adapter(x) - self.mean) / self.std
        x3 = F.interpolate(x3, size=(VIT_SIZE, VIT_SIZE),
                           mode="bilinear", align_corners=False)
        out = self.backbone(pixel_values=x3, output_hidden_states=True)
        g = VIT_SIZE // 14
        feats = [hs[:, 1:, :].transpose(1, 2).reshape(B, -1, g, g)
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
def main():
    OUT_DIR.mkdir(exist_ok=True)
    print(f"device: {device}", flush=True)

    print(f"experiment: SEED {SEED} | USE_UTAH {USE_UTAH} | VAL {VAL_SET} | OUT_DIR {OUT_DIR}", flush=True)
    tr_g = FaultPatchDataset(GARLOCK_DIR, "train", augment=True)
    va_g = FaultPatchDataset(GARLOCK_DIR, "val")
    test_ds = FaultPatchDataset(GARLOCK_DIR, "test")
    tr_parts, va_parts = [tr_g], [va_g]
    if USE_UTAH:
        tr_u = FaultPatchDataset(UTAH_DIR, "train", augment=True)
        tr_parts.append(tr_u)
        if VAL_SET == "all":
            va_parts.append(FaultPatchDataset(UTAH_DIR, "val"))
    train_ds = ConcatDataset(tr_parts)
    val_ds = ConcatDataset(va_parts)
    has_fault = np.concatenate([p.has_fault for p in tr_parts])
    print(f"patches: train {[len(p) for p in tr_parts]} ({int(has_fault.sum())} fault) | "
          f"val {[len(p) for p in va_parts]} | test Garlock {len(test_ds)}", flush=True)

    weights = np.where(has_fault, FAULT_OVERSAMPLE, 1.0).astype(np.float64)
    sampler = WeightedRandomSampler(torch.from_numpy(weights),
                                    num_samples=len(train_ds), replacement=True)
    train_dl = DataLoader(train_ds, BATCH_SIZE, sampler=sampler,
                          num_workers=NUM_WORKERS, pin_memory=PIN, drop_last=True)
    val_dl = DataLoader(val_ds, BATCH_SIZE, shuffle=False,
                        num_workers=NUM_WORKERS, pin_memory=PIN)
    test_dl = DataLoader(test_ds, BATCH_SIZE, shuffle=False,
                         num_workers=NUM_WORKERS, pin_memory=PIN)

    model = DinoFaultNetV8().to(device)
    trainable = [p for p in model.parameters() if p.requires_grad]
    n_tr = sum(p.numel() for p in trainable)
    tok = VIT_SIZE // 14
    print(f"trainable params: {n_tr/1e6:.2f} M (backbone frozen)")
    patch_m = tr_parts[0].images.shape[-1] * 0.5   # no item access, so no extra random draws
    print(f"patch {patch_m:.0f} m | token grid {tok}x{tok} -> {patch_m/tok:.1f} m per token, "
          f"detail branch at full 0.5 m", flush=True)

    opt = torch.optim.AdamW(trainable, lr=LR, weight_decay=WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=MAX_EPOCHS)
    bce = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(POS_WEIGHT, device=device))
    tversky = TverskyLoss(TVERSKY_ALPHA, TVERSKY_BETA)
    cldice = SoftClDice()
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")

    best_bf1, best_epoch = -1.0, -1
    t0 = time.time()

    for epoch in range(1, MAX_EPOCHS + 1):
        model.train(); tr_loss = 0.0
        for x, sft, hrd in train_dl:
            x = x.to(device, non_blocking=True)
            sft = sft.to(device, non_blocking=True)
            hrd = hrd.to(device, non_blocking=True).float()
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=USE_AMP):
                logits = model(x).float()
                probs = torch.sigmoid(logits)
                loss = (bce(logits, sft) + tversky(probs, sft)
                        + CLDICE_W * cldice(probs, hrd))
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            tr_loss += loss.item() * x.size(0)
        sched.step(); tr_loss /= len(train_ds)

        probs, tgt = collect_probs(model, val_dl)
        sm = strict_metrics(probs, tgt, 0.5)
        bm = buffered_metrics(probs, tgt, 0.5)
        marker = ""
        if bm["b_f1"] > best_bf1:
            best_bf1, best_epoch = bm["b_f1"], epoch
            torch.save(model.state_dict(), OUT_DIR / "best.pth"); marker = "  *saved*"
        print(f"ep {epoch:3d} | loss {tr_loss:.4f} | "
              f"val bF1 {bm['b_f1']:.4f} (bP {bm['b_precision']:.3f} "
              f"bR {bm['b_recall']:.3f}) | strict IoU {sm['iou']:.4f} "
              f"TI {sm['tversky']:.4f}{marker}", flush=True)
        if epoch - best_epoch >= PATIENCE:
            print(f"early stop at epoch {epoch} (best ep {best_epoch})"); break

    print(f"done in {(time.time()-t0)/60:.1f} min, best val bF1 {best_bf1:.4f}")

    model.load_state_dict(torch.load(OUT_DIR / "best.pth", map_location=device))
    probs, tgt = collect_probs(model, val_dl, tta=True)
    best_t, best_v = 0.5, -1.0
    for t in THRESH_SWEEP:
        v = buffered_metrics(probs, tgt, t)["b_f1"]
        if v > best_v:
            best_v, best_t = v, float(t)
    print(f"best threshold {best_t:.2f} (val bF1 {best_v:.4f}, TTA)")

    probs, tgt = collect_probs(model, test_dl, tta=True)
    by_cls = recall_by_class(probs, test_ds, best_t)
    res = {
        "config": {"version": "v8_dino_detail_exp", "seed": SEED, "use_utah": USE_UTAH,
                   "val_set": VAL_SET, "backbone": BACKBONE,
                   "vit_size": VIT_SIZE, "tokens": tok,
                   "m_per_token": round(patch_m / tok, 2), "batch_size": BATCH_SIZE,
                   "dino_proj": DINO_PROJ, "stem_ch": STEM_CH,
                   "trainable_params_M": round(n_tr / 1e6, 2)},
        "best_epoch": best_epoch,
        "best_threshold": best_t,
        "test_buffered@best_t": buffered_metrics(probs, tgt, best_t),
        "test_strict@best_t": strict_metrics(probs, tgt, best_t),
        "test_recall_by_class@best_t": by_cls,
    }
    for k in ["test_buffered@best_t", "test_strict@best_t"]:
        print(k, {kk: round(vv, 4) for kk, vv in res[k].items()})
    print("test_recall_by_class", {k: round(v, 4) for k, v in by_cls.items()},
          )
    print(f"next: predict pilot_c with {OUT_DIR / 'best.pth'} and eval at threshold {best_t:.2f}")
    with open(OUT_DIR / "test_results.json", "w") as f:
        json.dump(res, f, indent=2)
    print(f"saved -> {OUT_DIR/'test_results.json'}")


if __name__ == "__main__":
    main()
