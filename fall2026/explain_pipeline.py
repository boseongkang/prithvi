"""Explain the fault scarp pipeline with real data (2026-10-22): one 256 m patch of public Utah lidar followed from the
numbers stored in the DTM to the model's probability map, one figure per step, for geologists and reviewers.

Public data only: UGRC lidar DTM (Utah C, pilot_c) and the Utah Geological Survey fault lines (utah_ri280_10k.gpkg).
No CGS lines and no private mapping are read or drawn.

Figures written to <out dir> (English labels):
  01_region_overview.png   the whole test area, mapped faults, and the chosen 256 m patch
  02_numbers.png           what the computer stores: a 12 x 12 grid of elevations (m) on the scarp, one number per 0.5 m cell
  03_horn_window.png       one 3 x 3 window worked through: dx, dy, slope, aspect, hillshade, roughness with the actual numbers
  04_channels_raw.png      the five input channels of the patch in physical units
  05_normalization.png     how slope becomes a number between 0 and 1 (1 to 99 percentile of the region), and what it does to low slopes
  06_profile.png           elevation and slope along a 200 m line across the mapped fault
  07_target.png            the mapped line turned into the training target (line buffered 2.5 m, Gaussian blur with sigma 3 px, clipped to 1)
  08_input_tensor.png      the 5 x 512 x 512 array the network actually receives
  09_first_layer.png       first convolution: learned 7 x 7 filters on the slope channel and what each one responds to
  10_encoder_levels.png    encoder features at 2, 4, 8, 16 m cells (how the image shrinks while the channels grow)
  11_decoder.png           decoder steps back to 0.5 m and the full resolution detail branch
  12_output.png            logits, probability, and the top 2% of the region (the detections we score)
Usage (server, <work dir>/utah, fault_env, GPU optional, about 1 minute):
    python explain_pipeline.py exp_b5nohs_s42/best.pth explain_fig
Env: CH (pilot_c/ch), DTM (pilot_c/output_be.tif), GPKG (utah_ri280_10k.gpkg), FIELD (MappingConstraint),
     CLASS (Well Constrained), CX, CY (patch centre in map units; default: the 512 px window with the most mapped line),
     REGION_PROB (exp dir's utahC_prob.tif, for the 2% threshold of the whole region; default <ckpt dir>/utahC_prob.tif)
"""
import json
import os
import sys
from pathlib import Path

import geopandas as gpd
import matplotlib
import numpy as np
import rasterio
import torch
import torch.nn.functional as F
from rasterio.enums import Resampling
from rasterio.features import rasterize
from rasterio.windows import Window
from scipy.ndimage import map_coordinates
from shapely.geometry import box

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

sys.path.insert(0, str(Path(__file__).resolve().parent))
from unet_models import _up, build  # noqa: E402

CKPT, OUT = Path(sys.argv[1]), Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=True)
CH = Path(os.environ.get("CH", "pilot_c/ch"))
DTM = os.environ.get("DTM", "pilot_c/output_be.tif")
GPKG = os.environ.get("GPKG", "utah_ri280_10k.gpkg")
FIELD = os.environ.get("FIELD", "MappingConstraint")
CLASS = os.environ.get("CLASS", "Well Constrained")
REGION_PROB = os.environ.get("REGION_PROB", str(CKPT.parent / "utahC_prob.tif"))
FILES = ["hillshade.tif", "slope.tif", "aspect_sin.tif", "aspect_cos.tif", "roughness.tif"]
NAMES = ["hillshade (0 to 255)", "slope (degrees)", "aspect sin (east component)", "aspect cos (north component)",
         "roughness (m, max minus min in 3 x 3)"]
P = 512
plt.rcParams.update({"font.size": 10, "axes.titlesize": 11, "figure.dpi": 110})


def save(fig, name):
    fig.savefig(OUT / name, bbox_inches="tight"); plt.close(fig); print("wrote", OUT / name, flush=True)


def scalebar(ax, px_m, n_px, label_m, color="white"):
    L = label_m / px_m
    ax.plot([n_px * 0.04, n_px * 0.04 + L], [n_px * 0.95] * 2, color="black", lw=5, solid_capstyle="butt")
    ax.plot([n_px * 0.04, n_px * 0.04 + L], [n_px * 0.95] * 2, color=color, lw=3, solid_capstyle="butt")
    ax.text(n_px * 0.04 + L / 2, n_px * 0.93, f"{label_m:g} m", color=color, ha="center", va="bottom", fontsize=9, fontweight="bold")


def stats(path, rng, n_rows=400):
    """1 and 99 percentile of the raster from sampled rows (same rule as predict_region_v8.py; values differ slightly)."""
    with rasterio.open(path) as src:
        H, W, nd = src.height, src.width, src.nodata
        vals = []
        for r in sorted(rng.choice(H, size=min(n_rows, H), replace=False)):
            b = src.read(1, window=Window(0, int(r), W, 1)).astype(np.float32)
            v = np.isfinite(b) & ((b != nd) if nd is not None else True)
            vals.append(b[v])
    v = np.concatenate(vals)
    return float(np.percentile(v, 1)), float(np.percentile(v, 99)), nd, v


# ---------------- data ----------------
cfg = json.load(open(CKPT.parent / "test_results.json"))["config"]
drop_hs = bool(cfg.get("drop_hs"))
with rasterio.open(DTM) as src:
    tr, crs, H, W, dnd = src.transform, src.crs, src.height, src.width, src.nodata
PX = abs(tr.a)
g = gpd.read_file(GPKG)
if g.crs is not None and crs is not None and g.crs != crs:
    g = g.to_crs(crs)
g = g[g.intersects(box(tr.c, tr.f + tr.e * H, tr.c + tr.a * W, tr.f))]
pos = g[g[FIELD].astype(str) == CLASS] if FIELD in g.columns else g

# choose the patch: given centre, or the 512 px window (stride 256) with the most mapped line pixels and full lidar cover
if "CX" in os.environ and "CY" in os.environ:
    r, c = rasterio.transform.rowcol(tr, float(os.environ["CX"]), float(os.environ["CY"]))
    y0, x0 = int(np.clip(r - P // 2, 0, H - P)), int(np.clip(c - P // 2, 0, W - P))
else:
    with rasterio.open(DTM) as src:
        f = 8
        small = src.read(1, out_shape=(H // f, W // f), resampling=Resampling.nearest)
    val_s = np.isfinite(small) & ((small != dnd) if dnd is not None else True)
    lin_s = rasterize(((geom, 1) for geom in pos.geometry), out_shape=(H // f, W // f),
                      transform=tr * rasterio.Affine.scale(W / (W // f), H / (H // f)), dtype="uint8") > 0
    best, y0, x0 = -1, 0, 0
    q = P // f
    for yy in range(0, H // f - q, q // 2):
        for xx in range(0, W // f - q, q // 2):
            if val_s[yy:yy + q, xx:xx + q].mean() < 0.99:
                continue
            s = lin_s[yy:yy + q, xx:xx + q].sum()
            if s > best:
                best, y0, x0 = s, yy * f, xx * f
win = Window(x0, y0, P, P)
wtr = rasterio.windows.transform(win, tr)
with rasterio.open(DTM) as src:
    z = src.read(1, window=win).astype(np.float64)
zv = np.isfinite(z) & ((z != dnd) if dnd is not None else True)
z[~zv] = np.nan
raw, normed, st = [], [], []
rng = np.random.default_rng(0)
for fname in FILES:
    lo, hi, nd, sample = stats(CH / fname, rng)
    with rasterio.open(CH / fname) as src:
        a = src.read(1, window=win).astype(np.float32)
    v = np.isfinite(a) & ((a != nd) if nd is not None else True)
    raw.append(np.where(v, a, np.nan))
    n = (np.clip(a, lo, hi) - lo) / (hi - lo + 1e-8)
    n[~v] = 0.0
    normed.append(n)
    st.append((lo, hi, sample))
print(f"patch rows {y0}..{y0 + P}, cols {x0}..{x0 + P} | normalization " +
      ", ".join(f"{f.split('.')[0]} {lo:.3g}..{hi:.3g}" for f, (lo, hi, _) in zip(FILES, st)), flush=True)
lines_pix = rasterize(((geom, 1) for geom in pos.geometry), out_shape=(P, P), transform=wtr, dtype="uint8") > 0

# a point on the scarp and the line direction there: midpoint of the longest mapped line inside the patch
pbox = box(*rasterio.windows.bounds(win, tr))
clip = pos.geometry.intersection(pbox)
clip = clip[~clip.is_empty]
if len(clip):
    seg = max(clip, key=lambda s: s.length)
    if seg.geom_type.startswith("Multi"):
        seg = max(seg.geoms, key=lambda s: s.length)
    mid = seg.interpolate(0.5, normalized=True)
    a_, b_ = seg.interpolate(max(seg.length / 2 - 5, 0)), seg.interpolate(min(seg.length / 2 + 5, seg.length))
    t = np.array([b_.x - a_.x, b_.y - a_.y]); t /= np.linalg.norm(t) + 1e-9
    mx, my = mid.x, mid.y
else:
    t = np.array([1.0, 0.0]); mx, my = rasterio.transform.xy(wtr, P // 2, P // 2)
nrm = np.array([-t[1], t[0]])
mr, mc = rasterio.transform.rowcol(wtr, mx, my)
mr, mc = int(np.clip(mr, 8, P - 9)), int(np.clip(mc, 8, P - 9))

# ---------------- 01 overview ----------------
with rasterio.open(DTM) as src:
    f = max(1, int(np.ceil(max(H, W) / 1600)))
    zs = src.read(1, out_shape=(H // f, W // f), resampling=Resampling.average).astype(np.float64)
zs[(~np.isfinite(zs)) | ((zs == dnd) if dnd is not None else False)] = np.nan


def shade(zz, px):
    gy, gx = np.gradient(np.nan_to_num(zz, nan=np.nanmedian(zz)), px)
    sl = np.arctan(np.hypot(gx, gy)); asp = np.arctan2(-gx, gy)
    hs = np.sin(np.radians(45)) * np.cos(sl) + np.cos(np.radians(45)) * np.sin(sl) * np.cos(np.radians(315) - asp)
    return np.where(np.isfinite(zz), hs, np.nan)


fig, ax = plt.subplots(figsize=(9, 9 * zs.shape[0] / zs.shape[1] + 0.8))
ax.imshow(shade(zs, PX * f), cmap="gray")
for geom in g.geometry:
    for part in getattr(geom, "geoms", [geom]):
        xs, ys = part.xy
        cc = [~tr * (x, y) for x, y in zip(xs, ys)]
        ax.plot([c_[0] / f for c_ in cc], [c_[1] / f for c_ in cc], color="#d62728", lw=0.8)
ax.add_patch(Rectangle((x0 / f, y0 / f), P / f, P / f, fill=False, ec="yellow", lw=2))
ax.text(x0 / f, y0 / f - 8, "patch (256 m)", color="yellow", fontweight="bold")
ax.set_xlim(0, W / f); ax.set_ylim(H / f, 0)
ax.set_title(f"Test area (public Utah lidar, 0.5 m cells, {W * PX / 1000:.1f} x {H * PX / 1000:.1f} km) with mapped faults (red)")
ax.set_xticks([]); ax.set_yticks([])
save(fig, "01_region_overview.png")

# ---------------- 02 numbers ----------------
k = 6
zz = z[mr - k:mr + k, mc - k:mc + k]
fig, axs = plt.subplots(1, 2, figsize=(15, 7), gridspec_kw={"width_ratios": [1, 1.6]})
axs[0].imshow(shade(z, PX), cmap="gray")
axs[0].add_patch(Rectangle((mc - k, mr - k), 2 * k, 2 * k, fill=False, ec="yellow", lw=2))
axs[0].contour(lines_pix, levels=[0.5], colors="#d62728", linewidths=1)
scalebar(axs[0], PX, P, 50); axs[0].set_xticks([]); axs[0].set_yticks([])
axs[0].set_title("The patch (shaded relief for display). Yellow: the 6 m x 6 m window on the right")
im = axs[1].imshow(zz, cmap="terrain")
for i in range(zz.shape[0]):
    for j in range(zz.shape[1]):
        axs[1].text(j, i, f"{zz[i, j]:.2f}", ha="center", va="center", fontsize=6.5)
axs[1].set_xticks(range(zz.shape[1])); axs[1].set_yticks(range(zz.shape[0]))
axs[1].set_xticklabels([f"{j * PX:.1f}" for j in range(zz.shape[1])], fontsize=7)
axs[1].set_yticklabels([f"{i * PX:.1f}" for i in range(zz.shape[0])], fontsize=7)
axs[1].set_xlabel("m east"); axs[1].set_ylabel("m south")
plt.colorbar(im, ax=axs[1], fraction=0.04, label="elevation (m)")
axs[1].set_title("What the computer stores: one elevation number (m) per 0.5 m cell")
save(fig, "02_numbers.png")

# ---------------- 03 one 3 x 3 window (Horn) ----------------
loc = np.nan_to_num(raw[1][mr - 4:mr + 5, mc - 4:mc + 5], nan=-1)
dy_, dx_ = np.unravel_index(np.argmax(loc), loc.shape)
r3, c3 = mr - 4 + dy_, mc - 4 + dx_
w3 = z[r3 - 1:r3 + 2, c3 - 1:c3 + 2]
a, b, c, d, e, f_, gg, h, i = w3.ravel()
dx = ((c + 2 * f_ + i) - (a + 2 * d + gg)) / (8 * PX)
dy = ((gg + 2 * h + i) - (a + 2 * b + c)) / (8 * PX)
slope = np.degrees(np.arctan(np.hypot(dx, dy)))
asp = np.degrees(np.arctan2(dy, -dx)); asp = 450 - asp if asp > 90 else 90 - asp; asp = asp - 360 if asp >= 360 else asp
cang = np.cos(np.radians(45)) * np.cos(np.radians(slope)) + np.sin(np.radians(45)) * np.sin(np.radians(slope)) * \
    np.cos(np.radians((360 - 315 + 90) % 360) - np.arctan2(dy, -dx))
hs = 1 if cang <= 0 else int(np.clip(np.rint(1 + 254 * cang), 1, 255))
fig, axs = plt.subplots(1, 2, figsize=(14, 5.5), gridspec_kw={"width_ratios": [1, 1.7]})
axs[0].imshow(w3, cmap="terrain")
for ii, nm in enumerate("abcdefghi"):
    yy, xx = divmod(ii, 3)
    axs[0].text(xx, yy, f"{nm}\n{w3[yy, xx]:.2f} m", ha="center", va="center", fontsize=11)
axs[0].set_xticks([]); axs[0].set_yticks([]); axs[0].set_title("A 3 x 3 window on the scarp (cells 0.5 m apart)")
txt = (f"dx = ((c + 2f + i) - (a + 2d + g)) / (8 x 0.5 m)\n"
       f"   = (({c:.2f} + 2 x {f_:.2f} + {i:.2f}) - ({a:.2f} + 2 x {d:.2f} + {gg:.2f})) / 4 = {dx:+.3f}\n\n"
       f"dy = ((g + 2h + i) - (a + 2b + c)) / (8 x 0.5 m) = {dy:+.3f}\n"
       f"   (8 = weights 1 + 2 + 1 times the 2 cell distance between the left and right columns)\n\n"
       f"slope = arctan(sqrt(dx^2 + dy^2)) = {slope:.1f} deg   (file value {raw[1][r3, c3]:.1f})\n"
       f"aspect = downslope direction, clockwise from north = {asp:.0f} deg\n"
       f"   aspect sin = {np.sin(np.radians(asp)):+.2f}, aspect cos = {np.cos(np.radians(asp)):+.2f}\n"
       f"hillshade (sun 315 deg, 45 deg high) = {hs}   (file value {raw[0][r3, c3]:.0f}; not used by the current model)\n"
       f"roughness = max - min = {np.nanmax(w3) - np.nanmin(w3):.2f} m   (file value {raw[4][r3, c3]:.2f})")
axs[1].axis("off"); axs[1].text(0, 0.95, txt, va="top", family="monospace", fontsize=10)
axs[1].set_title("The five input numbers of the centre cell, computed from these nine elevations (Horn 1981, as in GDAL)")
save(fig, "03_horn_window.png")

# ---------------- 04 raw channels ----------------
fig, axs = plt.subplots(2, 3, figsize=(16, 10.5))
axs = axs.ravel()
im = axs[0].imshow(z, cmap="terrain"); plt.colorbar(im, ax=axs[0], fraction=0.046, label="m")
axs[0].set_title("elevation (DTM, m): the source of every channel")
cmaps = ["gray", "viridis", "RdBu", "RdBu", "magma"]
lims = [(0, 255), (0, 40), (-1, 1), (-1, 1), (0, np.nanpercentile(raw[4], 99))]
for j in range(5):
    im = axs[j + 1].imshow(raw[j], cmap=cmaps[j], vmin=lims[j][0], vmax=lims[j][1])
    plt.colorbar(im, ax=axs[j + 1], fraction=0.046)
    axs[j + 1].set_title(f"channel {j}: {NAMES[j]}" + ("\n(replaced by a constant in the current model)" if j == 0 and drop_hs else ""))
for ax in axs:
    ax.set_xticks([]); ax.set_yticks([]); ax.contour(lines_pix, levels=[0.5], colors="#00e5ff", linewidths=0.6)
scalebar(axs[0], PX, P, 50)
fig.suptitle("The patch in physical units (256 m x 256 m, 512 x 512 cells); light blue = mapped fault", fontsize=13)
save(fig, "04_channels_raw.png")

# ---------------- 05 normalization ----------------
lo, hi, sample = st[1]
fig, axs = plt.subplots(1, 3, figsize=(17, 5))
axs[0].hist(np.clip(sample, 0, 60), bins=120, color="#4c72b0")
for xv, lab in ((lo, "1% (-> 0)"), (hi, "99% (-> 1)")):
    axs[0].axvline(xv, color="k", ls="--"); axs[0].text(xv, axs[0].get_ylim()[1] * 0.9, " " + lab, fontsize=9)
axs[0].set_xlabel("slope (degrees)"); axs[0].set_ylabel("cells"); axs[0].set_title("Slope of every cell in the region")
s = np.linspace(0, 60, 601)
axs[1].plot(s, np.clip((s - lo) / (hi - lo), 0, 1), label="current: linear between the 1 and 99 percentile")
axs[1].plot(s, np.minimum(np.sqrt(s), 10) / 10, label="square root (Maxwell et al. 2023)")
for sv in (1, 4, 20, 35):
    nv = np.clip((sv - lo) / (hi - lo), 0, 1)
    axs[1].plot(sv, nv, "o", color="C0"); axs[1].text(sv + 0.8, nv - 0.04, f"{sv} deg -> {nv:.3f}", fontsize=8)
axs[1].set_xlabel("slope (degrees)"); axs[1].set_ylabel("value given to the network"); axs[1].legend(fontsize=8)
axs[1].set_title("Every number is rescaled to 0..1 before training")
im = axs[2].imshow(normed[1], cmap="viridis", vmin=0, vmax=1); plt.colorbar(im, ax=axs[2], fraction=0.046)
axs[2].set_xticks([]); axs[2].set_yticks([]); axs[2].set_title("The patch slope after rescaling (0..1)")
s_lo, s_hi = (20, 35) if hi > 36 else (round(hi * 0.5), round(hi * 0.9))       # a steep pair inside the stretched range
f1 = (np.clip(4, lo, hi) - np.clip(1, lo, hi)) / (hi - lo); f2 = (np.clip(s_hi, lo, hi) - np.clip(s_lo, lo, hi)) / (hi - lo)
fig.suptitle(f"A 1 to 4 degree scarp on a fan changes the value by {f1:.3f}; a {s_lo} to {s_hi} degree scarp by {f2:.3f} "
             f"({f2 / max(f1, 1e-6):.1f} times more)", fontsize=12)
save(fig, "05_normalization.png")

# ---------------- 06 profile across the fault ----------------
dist = np.arange(-100, 100.01, PX)
xs_, ys_ = mx + dist * nrm[0], my + dist * nrm[1]
rc = np.array([~wtr * (x, y) for x, y in zip(xs_, ys_)])
prof_z = map_coordinates(np.nan_to_num(z, nan=np.nanmedian(z)), [rc[:, 1], rc[:, 0]], order=1, mode="nearest")
prof_s = map_coordinates(np.nan_to_num(raw[1], nan=0), [rc[:, 1], rc[:, 0]], order=1, mode="nearest")
fig, axs = plt.subplots(1, 2, figsize=(16, 5), gridspec_kw={"width_ratios": [1, 1.8]})
axs[0].imshow(shade(z, PX), cmap="gray"); axs[0].contour(lines_pix, levels=[0.5], colors="#d62728", linewidths=1)
axs[0].plot(rc[:, 0], rc[:, 1], color="yellow", lw=2); axs[0].set_xticks([]); axs[0].set_yticks([])
axs[0].set_title("Profile line (yellow) across the mapped fault (red)"); scalebar(axs[0], PX, P, 50)
axs[1].plot(dist, prof_z, color="k"); axs[1].set_xlabel("distance across the fault (m)"); axs[1].set_ylabel("elevation (m)")
ax2 = axs[1].twinx(); ax2.plot(dist, prof_s, color="#2ca02c", alpha=0.8); ax2.set_ylabel("slope (degrees)", color="#2ca02c")
axs[1].axvline(0, color="#d62728", ls="--"); axs[1].text(1, axs[1].get_ylim()[1], " mapped line", color="#d62728", va="top")
axs[1].set_title("The scarp as a step in elevation (black) and a peak in slope (green)")
save(fig, "06_profile.png")

# ---------------- 07 training target ----------------
# The patch scripts store the line buffered by 2.5 m (BUFFER_M in make_patches_utah_all.py), and the training code
# blurs that band (train_dino_next.py: clip(mask) convolved with a Gaussian whose peak is 1, then clipped to 1).
# Until 2026-12-16 this figure blurred a one pixel line instead, which gave a band about 6 m wide. The target the
# model is trained on is the blur of the 5 m band: 1 out to about 5.5 m from the line, a band about 11 m wide.
sig, BUF_M = 3, 2.5
ker = torch.exp(-(torch.arange(-4 * sig, 4 * sig + 1, dtype=torch.float32) ** 2) / (2 * sig ** 2))
k2 = torch.outer(ker, ker); k2 = (k2 / k2.max())[None, None]
band_pix = rasterize(((geom, 1) for geom in pos.geometry.buffer(BUF_M)), out_shape=(P, P), transform=wtr, dtype="uint8") > 0
tgt = F.conv2d(torch.from_numpy(band_pix.astype(np.float32))[None, None], k2, padding=4 * sig).clamp(0, 1)[0, 0].numpy()
nb = int(round(BUF_M / PX))                                                      # cells on each side of the line
_tl = torch.zeros(1, 1, 121, 121); _tl[0, 0, 60 - nb:60 + nb + 1, :] = 1         # straight line through cell centres, buffered
tgt_line = F.conv2d(_tl, k2, padding=4 * sig).clamp(0, 1)[0, 0, :, 60].numpy()   # profile across the band, index 60 = the line
zr = slice(max(mr - 40, 0), mr + 40), slice(max(mc - 40, 0), mc + 40)
fig, axs = plt.subplots(1, 3, figsize=(16, 5.2))
axs[0].imshow(band_pix, cmap="gray_r"); axs[0].set_title(f"stored mask: mapped line buffered {BUF_M:g} m on the 0.5 m grid (1 = fault)", fontsize=10)
im = axs[1].imshow(tgt, cmap="magma", vmin=0, vmax=1); plt.colorbar(im, ax=axs[1], fraction=0.046)
prof_t = [float(tgt_line[60 + d_]) for d_ in range(0, 24)]
one = max(d_ for d_ in range(24) if prof_t[d_] >= 0.999) * PX
d1, d2 = int(round(one / PX)) + 1, int(round(one / PX)) + 2
axs[1].set_title(f"training target (as in the training code)\n1 within {one:.1f} m of the line, {prof_t[d1]:.2f} at {d1 * PX:.1f} m, {prof_t[d2]:.2f} at {d2 * PX:.1f} m", fontsize=10)
im = axs[2].imshow(tgt[zr], cmap="magma", vmin=0, vmax=1); plt.colorbar(im, ax=axs[2], fraction=0.046)
axs[2].set_title("zoom: 40 m x 40 m")
for ax in axs:
    ax.set_xticks([]); ax.set_yticks([])
fig.suptitle("Mapped positions are uncertain by several metres, so the 5 m label band is blurred. Because the kernel peak is 1 and neighbouring cells add up, "
             f"the blur is clipped to a flat band about {2 * one:.0f} m wide", fontsize=11)
save(fig, "07_target.png")

# ---------------- 08 input tensor ----------------
x_in = np.stack(normed).astype(np.float32)
if drop_hs:
    x_in[0] = 0.5
short = ["0 hillshade" + (" (constant 0.5)" if drop_hs else ""), "1 slope", "2 aspect sin", "3 aspect cos", "4 roughness"]
fig, axs = plt.subplots(1, 5, figsize=(19, 4.8))
for j_, ax in enumerate(axs):
    im = ax.imshow(x_in[j_], cmap="viridis", vmin=0, vmax=1); ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(f"channel {short[j_]}\n512 x 512 values in 0..1", fontsize=10)
plt.colorbar(im, ax=axs, fraction=0.012, pad=0.01)
fig.suptitle("What the network receives for one 256 m patch: an array of shape 5 x 512 x 512 "
             "(5 channels x 512 rows x 512 columns = 1,310,720 numbers).\n"
             "Training reads 16 patches at once (16 x 5 x 512 x 512).", fontsize=12, y=1.04)
save(fig, "08_input_tensor.png")

# ---------------- model ----------------
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = build(cfg.get("arch", "unet_r34"), in_ch=5, pretrained=False, n_heads=int(cfg.get("n_heads", 1))).to(dev).eval()
miss, unexp = model.load_state_dict(torch.load(CKPT, map_location=dev), strict=False)
print(f"loaded {CKPT} | missing {len(miss)} unexpected {len(unexp)} | drop_hs {drop_hs}", flush=True)
cap = {}
hk = model.encoder.embedder.embedder.convolution.register_forward_hook(lambda m, i, o: cap.__setitem__("conv1", o))
with torch.no_grad():
    x = torch.from_numpy(x_in)[None].to(dev)
    xn = (x - model.mean) / model.std
    hsd = model.encoder(pixel_values=xn, output_hidden_states=True).hidden_states
    e1, e2, e3, e4 = hsd[1], hsd[2], hsd[3], hsd[4]
    d16 = model.up16(torch.cat([_up(e4), e3], 1)); d8 = model.up8(torch.cat([_up(d16), e2], 1))
    d4 = model.up4(torch.cat([_up(d8), e1], 1)); d2 = model.up2(_up(d4)); d1 = model.up1(_up(d2))
    stem = model.stem(x)
    logit = model.head(torch.cat([d1, stem], 1))[0, 0]
    prob = torch.sigmoid(logit)
hk.remove()
npy = lambda t: t.detach().float().cpu().numpy()

# ---------------- 09 first layer ----------------
Wt = npy(model.encoder.embedder.embedder.convolution.weight)          # (64, 5, 7, 7)
c1 = npy(cap["conv1"])[0]                                             # (64, 256, 256)
order = np.argsort(-np.abs(Wt[:, 1]).sum((1, 2)))[:8]
fig, axs = plt.subplots(2, 8, figsize=(20, 5.6))
for j, kk in enumerate(order):
    wv = np.abs(Wt[kk, 1]).max()
    axs[0, j].imshow(Wt[kk, 1], cmap="RdBu_r", vmin=-wv, vmax=wv); axs[0, j].set_title(f"filter {kk}, slope weights", fontsize=8)
    axs[1, j].imshow(c1[kk], cmap="RdBu_r", vmin=-np.percentile(np.abs(c1[kk]), 99), vmax=np.percentile(np.abs(c1[kk]), 99))
    axs[1, j].set_title("response on the patch", fontsize=8)
for ax in axs.ravel():
    ax.set_xticks([]); ax.set_yticks([])
fig.suptitle("First layer: 64 learned 7 x 7 filters slide over the 5 channels (shown: the 8 with the largest slope weights).\n"
             "Top: weights on the slope channel (red +, blue -). Bottom: output at 1 m cells (256 x 256). "
             "y(i,j) = sum over channels and 7 x 7 positions of weight x input", fontsize=11)
save(fig, "09_first_layer.png")

# ---------------- 10 encoder levels ----------------
lev = [("e1", e1, "2 m"), ("e2", e2, "4 m"), ("e3", e3, "8 m"), ("e4", e4, "16 m")]
fig, axs = plt.subplots(4, 5, figsize=(18, 15))
for r_, (nm, t_, cell) in enumerate(lev):
    a_ = npy(t_)[0]
    top = np.argsort(-a_.reshape(a_.shape[0], -1).std(1))[:4]
    axs[r_, 0].imshow(a_.mean(0), cmap="inferno"); axs[r_, 0].set_ylabel(f"{nm}\n{a_.shape[0]} x {a_.shape[1]} x {a_.shape[2]}\n{cell} cells", fontsize=11)
    axs[r_, 0].set_title("mean over channels", fontsize=9)
    for j, ch in enumerate(top):
        axs[r_, j + 1].imshow(a_[ch], cmap="inferno"); axs[r_, j + 1].set_title(f"channel {ch}", fontsize=9)
for ax in axs.ravel():
    ax.set_xticks([]); ax.set_yticks([])
fig.suptitle("Encoder (ResNet34): each step halves the image and doubles the number of feature channels.\n"
             "Early levels respond to local breaks in slope; deep levels summarize 16 m cells over the whole patch", fontsize=12)
save(fig, "10_encoder_levels.png")

# ---------------- 11 decoder ----------------
dec = [("up16 (e4 + e3)", d16, "8 m"), ("up8 (+ e2)", d8, "4 m"), ("up4 (+ e1)", d4, "2 m"), ("up2", d2, "1 m"),
       ("up1", d1, "0.5 m"), ("detail stem (raw input)", stem, "0.5 m")]
fig, axs = plt.subplots(1, 6, figsize=(22, 4.6))
for ax, (nm, t_, cell) in zip(axs, dec):
    a_ = npy(t_)[0]
    ax.imshow(a_.mean(0), cmap="inferno"); ax.set_title(f"{nm}\n{a_.shape[0]} x {a_.shape[1]} x {a_.shape[2]}, {cell}", fontsize=9)
    ax.set_xticks([]); ax.set_yticks([])
fig.suptitle("Decoder: enlarge x2, attach the encoder map of the same size (it remembers where things are), mix with 3 x 3 convolutions",
             fontsize=12)
save(fig, "11_decoder.png")

# ---------------- 12 output ----------------
pr = npy(prob)
thr, src_thr = None, "top 2% of this patch"
if Path(REGION_PROB).exists():
    with rasterio.open(REGION_PROB) as rp:
        f2_ = max(1, int(np.ceil(max(rp.height, rp.width) / 4000)))
        pm = rp.read(1, out_shape=(rp.height // f2_, rp.width // f2_), resampling=Resampling.nearest)
    pv = pm[np.isfinite(pm) & (pm > 0)]
    if pv.size:
        thr = float(np.quantile(pv, 0.98)); src_thr = "top 2% of the whole test area (full map run)"
if thr is None:
    thr = float(np.quantile(pr[zv], 0.98))
fig, axs = plt.subplots(1, 3, figsize=(17, 5.6))
im = axs[0].imshow(npy(logit), cmap="RdBu_r", vmin=-8, vmax=8); plt.colorbar(im, ax=axs[0], fraction=0.046)
axs[0].set_title("logit z (any real number)")
im = axs[1].imshow(pr, cmap="magma", vmin=0, vmax=1); plt.colorbar(im, ax=axs[1], fraction=0.046)
axs[1].set_title("probability p = 1 / (1 + e^-z)")
axs[2].imshow(shade(z, PX), cmap="gray")
axs[2].imshow(np.ma.masked_where(pr <= thr, np.ones_like(pr)), cmap="autumn", alpha=0.75)
axs[2].contour(lines_pix, levels=[0.5], colors="#00e5ff", linewidths=1.2)
axs[2].set_title(f"detections (red, p > {thr:.2f}: {src_thr})\nand mapped fault (light blue)")
for ax in axs:
    ax.set_xticks([]); ax.set_yticks([])
scalebar(axs[2], PX, P, 50)
fig.suptitle("Output of one patch. The full map averages overlapping patches, so edges can differ slightly", fontsize=12)
save(fig, "12_output.png")
print("done", flush=True)
