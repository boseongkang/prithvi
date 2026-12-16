"""Three pictures of one place for the first slide of a talk: (1) the terrain profile across a mapped fault
(elevation and slope), (2) the fault traces that geologists mapped on the shaded relief, (3) the detections of the
model on the same window. Everything is read from public data (the lidar terrain, the Utah Geological Survey fault
traces) and one probability map written by the model.

The window is chosen like explain_pipeline.py: the 512 cell window (stride 256) with the most mapped line cells and
full lidar cover, unless CX and CY (map coordinates of the window centre) are given. Detections use the rule of the
scorer (gc_class_recall.py): the AREA % of the valid cells of the whole region with the highest probability.

Usage (server, <work dir>/utah, fault_env):
    python story_figure.py exp_ens_nohs3/utahC_prob.tif story_fig
Writes story_1_profile.png, story_2_expert.png, story_3_model.png and story_all.png into the folder.
Env: DTM (pilot_c/output_be.tif), GPKG (utah_ri280_10k.gpkg), FIELD (MappingConstraint), CLASS (Well Constrained),
     AREA (2), CX, CY, HALF_M (100; half length of the profile in metres)
"""
import os
import sys
from pathlib import Path

import geopandas as gpd
import matplotlib
import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.features import rasterize
from rasterio.windows import Window
from scipy.ndimage import map_coordinates
from shapely.geometry import box

matplotlib.use("Agg")
import matplotlib.patheffects as pe  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402

PROB, OUT = sys.argv[1], Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=True)
DTM = os.environ.get("DTM", "pilot_c/output_be.tif")
GPKG = os.environ.get("GPKG", "utah_ri280_10k.gpkg")
FIELD = os.environ.get("FIELD", "MappingConstraint")
CLASS = os.environ.get("CLASS", "Well Constrained")
AREA = float(os.environ.get("AREA", "2"))
HALF_M = float(os.environ.get("HALF_M", "100"))
P = 512
MAPPED, FOUND, PROFILE = "#00e5ff", "#e8261d", "#ffe600"
plt.rcParams.update({"font.size": 17, "axes.labelsize": 19, "xtick.labelsize": 16, "ytick.labelsize": 16})


def shade(zz, px):
    """shaded relief, light from the northwest (azimuth 315, altitude 45), the convention of the maps geologists use"""
    gy, gx = np.gradient(np.nan_to_num(zz, nan=np.nanmedian(zz)), px)
    sl = np.arctan(np.hypot(gx, gy)); asp = np.arctan2(-gx, gy)
    hs = np.sin(np.radians(45)) * np.cos(sl) + np.cos(np.radians(45)) * np.sin(sl) * np.cos(np.radians(315) - asp)
    return np.where(np.isfinite(zz), hs, np.nan)


def scalebar(ax, px_m, n_px, label_m):
    L = label_m / px_m
    x0, y0 = n_px * 0.05, n_px * 0.94
    ax.plot([x0, x0 + L], [y0, y0], color="white", lw=6, solid_capstyle="butt",
            path_effects=[pe.withStroke(linewidth=10, foreground="black")])
    ax.text(x0 + L / 2, y0 - n_px * 0.035, f"{label_m:g} m", color="white", ha="center", va="bottom", fontsize=20,
            fontweight="bold", path_effects=[pe.withStroke(linewidth=4, foreground="black")])


# ---------------- region, mapped lines, threshold ----------------
with rasterio.open(DTM) as src:
    tr, crs, H, W, dnd = src.transform, src.crs, src.height, src.width, src.nodata
PX = abs(tr.a)
g = gpd.read_file(GPKG)
if g.crs is not None and crs is not None and g.crs != crs:
    g = g.to_crs(crs)
g = g[g.intersects(box(tr.c, tr.f + tr.e * H, tr.c + tr.a * W, tr.f))]
pos = g[g[FIELD].astype(str) == CLASS] if FIELD in g.columns else g
assert len(pos), f"no line of class {CLASS!r} in column {FIELD!r} inside {DTM}"

with rasterio.open(DTM) as src:
    zm = src.read(1, masked=True)
valid = ~np.ma.getmaskarray(zm) & np.isfinite(zm.filled(np.nan))
del zm
with rasterio.open(PROB) as src:
    assert (src.height, src.width) == (H, W), f"{PROB}: grid differs from {DTM}"
    p = src.read(1).astype(np.float32)
pv = p[valid]
k = int(round(len(pv) * AREA / 100))
thr = float(np.partition(pv, len(pv) - k)[len(pv) - k])          # the k-th largest probability, as in the scorer
del pv

# ---------------- window ----------------
if "CX" in os.environ and "CY" in os.environ:
    r, c = rasterio.transform.rowcol(tr, float(os.environ["CX"]), float(os.environ["CY"]))
    y0, x0 = int(np.clip(r - P // 2, 0, H - P)), int(np.clip(c - P // 2, 0, W - P))
else:
    f = 8
    val_s = valid[: H // f * f: f, : W // f * f: f]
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
pred = (p[y0:y0 + P, x0:x0 + P] > thr) & zv
del p, valid
lines_pix = rasterize(((geom, 1) for geom in pos.geometry), out_shape=(P, P), transform=wtr, dtype="uint8") > 0
cx, cy = rasterio.transform.xy(wtr, P // 2, P // 2)
print(f"window rows {y0}..{y0 + P}, cols {x0}..{x0 + P} | centre {cx:.1f}, {cy:.1f} ({crs.to_string() if crs else 'no crs'})"
      f" | threshold {thr:.4f} at {AREA:g}% of the region | detections cover {100 * pred.mean():.1f}% of this window",
      flush=True)

# ---------------- profile: across the longest mapped line of the window, at its midpoint ----------------
pbox = box(*rasterio.windows.bounds(win, tr))
clip = pos.geometry.intersection(pbox)
clip = clip[~clip.is_empty]
seg = max(clip, key=lambda s: s.length)
if seg.geom_type.startswith("Multi"):
    seg = max(seg.geoms, key=lambda s: s.length)
mid = seg.interpolate(0.5, normalized=True)
a_, b_ = seg.interpolate(max(seg.length / 2 - 5, 0)), seg.interpolate(min(seg.length / 2 + 5, seg.length))
t = np.array([b_.x - a_.x, b_.y - a_.y]); t /= np.linalg.norm(t) + 1e-9
nrm = np.array([-t[1], t[0]])
dist = np.arange(-HALF_M, HALF_M + 0.01, PX)
xs_, ys_ = mid.x + dist * nrm[0], mid.y + dist * nrm[1]
rc = np.array([~wtr * (x, y) for x, y in zip(xs_, ys_)])                    # columns, rows
inside = (rc[:, 0] >= 0) & (rc[:, 0] <= P - 1) & (rc[:, 1] >= 0) & (rc[:, 1] <= P - 1)
zf = np.nan_to_num(z, nan=np.nanmedian(z))
gy, gx = np.gradient(zf, PX)
slope = np.degrees(np.arctan(np.hypot(gx, gy)))
prof_z = map_coordinates(zf, [rc[:, 1], rc[:, 0]], order=1, mode="nearest")
prof_s = map_coordinates(slope, [rc[:, 1], rc[:, 0]], order=1, mode="nearest")
prof_z[~inside] = np.nan; prof_s[~inside] = np.nan
if np.nanmean(prof_z[: len(dist) // 4]) < np.nanmean(prof_z[-len(dist) // 4:]):  # draw the high side on the left
    prof_z, prof_s, rc, inside = prof_z[::-1], prof_s[::-1], rc[::-1], inside[::-1]
hs = shade(z, PX)


def draw_profile(ax):
    ax.plot(dist, prof_z, color="black", lw=2.6)
    ax.set_xlabel("distance across the fault (m)"); ax.set_ylabel("elevation (m)")
    ax.axvline(0, color="#0096b4", ls="--", lw=2.4)
    ax.text(0.5, 0.97, " mapped fault", transform=ax.get_xaxis_transform(), color="#0096b4", va="top", ha="left",
            fontsize=17, fontweight="bold")
    ax2 = ax.twinx()
    ax2.plot(dist, prof_s, color="#2ca02c", lw=1.8, alpha=0.85)
    ax2.set_ylabel("slope (degrees)", color="#2ca02c"); ax2.tick_params(axis="y", colors="#2ca02c")
    ax.set_xlim(-HALF_M, HALF_M); ax.margins(y=0.08)


def draw_map(ax, detections, profile):
    ax.imshow(hs, cmap="gray", interpolation="bilinear")
    if detections:
        ax.imshow(np.ma.masked_where(~pred, np.ones(pred.shape)), cmap=ListedColormap([FOUND]), vmin=0, vmax=1,
                  alpha=0.62, interpolation="nearest")
    ax.contour(lines_pix, levels=[0.5], colors=MAPPED, linewidths=3.0)
    if profile:
        ax.plot(rc[inside, 0], rc[inside, 1], color=PROFILE, lw=3.5,
                path_effects=[pe.withStroke(linewidth=5.5, foreground="black")])
    ax.set_xlim(0, P - 1); ax.set_ylim(P - 1, 0); ax.set_xticks([]); ax.set_yticks([])
    scalebar(ax, PX, P, 50)


def save(fig, name, **kw):
    fig.savefig(OUT / name, dpi=200, **kw); plt.close(fig); print("wrote", OUT / name, flush=True)


fig, ax = plt.subplots(figsize=(9.6, 4.9))
draw_profile(ax); fig.tight_layout()
save(fig, "story_1_profile.png")

for name, det, prof in (("story_2_expert.png", False, True), ("story_3_model.png", True, False)):
    fig = plt.figure(figsize=(5, 5)); ax = fig.add_axes([0, 0, 1, 1])
    draw_map(ax, det, prof)
    save(fig, name)

fig, axs = plt.subplots(1, 3, figsize=(21, 6.4), gridspec_kw={"width_ratios": [1.75, 1, 1]})
draw_profile(axs[0]); axs[0].set_title("1. A fault scarp: a step in the ground", fontsize=19, fontweight="bold", loc="left")
draw_map(axs[1], False, True); axs[1].set_title("2. Mapped by geologists", fontsize=19, fontweight="bold", loc="left")
draw_map(axs[2], True, False); axs[2].set_title("3. Detected by the model", fontsize=19, fontweight="bold", loc="left")
fig.tight_layout()
save(fig, "story_all.png")
