"""Figure for geologists (2026-10-21): what the model finds and misses on a mapped area.

At exactly AREA % predicted area (the scorer's rule), every mapped line pixel is marked detected (a prediction
within NEAR_M) or missed, which is the completeness number of gc_class_recall.py. The figure has
  top:     the whole area, shaded relief, model detections (red), mapped lines coloured detected (blue) or missed (orange)
  bottom:  three close ups (ZOOM_M wide) chosen automatically along the mapped lines: the best detected stretch,
           a typical one (median), and the worst, each with its own detected share
Usage (server, <work dir>/utah, fault_env):
    python detection_figure.py exp_ens_nohs3/gc_prob.tif ../garlock_central/dtm_box.tif \
        ../garlock_central/garlock_central_eval.gpkg detection_central_garlock.png
    FIELD=eval CLASSES=pos are the defaults (certain and certain but approximate, any age)
    python detection_figure.py exp_ens_nohs3/saf_prob.tif ../saf/dtm_box.tif ../saf/saf_eval.gpkg detection_saf.png
Env: AREA (2), NEAR_M (10), ZOOM_M (400), FIELD (eval), CLASSES (pos), TITLE (free text for the figure title),
     LOCATION (place name printed above the overview, e.g. "Utah C, Wasatch fault zone")
"""
import os
import sys

import geopandas as gpd
import matplotlib
import matplotlib.patheffects as pe
import numpy as np
import rasterio
from rasterio.features import rasterize
from scipy.ndimage import maximum_filter, uniform_filter
from shapely.geometry import box

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from pyproj import Transformer

AREA = float(os.environ.get("AREA", "2"))
NEAR_M = float(os.environ.get("NEAR_M", "10"))
ZOOM_M = float(os.environ.get("ZOOM_M", "400"))
FIELD = os.environ.get("FIELD", "eval")
CLASSES = [c.strip() for c in os.environ.get("CLASSES", "pos").split(",")]
TITLE = os.environ.get("TITLE", "")
LOCATION = os.environ.get("LOCATION", "")
prob_path, dtm_path, gpkg_path, out = sys.argv[1:5]

with rasterio.open(prob_path) as r:
    p = r.read(1).astype(np.float32)
    tr, shape, crs = r.transform, (r.height, r.width), r.crs
with rasterio.open(dtm_path) as r:
    assert (r.height, r.width) == shape, "probability map and DTM grids differ"
    zm = r.read(1, masked=True)
PX = abs(tr.a)
valid = ~np.ma.getmaskarray(zm) & np.isfinite(zm.filled(np.nan))
z = zm.filled(np.nan).astype(np.float32)
g = gpd.read_file(gpkg_path)
if g.crs is not None and crs is not None and g.crs != crs:
    g = g.to_crs(crs)
g = g[g.intersects(box(tr.c, tr.f + tr.e * shape[0], tr.c + tr.a * shape[1], tr.f))]
sub = g[g[FIELD].astype(str).isin(CLASSES)] if FIELD in g.columns else g
lines = (rasterize(((x, 1) for x in sub.geometry), out_shape=shape, transform=tr, dtype="uint8") > 0) & valid
rest = g.drop(sub.index) if FIELD in g.columns else g.iloc[0:0]
other = ((rasterize(((x, 1) for x in rest.geometry), out_shape=shape, transform=tr, dtype="uint8") > 0) & valid & ~lines) if len(rest) else np.zeros(shape, bool)

pv = p[valid]
k = int(round(len(pv) * AREA / 100))
t = float(np.partition(pv, len(pv) - k)[len(pv) - k])
pred = (p > t) & valid
r_near = int(NEAR_M / PX)
near_pred = maximum_filter(pred.astype(np.uint8), size=2 * r_near + 1) > 0
det = lines & near_pred
miss = lines & ~near_pred
share = 100 * det.sum() / max(lines.sum(), 1)
print(f"threshold {t:.4f} at {AREA:g}% area | mapped {lines.sum() * PX / 1000:.2f} km, detected within {NEAR_M:g} m {share:.1f}%")


def hillshade(zz, step):
    zz = zz[::step, ::step]
    zf = np.nan_to_num(zz, nan=float(np.nanmedian(zz)))
    gy, gx = np.gradient(zf, PX * step)
    sl = np.arctan(np.hypot(gx, gy)); asp = np.arctan2(-gx, gy)
    az, alt = np.radians(315), np.radians(45)
    hs = np.sin(alt) * np.cos(sl) + np.cos(alt) * np.sin(sl) * np.cos(az - asp)
    return np.where(np.isfinite(zz), hs, np.nan)


def draw(ax, y0, y1, x0, x1, step, dot, bar_right=False):
    ax.imshow(hillshade(z[y0:y1, x0:x1], step), cmap="gray", interpolation="nearest")
    pr = pred[y0:y1:step, x0:x1:step]
    ax.imshow(np.ma.masked_where(~pr, np.ones_like(pr, float)), cmap="Reds", vmin=0, vmax=1.4, alpha=0.55, interpolation="nearest")
    for m, col in ((other, "#b04fd8"), (det, "#1f5fd6"), (miss, "#ff8c00")):
        yy, xx = np.nonzero(m[y0:y1, x0:x1])
        if len(yy):
            ax.scatter(xx / step, yy / step, s=dot, c=col, linewidths=0)
    ax.set_xticks([]); ax.set_yticks([])
    big = (x1 - x0) * PX >= 1500
    bar = (1000 if big else 100) / (PX * step)
    lab = "1 km" if big else "100 m"
    h = (y1 - y0) / step
    bx = (x1 - x0) / step - 8 - bar if bar_right else 8     # overview: bottom right, clear of the corner labels
    ax.plot([bx, bx + bar], [h - 10, h - 10], color="black", linewidth=5)
    ax.plot([bx, bx + bar], [h - 10, h - 10], color="white", linewidth=3)
    ax.text(bx, h - 18, lab, color="white", fontsize=9, fontweight="bold",
            path_effects=[pe.withStroke(linewidth=3, foreground="black")])


# close ups: windows along the lines, scored by their own detected share, needing at least 100 m of mapped line
w = int(ZOOM_M / PX)
lf = uniform_filter(lines.astype(np.float32), size=w)
df = uniform_filter(det.astype(np.float32), size=w)
ys, xs = np.nonzero(lines)
sel = np.random.default_rng(0).choice(len(ys), size=min(len(ys), 20000), replace=False)
cand = [(float(df[ys[i], xs[i]] / lf[ys[i], xs[i]]), ys[i], xs[i]) for i in sel if lf[ys[i], xs[i]] * w * w * PX >= 100]
cand.sort()
picks = []
for target in ("best", "typical", "worst"):
    order = {"best": cand[::-1], "worst": cand, "typical": sorted(cand, key=lambda c: abs(c[0] - cand[len(cand) // 2][0]))}[target]
    for sep in (1.5, 1.0, 0.5, 0.0):                  # small areas: relax the spacing rather than drop a close up
        hit = next(((s_, y, x) for s_, y, x in order if all(np.hypot(y - py, x - px) * PX > ZOOM_M * sep for _, _, py, px in picks)), None)
        if hit:
            picks.append((target,) + hit); break

H, W = shape
ry, rx = np.nonzero(valid.any(axis=1))[0], np.nonzero(valid.any(axis=0))[0]
mg = int(100 / PX)                                       # overview = lidar extent plus 100 m, not the whole raster
by0, by1 = max(int(ry.min()) - mg, 0), min(int(ry.max()) + mg + 1, H)
bx0, bx1 = max(int(rx.min()) - mg, 0), min(int(rx.max()) + mg + 1, W)
ov = max(1, int(np.ceil(max(by1 - by0, bx1 - bx0) / 2400)))
to_ll = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
vy, vx = np.nonzero(valid[::ov, ::ov])
vy, vx = vy * ov, vx * ov
corners = []
for name_, (yy, xx) in {"west": (vy[np.argmin(vx)], vx.min()), "east": (vy[np.argmax(vx)], vx.max()),
                        "north": (vy.min(), vx[np.argmin(vy)]), "south": (vy.max(), vx[np.argmax(vy)])}.items():
    lo_, la_ = to_ll.transform(*rasterio.transform.xy(tr, yy, xx))
    if all(np.hypot(yy - c[1], xx - c[2]) * PX > 100 for c in corners):    # one label when two extremes are the same corner
        corners.append((name_, yy, xx, la_, lo_))
lons = [c[4] for c in corners]; lats = [c[3] for c in corners]
extent_km = (vx.max() - vx.min()) * PX / 1000, (vy.max() - vy.min()) * PX / 1000
fig = plt.figure(figsize=(16, 10.5))
top = fig.add_axes([0.02, 0.47, 0.96, 0.44])
draw(top, by0, by1, bx0, bx1, ov, 0.4, bar_right=True)
for name_, yy, xx, la_, lo_ in corners:                          # coordinates at the four extreme points of the mapped area
    top.plot((xx - bx0) / ov, (yy - by0) / ov, marker="o", color="black", markersize=4)
    top.annotate(f"{la_:.4f}, {lo_:.4f}", ((xx - bx0) / ov, (yy - by0) / ov), fontsize=8, color="black",
                 xytext={"west": (-8, 0), "east": (8, 0), "north": (0, 8), "south": (0, -12)}[name_], textcoords="offset points",
                 ha={"west": "right", "east": "left", "north": "center", "south": "center"}[name_],
                 bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.8))
ax_n = top.inset_axes([0.005, 0.80, 0.03, 0.18]); ax_n.axis("off")      # north arrow
ax_n.annotate("", xy=(0.5, 0.95), xytext=(0.5, 0.25), arrowprops=dict(arrowstyle="-|>", color="black", linewidth=2))
ax_n.text(0.5, 0.0, "N", ha="center", va="bottom", fontsize=11, fontweight="bold")
head = TITLE or (f"{share:.1f}% of {lines.sum() * PX / 1000:.2f} km of mapped faults detected within {NEAR_M:g} m "
                 f"(model marks {AREA:g}% of the area)")
fig.text(0.5, 0.975, LOCATION or os.path.basename(prob_path), ha="center", fontsize=13, fontweight="bold")
fig.text(0.5, 0.95, head, ha="center", fontsize=11)
fig.text(0.5, 0.93, f"Mapped area about {extent_km[0]:.1f} km east west by {extent_km[1]:.1f} km north south, "
         f"latitude {min(lats):.3f} to {max(lats):.3f}, longitude {min(lons):.3f} to {max(lons):.3f}. "
         f"North is up. Yellow boxes 1 to 3 mark the close ups below ({ZOOM_M:g} m wide).", ha="center", fontsize=9)
for i, (name, s_, y, x) in enumerate(picks):
    rect = plt.Rectangle(((x - w // 2 - bx0) / ov, (y - w // 2 - by0) / ov), w / ov, w / ov, fill=False, edgecolor="yellow", linewidth=1.5)
    top.add_patch(rect); top.text((x - w // 2 - bx0) / ov, (y - w // 2 - by0) / ov - 6, str(i + 1), color="yellow", fontsize=11,
                                  fontweight="bold", path_effects=[pe.withStroke(linewidth=2.5, foreground="black")])
    ax = fig.add_axes([0.02 + i * 0.33, 0.02, 0.3, 0.37])
    y0, y1 = max(y - w // 2, 0), min(y + w // 2, H); x0, x1 = max(x - w // 2, 0), min(x + w // 2, W)
    draw(ax, y0, y1, x0, x1, 1, 1.5)
    X, Y = rasterio.transform.xy(tr, y, x)
    lon, lat = Transformer.from_crs(crs, "EPSG:4326", always_xy=True).transform(X, Y)
    ax.set_title(f"{i + 1}: {name}, {100 * s_:.0f}% of the mapped line here detected\ncentre {lat:.5f}, {lon:.5f}", fontsize=10)
handles = [Line2D([0], [0], marker="s", color="w", markerfacecolor="#e05050", markersize=10, label="model detection"),
           Line2D([0], [0], color="#1f5fd6", linewidth=3, label=f"mapped fault, detected (within {NEAR_M:g} m)"),
           Line2D([0], [0], color="#ff8c00", linewidth=3, label="mapped fault, missed")]
if other.any():
    handles.append(Line2D([0], [0], color="#b04fd8", linewidth=3, label="other mapped lines (not scored, e.g. probable or possible)"))
fig.legend(handles=handles, loc="upper right", bbox_to_anchor=(0.99, 0.91), fontsize=9, framealpha=0.9)
fig.savefig(out, dpi=110); plt.close(fig)
print(f"wrote {out}")
