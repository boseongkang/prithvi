"""Review cards for geologists (2026-10-21): the model's predictions that sit outside every mapped fault line,
one card per connected blob, for a one key verdict each.

Pipeline: threshold the probability map at exactly AREA % of the valid pixels of DTM (same rule as the scorer),
split the predicted pixels into connected blobs, keep the blobs whose every pixel is farther than FAR_M from any
line of GPKG, rank them by their highest probability, and pick up to N of them at least MIN_SEP_M apart so that
one scarp does not fill the sample with near duplicates. Then for every pick write a card: hillshade from two
light directions (315 and 45 degrees, computed here from the DTM), slope, and the blob with the mapped lines.

Outputs in <out dir>:
  review.csv          one row per card: id, UTM x y, lat lon, area m2, length m, max and mean probability,
                      median slope, distance to the nearest mapped line, and two empty columns for the reviewer:
                      verdict (scarp / terrace_or_stream / road_or_artificial / landslide / unsure) and note
  review_points.gpkg  the same rows as points, to open next to the lidar in QGIS or ArcGIS
  cards/<id>.png      the card
  cards.html          all cards on one page with a satellite link each
Usage (server, <work dir>/utah, fault_env):
    python review_cards.py exp_ens_nohs3/saf_prob.tif ../saf/dtm_box.tif ../saf/saf_eval.gpkg review_saf
Card layout (2026-10-21 v2): every card explains itself for a reader who has not seen the code: numbered panel titles,
a line of explanation under panels 1 and 2, a degree colour bar under the slope panel, a legend under panel 4, a
labelled 100 m bar and a north arrow on every panel, no data drawn in pale beige instead of a flat grey plain, and a
plain language header (centre lat lon, panel size, model score, median slope, area, distance to the nearest fault).
The selection of blobs and the ids are unchanged from v1 (same picks, same c001.. numbering).
Env: ONLY (comma list of ids, e.g. ONLY=c001,c015: draw only these cards and leave review.csv, gpkg and html untouched),
     LABELS (e.g. LABELS="c017=Card 1,c021=Card 2": header name instead of the id), DPI (110),
     AREA (2), FAR_M (25), N (200), MIN_SEP_M (150), MIN_BLOB_PX (40, i.e. 10 m2), CARD_M (150, half width: cards are 300 m),
     SHOW_DTM (DTM used for the card images; default the scoring DTM. Pass the unmasked DTM so the terrain outside the
     mapped area is still drawn for context: SHOW_DTM=../saf/dem_05.tif)
"""
import csv
import os
import sys
from pathlib import Path

import geopandas as gpd
import matplotlib
import numpy as np
import rasterio
from pyproj import Transformer
from rasterio.features import rasterize
from scipy import ndimage as ndi
from shapely.geometry import Point, box

matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

YELLOW, RED, CYAN, NODATA_COL = "#ffe600", "#e03c3c", "#00e5ff", "#f2e6d9"
ONLY = {s.strip() for s in os.environ.get("ONLY", "").split(",") if s.strip()}
LABELS = dict(kv.split("=", 1) for kv in os.environ.get("LABELS", "").split(",") if "=" in kv)
DPI = int(os.environ.get("DPI", "110"))
AREA = float(os.environ.get("AREA", "2"))
FAR_M = float(os.environ.get("FAR_M", "25"))
N = int(os.environ.get("N", "200"))
MIN_SEP_M = float(os.environ.get("MIN_SEP_M", "150"))
MIN_BLOB_PX = int(os.environ.get("MIN_BLOB_PX", "40"))
CARD_M = float(os.environ.get("CARD_M", "150"))
SHOW_DTM = os.environ.get("SHOW_DTM", "")
VERDICTS = "scarp / terrace_or_stream / road_or_artificial / landslide / unsure"

prob_path, dtm_path, gpkg_path, out = sys.argv[1], sys.argv[2], sys.argv[3], Path(sys.argv[4])
(out / "cards").mkdir(parents=True, exist_ok=True)

with rasterio.open(prob_path) as r:
    p = r.read(1).astype(np.float32)
    tr, shape, crs = r.transform, (r.height, r.width), r.crs
with rasterio.open(dtm_path) as r:
    assert (r.height, r.width) == shape, "probability map and DTM grids differ"
    zm = r.read(1, masked=True)
PX = abs(tr.a)
valid = ~np.ma.getmaskarray(zm) & np.isfinite(zm.filled(np.nan))
z = zm.filled(np.nan).astype(np.float32)
if SHOW_DTM:
    with rasterio.open(SHOW_DTM) as r:
        assert (r.height, r.width) == shape, "SHOW_DTM grid differs"
        z = r.read(1, masked=True).filled(np.nan).astype(np.float32)       # display only; blobs and slopes still use the scoring grid
g = gpd.read_file(gpkg_path)
if g.crs is not None and crs is not None and g.crs != crs:
    g = g.to_crs(crs)
g = g[g.intersects(box(tr.c, tr.f + tr.e * shape[0], tr.c + tr.a * shape[1], tr.f))]
lines = rasterize(((x, 1) for x in g.geometry if x is not None and not x.is_empty), out_shape=shape, transform=tr, dtype="uint8").astype(bool) if len(g) else np.zeros(shape, bool)
dist = ndi.distance_transform_edt(~lines) * PX if lines.any() else np.full(shape, np.inf, np.float32)

# exact AREA % of the valid pixels, strictly above the k-th largest value (ties left out; cards do not need the fill)
pv = p[valid]
k = int(round(len(pv) * AREA / 100))
t = float(np.partition(pv, len(pv) - k)[len(pv) - k])
pred = (p > t) & valid
lab, n = ndi.label(pred)
idx = np.arange(1, n + 1)
area_px = ndi.sum(np.ones(shape, np.uint8), lab, idx)
dmin = ndi.minimum(dist, lab, idx)
pmax = ndi.maximum(p, lab, idx)
pmean = ndi.mean(p, lab, idx)
gy, gx = np.gradient(np.nan_to_num(z, nan=float(np.nanmedian(z))), PX)
slope = np.degrees(np.arctan(np.hypot(gx, gy)))
smed = ndi.median(slope, lab, idx)
cy, cx = zip(*ndi.center_of_mass(pred, lab, idx)) if n else ([], [])
cy, cx = np.array(cy), np.array(cx)
far = (dmin > FAR_M) & (area_px >= MIN_BLOB_PX)
near = (dmin <= FAR_M) & (area_px >= MIN_BLOB_PX)
print(f"threshold {t:.4f} at {AREA:g}% area | blobs {n}: {int(far.sum())} farther than {FAR_M:g} m from every line "
      f"({100 * area_px[far].sum() / max(area_px.sum(), 1):.1f}% of the predicted area), {int(near.sum())} near a line, "
      f"{int(n - far.sum() - near.sum())} below {MIN_BLOB_PX} px", flush=True)

# rank by confidence, keep picks MIN_SEP_M apart
order = [j for j in np.argsort(-pmax) if far[j]]
picks = []
for j in order:
    if all(np.hypot(cy[j] - cy[i], cx[j] - cx[i]) * PX >= MIN_SEP_M for i in picks):
        picks.append(j)
    if len(picks) >= N:
        break
print(f"{len(picks)} cards (ranked by max probability, at least {MIN_SEP_M:g} m apart)", flush=True)


def hillshade(zz, az_deg):
    gy_, gx_ = np.gradient(np.nan_to_num(zz, nan=float(np.nanmedian(zz))), PX)
    sl = np.arctan(np.hypot(gx_, gy_)); asp = np.arctan2(-gx_, gy_)
    az, alt = np.radians(az_deg), np.radians(45)
    hs = np.sin(alt) * np.cos(sl) + np.cos(alt) * np.sin(sl) * np.cos(az - asp)
    return np.where(np.isfinite(zz), hs, np.nan)                 # no data stays blank instead of a flat grey plain


GREY = matplotlib.colormaps["gray"].copy(); GREY.set_bad(NODATA_COL)
VIR = matplotlib.colormaps["viridis"].copy(); VIR.set_bad(NODATA_COL)
OUTLINE = [pe.withStroke(linewidth=3, foreground="black")]
to_ll = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
h = int(CARD_M / PX)
rows, html = [], ["<html><head><meta charset='utf-8'><title>review cards</title></head><body>",
                  f"<h2>{prob_path}: predictions outside the mapped faults ({FAR_M:g} m), {len(picks)} cards</h2>",
                  f"<p>Verdicts: {VERDICTS}. Every card explains its own panels and colours.</p>"]
for rank, j in enumerate(picks, 1):
    cid = f"c{rank:03d}"
    if ONLY and cid not in ONLY:
        continue
    iy, ix = int(round(cy[j])), int(round(cx[j]))
    y0, y1 = max(iy - h, 0), min(iy + h, shape[0]); x0, x1 = max(ix - h, 0), min(ix + h, shape[1])
    zz = z[y0:y1, x0:x1]
    nod = ~np.isfinite(zz)
    sl_ = np.where(nod, np.nan, slope[y0:y1, x0:x1])
    hs315 = hillshade(zz, 315)
    wm, hm = (x1 - x0) * PX, (y1 - y0) * PX
    X, Y = rasterio.transform.xy(tr, cy[j], cx[j])
    lon, lat = to_ll.transform(X, Y)
    fig, ax = plt.subplots(1, 4, figsize=(17, 6.2))
    fig.subplots_adjust(left=0.01, right=0.99, top=0.80, bottom=0.17, wspace=0.04)
    ax[0].imshow(hs315, cmap=GREY)
    ax[0].set_title("1. Shaded relief\nlight from the northwest (315°)", fontsize=10)
    ax[1].imshow(hillshade(zz, 45), cmap=GREY)
    ax[1].set_title("2. Same terrain, not rotated\nlight from the northeast (45°)", fontsize=10)
    im = ax[2].imshow(sl_, cmap=VIR, vmin=0, vmax=40)
    ax[2].set_title("3. Slope from the lidar, no lighting\n(steepness of the ground at each point)", fontsize=10)
    ax[3].imshow(hs315, cmap=GREY)
    other_ = pred[y0:y1, x0:x1] & (lab[y0:y1, x0:x1] != idx[j])
    ax[3].imshow(np.ma.masked_where(~other_, np.ones_like(zz)), cmap=ListedColormap([RED]), alpha=0.6)
    ax[3].imshow(np.ma.masked_where(lab[y0:y1, x0:x1] != idx[j], np.ones_like(zz)), cmap=ListedColormap([YELLOW]), alpha=0.95)
    if lines[y0:y1, x0:x1].any():
        ax[3].contour(lines[y0:y1, x0:x1], levels=[0.5], colors=CYAN, linewidths=1.2)
    else:                                   # the nearest fault can lie outside the view (long blobs, far blobs)
        ax[3].text(0.5, 0.97, f"No mapped fault in this view\n(nearest is {round(float(dmin[j]), 1):.0f} m from the yellow area)",
                   transform=ax[3].transAxes, ha="center", va="top", fontsize=9, color="black",
                   bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="none", alpha=0.85))
    ax[3].set_title("4. Model output on panel 1", fontsize=10)
    for a in ax:
        a.set_xticks([]); a.set_yticks([])
        yb = zz.shape[0] - 10
        a.plot([6, 6 + 100 / PX], [yb, yb], color="black", linewidth=5, solid_capstyle="butt")
        a.plot([6, 6 + 100 / PX], [yb, yb], color="white", linewidth=3, solid_capstyle="butt")
        a.text(6 + 50 / PX, yb - 8, "100 m", color="white", fontsize=9, fontweight="bold", ha="center", va="bottom", path_effects=OUTLINE)
        a.annotate("", xy=(zz.shape[1] - 18, 8), xytext=(zz.shape[1] - 18, 48),
                   arrowprops=dict(arrowstyle="-|>", color="white", linewidth=2, path_effects=OUTLINE))
        a.text(zz.shape[1] - 18, 54, "N", color="white", fontsize=10, fontweight="bold", ha="center", va="top", path_effects=OUTLINE)
    # explanations under the panels
    ax[0].text(0.5, -0.04, "Bright slopes face the light, dark slopes face away.\nFeatures parallel to the light show weakly.",
               transform=ax[0].transAxes, ha="center", va="top", fontsize=8.5)
    ax[1].text(0.5, -0.04, "Computed from the same elevation data with\nonly the light direction changed.",
               transform=ax[1].transAxes, ha="center", va="top", fontsize=8.5)
    cax = ax[2].inset_axes([0.08, -0.10, 0.84, 0.045])
    cb = fig.colorbar(im, cax=cax, orientation="horizontal", ticks=[0, 10, 20, 30, 40])
    cb.ax.set_xticklabels(["0° flat", "10°", "20°", "30°", "40° or steeper"], fontsize=8.5)
    hand = [Patch(facecolor=YELLOW, edgecolor="none", label=f"this card's detection (over {FAR_M:g} m from any mapped fault)"),
            Patch(facecolor=RED, alpha=0.6, edgecolor="none", label="other detections by the model"),
            Line2D([0], [0], color=CYAN, linewidth=2, label="mapped faults (expert mapping)")]
    if nod.any():
        hand.append(Patch(facecolor=NODATA_COL, edgecolor="grey", label="no data (outside the lidar or the mapped area)"))
    ax[3].legend(handles=hand, loc="upper center", bbox_to_anchor=(0.5, -0.02), fontsize=8.5, frameon=False, handlelength=1.5)
    row = {"id": cid, "x": round(X, 1), "y": round(Y, 1), "lat": round(lat, 6), "lon": round(lon, 6),
           "area_m2": round(float(area_px[j]) * PX * PX, 1), "length_m": round(float(np.sqrt(12 * np.linalg.eigvalsh(np.cov(np.argwhere(lab == idx[j]).T * PX))[-1])) if area_px[j] > 2 else 0.0, 1),
           "max_prob": round(float(pmax[j]), 3), "mean_prob": round(float(pmean[j]), 3),
           "slope_med_deg": round(float(smed[j]), 1), "dist_line_m": round(float(dmin[j]), 1), "verdict": "", "note": ""}
    rows.append(row)
    title = (f"{cid} | prob max {row['max_prob']:.2f} | slope {row['slope_med_deg']:.0f} deg | area {row['area_m2']:.0f} m2 | "
             f"nearest mapped line {row['dist_line_m']:.0f} m | {lat:.5f}, {lon:.5f}")
    lat_s = f"{abs(lat):.5f}° {'N' if lat >= 0 else 'S'}"; lon_s = f"{abs(lon):.5f}° {'W' if lon < 0 else 'E'}"
    fig.text(0.5, 0.965, f"{LABELS.get(cid, cid)}   centre {lat_s}, {lon_s}   (each panel {wm:.0f} m by {hm:.0f} m, north up)",
             ha="center", fontsize=12, fontweight="bold")
    fig.text(0.5, 0.915, f"Yellow detection: model score {row['max_prob']:.2f} on a 0 to 1 scale, median slope {row['slope_med_deg']:.0f}°, "
             f"area {row['area_m2']:.0f} m², {row['dist_line_m']:.0f} m from the nearest mapped fault", ha="center", fontsize=10.5)
    fig.savefig(out / "cards" / f"{cid}.png", dpi=DPI); plt.close(fig)
    url = f"https://www.google.com/maps/@{lat:.6f},{lon:.6f},300m/data=!3m1!1e3"
    html.append(f"<h3>{title}</h3><p><a href='{url}'>satellite view</a></p><img src='cards/{cid}.png' width='1200'>")
if ONLY:                                  # partial run: only the card images, the full table and page stay as they were
    print(f"wrote {len(rows)} cards to {out}/cards ({', '.join(r_['id'] for r_ in rows)})")
    sys.exit(0)
html.append("</body></html>")
(out / "cards.html").write_text("\n".join(html))
with open(out / "review.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()) if rows else ["id"])
    w.writeheader(); w.writerows(rows)
if rows:
    gpd.GeoDataFrame(rows, geometry=[Point(r_["x"], r_["y"]) for r_ in rows], crs=crs).to_file(out / "review_points.gpkg", driver="GPKG")
print(f"wrote {out}/review.csv, {out}/review_points.gpkg, {len(rows)} cards, {out}/cards.html")
