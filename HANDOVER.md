# Handover: how the fall 2026 pipeline works and how to recreate it

One document for whoever continues this project. It is written for a reader with a machine learning
background and explains how the training patches are made, why they are made that way, how the model is
trained on them, and which commands recreate each step. It covers the final recipe only.

* Results: [README.md](README.md)
* Every experiment with the rule that decided it: [fall2026/EXPERIMENTS.md](fall2026/EXPERIMENTS.md)
* Index of all scripts: [fall2026/README.md](fall2026/README.md)

Written in December 2026, at the end of the fall 2026 work.

## Summary

* **Data.** Elevation rasters with 0.5 m cells (lidar) and fault lines mapped by people. Precise labels come
  from Utah (public) and from one California fault (unpublished). Coarse labels, accurate to about 10 m,
  come from California (public source, not redistributable).
* **Patches.** 512 by 512 cells (256 m) with a stride of 256, five terrain channels scaled to 0 to 1 per
  mosaic. A mapped line becomes a band 5 m wide. A patch that touches a line of an uncertain class is
  dropped. Of the patches without a line, 30% are kept.
* **Split.** By fault section in Utah and by fault zone in California, with guard distances of 500 m and
  1 km. Test areas are never cut into patches.
* **Model.** U-Net with a ResNet34 encoder, ImageNet start, 24.5 M parameters, two output heads. Head 1
  learns the precise labels and makes the predictions. Head 2 learns the coarse labels. The hillshade
  channel is set to a constant.
* **Training.** 12 epochs of 600 steps, 8 precise and 8 coarse patches per step, patches with a line drawn
  15 times as often. Weighted cross entropy plus Tversky plus clDice, AdamW with a cosine schedule,
  averaged weights. The checkpoint is the epoch with the best validation score. Three seeds, probability
  maps averaged.
* **Scoring.** Whole regions, exactly the top 2% of the cells, completeness and correctness within 10 m.
* **To recreate.** Section 13 gives the commands. The reported models also need the unpublished patches of
  one fault (section 13.8).
* **Open issues.** Section 15.

**How to read the reasons.** Every design choice below carries one of three labels.

| Label | Meaning |
|---|---|
| measured | an experiment of this project supports the choice |
| inherited | carried over from the first model of the project and not tested again |
| default | a value that was set once and never tuned |

The measured choices are the split, the backbone, the second head, the constant hillshade, the length of a
run, the checkpoint rule and the metric. Most data and sampling settings are inherited or default.

## Contents

1. [The problem in machine learning terms](#1-the-problem-in-machine-learning-terms)
2. [Pipeline at a glance](#2-pipeline-at-a-glance)
3. [Environment and folder layout](#3-environment-and-folder-layout)
4. [Data sources](#4-data-sources)
5. [Step 1: terrain channels](#5-step-1-terrain-channels)
6. [Step 2: patches](#6-step-2-patches)
7. [Step 3: splits and leakage control](#7-step-3-splits-and-leakage-control)
8. [The three patch sets of the final recipe](#8-the-three-patch-sets-of-the-final-recipe)
9. [Step 4: model](#9-step-4-model)
10. [Step 5: training](#10-step-5-training)
11. [Step 6: prediction and seed ensemble](#11-step-6-prediction-and-seed-ensemble)
12. [Step 7: scoring](#12-step-7-scoring)
13. [Recreate it: commands in order](#13-recreate-it-commands-in-order)
14. [What was tried and not kept](#14-what-was-tried-and-not-kept)
15. [Known weaknesses and open questions](#15-known-weaknesses-and-open-questions)
16. [Glossary for a machine learning reader](#16-glossary-for-a-machine-learning-reader)

## 1. The problem in machine learning terms

**Task.** Binary segmentation of thin lines. The input is an image with five channels, all computed from
one elevation raster with 0.5 m cells. The output is, for every cell, the probability that a mapped fault
line passes there. A fault scarp is the step that an earthquake leaves in the ground. In the input it is a
narrow band where the slope changes.

**What makes it hard.**

| Property | Size of the problem | Source |
|---|---|---|
| Few precise labels | 1,574 Utah patches and 199 patches of one California fault contain a mapped line | training log |
| Position noise in the labels | Utah lines sit a median 5.0 m from the slope break, California lines are accurate to about 10 m | EXPERIMENTS.md, section 9 |
| Incomplete labels | maps miss scarps, so some background cells are positives. The share is unknown without an expert | |
| Class imbalance | a straight line across a 256 m patch covers about 2% of its cells, and most patches have no line | geometry of the mask |
| Distribution shift | the model must work in a region it has never seen. Scores inside the training area and in held out regions move in opposite directions | EXPERIMENTS.md, section 3 |

**Where the final recipe stands** (public test regions, metric in section 12, values in percent).

| | Utah C | California test |
|---|---|---|
| Single models, 5 seeds, completeness, mean (standard deviation) | 55.7 (4.0) | 39.4 (4.0) |
| Final model (mean probability map of seeds 42 to 44), completeness | 58.5 | 37.9 |
| Final model, correctness | 21.0 | 14.7 (6.6 to 21.7 over the six test mosaics, section 12) |
| Slope break rule with no learning, completeness and correctness | 62.8 and 4 to 6 | |

## 2. Pipeline at a glance

| Step | What happens | Scripts | Output |
|---|---|---|---|
| 0 | Download 0.5 m elevation rasters along the mapped faults and mosaic them | `utah_sections.py`, `download_utah_dtm.py`, `cgs_ap_traces.py`, `cgs_lidar_coverage.py`, `ot_download.py` | one GeoTIFF per mosaic |
| 1 | Compute the terrain channels of every mosaic | `make_channels.py` | six rasters per mosaic |
| 2 | Cut patches and burn the mapped lines into masks | `make_patches_utah_all.py`, `make_patches_california.py` | memory mapped arrays |
| 3 | Split by fault section or fault zone, with guard distances | the same two scripts | `train_*` and `val_*` arrays |
| 4, 5 | Train a ResNet34 U-Net with two heads, one run per seed | `unet_models.py`, `train_dino_next.py`, queue `run_queue_b5.sh` | `exp_<name>/best.pth` |
| 6 | Predict whole regions with a sliding window, average the seeds | `predict_region_v8.py`, `ensemble_maps.py` | probability GeoTIFF per region |
| 7 | Score at a fixed area budget | `gc_class_recall.py` | completeness, correctness |

To see every step on one real patch, run `explain_pipeline.py`. It writes twelve figures that follow one
public Utah patch from the stored elevations to the probability map.

## 3. Environment and folder layout

**Software.** Python 3 with the packages in `fall2026/requirements.txt` (PyTorch, `transformers` for the
ResNet34 weights, `rasterio`, `geopandas`). That file lists the packages without versions. The exact
versions of the training environment were saved with `pip freeze` in December 2026. That list is kept with
the backup of the checkpoints, outside the repository.

**Hardware used.** One NVIDIA GB10 machine (ARM CPU, about 120 GB of memory shared between CPU and GPU).
Training uses bfloat16 autocast. One seed of the final recipe is 12 epochs of 600 steps with 16 patches of
512 by 512 cells per step. Training one seed took 101 and 104 minutes in two control runs (about 8.5
minutes per epoch) and 155 to 368 minutes in the five runs of the final recipe, which does the same amount
of computation (times from the training logs). The record names the cause for the first three of those
runs: other jobs were using the machine. The final evaluation and the scoring come on top. Because the
memory is shared, all patch arrays are memory mapped, labels included.

**Folder layout.** The scripts use relative paths and sit next to the data. Copy the scripts of
`fall2026/` into `utah/` and `california/`, and run each one from the folder named in its header.

```
<work dir>/
  utah/                          Utah data, all training and scoring runs
    utah_ri280_10k.gpkg          Utah fault lines (not in the repository)
    utah_corridor.gpkg           written by utah_sections.py
    ugrc/mosaic/<Section>_<k>.tif        0.5 m elevation, one file per request tile
    ugrc/ch/<Section>_<k>/               channel rasters of that mosaic
    pilot_c/output_be.tif, pilot_c/ch/   Utah C, the held out test box
    pilot_b/output_be.tif, pilot_b/ch/   Utah B, a box inside the training area
    patches_utahW_p512/                  Utah patch arrays
    exp_<name>/                          one folder per run: best.pth, snap_epNN.pth, test_results.json, *_prob.tif
  california/
    cgs_ap_traces.gpkg           California fault lines (must stay out of any public repository)
    ot_mosaic/<dataset>_<cell>.tif       0.5 m elevation
    ot_ch/<dataset>_<cell>/              channel rasters
    patches_ca_p512/                     coarse label patch arrays
    patches_ca/ca_test_mosaics.csv       list of the test mosaics, read by eval_california.sh
  patches_wgf_p512/              patches of the first training fault (unpublished labels)
  garlock_ground/, patches_wgf_v5/, garlock_central/, saf/     unpublished inputs of that fault and of two private test blocks
```

**Three things the scripts assume.**

1. They are started from `<work dir>/utah` or `<work dir>/california`, as their headers say.
2. The queue `run_queue_b5.sh` stops unless the `python` on the path belongs to an environment whose path
   contains `fault_env`. Name the environment that way or edit that line.
3. The first training run downloads `microsoft/resnet-34` from Hugging Face. After that it is cached.

## 4. Data sources

| Data | Role | How it gets here | In the repository |
|---|---|---|---|
| Utah lidar, 0.5 m bare earth DTM (State of Utah, 2013 to 2014 Wasatch Front) | terrain for training and for the Utah test | `download_utah_dtm.py` for the tiles along the faults. The boxes B and C were downloaded from OpenTopography as `output_be.tif` | no, scripts only |
| Utah fault lines (Utah Geological Survey, mapping of RI-280) | precise labels | exported from the Utah Quaternary Faults layer to `utah_ri280_10k.gpkg` | no |
| California lidar, 0.5 m bare earth (OpenTopography) | terrain for the coarse labels and for the California test | `cgs_lidar_coverage.py`, `ot_download.py` | no, scripts only |
| California fault lines (California Geological Survey, Alquist-Priolo fault traces) | coarse labels and test labels | `cgs_ap_traces.py` | no, redistribution is not allowed |
| Expert mapping of one California fault and of two test blocks | precise labels of 256 training patches, two private tests | from the project advisors | no, unpublished |

Links are in the data sources section of [README.md](README.md). The Utah Quaternary Faults layer is at
https://gis.utah.gov/products/sgid/geoscience/quaternary-faults/.

**Gaps in this step.**

* No script makes `utah_ri280_10k.gpkg`. It holds the lines of the Utah Quaternary Faults layer with
  `MappedScale` 1:10,000. The scripts read the columns `MappingConstraint` (the confidence class),
  `SectionName` and `FaultZone`. The exact export query was not recorded, so keep the file that was used.
* `download_utah_dtm.py` needs the tile index `ugrc/WasatchFront_LiDAR_2013_2014_2000m_DEMs_Index.shp` of
  the same lidar project. No script downloads it.
* The boxes are 5 km by 10 km in EPSG:26912. Utah C is x 420000 to 425000, y 4540000 to 4550000. Utah B is
  x 435000 to 440000, y 4470000 to 4480000 (`utah_boxes.py`).

## 5. Step 1: terrain channels

`make_channels.py` computes six rasters from one elevation raster. Slope, aspect and hillshade use the
Horn 3 by 3 gradient, with the same formulas as `gdaldem`. A cell is nodata when any cell of its 3 by 3
window is nodata.

| Raster | Definition | Model channel |
|---|---|---|
| hillshade | light from azimuth 315°, altitude 45°, byte 1 to 255 | 0 |
| slope | degrees | 1 |
| aspect_sin | sine of the downslope direction, the east component | 2 |
| aspect_cos | cosine of the downslope direction, the north component | 3 |
| roughness | maximum minus minimum elevation in the 3 by 3 window | 4 |
| aspect | degrees clockwise from north, only used to make the two rasters above | not an input |

**Why these five.** Inherited from the first model. Later measurements on a finished model (EXPERIMENTS.md,
section 6) show what each one is worth: replacing a channel by its mean changed completeness on Utah C by
−27.4 for slope, −12.6 for hillshade, −4.5 for aspect and −1.5 for roughness. Slope is the main channel and
roughness is not used.

**Why the hillshade channel is now a constant.** Measured. The model read the hillshade as a cue tied to
the fixed light direction. With the hillshade recomputed for light from the east, completeness on Utah C
fell from 51.1 to 8.7. Hillshade is a fixed function of slope and aspect, so it adds no information. The
final recipe overwrites channel 0 with 0.5 in training and prediction (`DROP_HS=1`). The arrays on disk
still hold the hillshade.

**Why aspect is stored as sine and cosine.** The two values form a vector, so a flip or a rotation of a
patch has to transform them too. Before the augmentation did this, a flipped or rotated patch carried
aspect values that no longer matched its terrain. The fix (`AUG_ASPECT=1`) raised Utah C from 38.7 to 47.7
with one seed of the earlier backbone. Measured, one seed.

`python make_channels.py check` recomputes Utah C and compares it with the existing rasters in
`pilot_c/ch`, which were made with `gdaldem`.

## 6. Step 2: patches

`make_patches_utah_all.py` and `make_patches_california.py` share the same rules.

1. **Normalize.** For every mosaic and channel, the 1st and 99th percentile are taken from 200 random rows
   (seed 42). Values are clipped to that range and scaled to 0 to 1. Invalid cells become 0.
2. **Burn the labels once per mosaic.** Lines of the positive class are buffered by 2.5 m and rasterized,
   which gives a band 5 m wide. Lines of every other class are buffered by 10 m and form an ignore zone.
3. **Slide a window** of 512 cells with a stride of 256 cells. A window is dropped when it touches the
   guard zone of a test area (section 7), when fewer than 95% of its cells are valid, when it touches the
   ignore zone, or when its centre falls into a 128 m map cell that already holds a patch.
4. **Subsample the background.** Every window with a positive cell is kept. Of the windows without one,
   30% are kept in training and 10% in validation.
5. **Write arrays** that the trainer memory maps.

```
patches_utahW_p512/
  train_images.npy   (N, 5, 512, 512)   values 0 to 1, float16 after to_fp16.py
  train_cert.npy     (N, 512, 512)      uint8, 1 inside the band of a precise label
  train_appr.npy     (N, 512, 512)      uint8, 1 inside the band of a coarse label
  val_images.npy, val_cert.npy, val_appr.npy
  patches.csv        split, section or zone, mosaic, x, y, centre, fault flag. Rows of one split are in array order
```

One patch takes 3 MiB (float16 images and two masks).

**The choices and their reasons.**

| Choice | Value | Reason | Label |
|---|---|---|---|
| Cell size | 0.5 m | the resolution of the lidar products. California mosaics that are not metric with 0.5 m cells are skipped | default, 1 m was never compared |
| Patch size | 512 cells, 256 m | more context than the 128 m of the first model. In October it gave the best score on the first training fault, with a single seed at 256 m. On Utah C the two sizes were within the seed spread (EXPERIMENTS.md, section 1) | measured weakly, not repeated with the U-Net |
| Stride | half a patch | a location appears in up to four patches | default |
| Normalization | 1 to 99 percentile per mosaic, linear | the same rule is applied to a region at prediction time. One check on an early model: predicting Utah C with the percentiles of the training box instead of its own changed the share of line cells detected within 10 m from 12.6% to 12.3% | inherited, one check |
| Label band | line buffered 2.5 m | | inherited, not tuned |
| Positive class in Utah | "Well Constrained" only | the class tied to the terrain: 62.3% of its stations show a clear slope break, against 41.3% for control lines moved by 100 m | measured (label quality) |
| Positive class in California | "Accurately Located" only, stored in the coarse mask | 44.0% of stations show a clear slope break (control 20.5%), and positions are accurate to about 10 m, so these lines never enter the precise mask | measured (label quality) |
| Other line classes | the whole patch is dropped | these are real faults with an uncertain position. As background they would teach the model that a scarp is background, and as positives they would add position noise. A variant that keeps such patches and masks a band around those lines (`make_patches_utah_bands.py`) was run once in early October, together with another change, and showed no gain on Utah C | reasoning plus one early run |
| Valid cells | at least 95% | | default |
| Background patches | 30% kept in training, 10% in validation | keeps the arrays small. The sampler changes the balance again during training | inherited |
| Duplicates | one patch per 128 m map cell | mosaics overlap where corridors meet | by construction |
| Storage | float16 images, uint8 masks, memory mapped | 42,888 California patches do not fit in memory next to the GPU | measured (out of memory) |

**The label a model sees is wider than the stored band.** The trainer blurs the stored 5 m band with a
Gaussian (sigma 3 cells) whose peak is 1 and clips the result to 1. Neighbouring cells of the band add up,
so the result is flat: the target is 1 out to about 5.5 m from the line, 0.83 at 6.0 m, 0.34 at 6.5 m and
0.01 at 8 m. The model is trained to answer with a band about 11 m wide. See section 15.

## 7. Step 3: splits and leakage control

**The unit of the split is a fault section (Utah) or a fault zone (California), never a patch or a random
block.** Measured. Neighbouring patches overlap by half and adjacent ground looks alike, so a model can
score well next to its training patches without having learned anything that transfers. The backbone
comparison shows it: the frozen backbone scored 72.8 on Utah B, inside the training area, and 42.4 on
Utah C. The U-Net with a random start scored 51.0 and 52.1. A score inside the training area ranks the
three backbones in the reverse order of the held out score.

| | Utah | California |
|---|---|---|
| Test | sections Weber and Nephi | zones Hayward, Owens Valley and Elsinore |
| Validation | sections Malad City and Clarkston Mountain | zones Calaveras and Panamint Valley |
| Training | every other section | every other zone |
| Guard | patches within 500 m of the corridor of a test section are dropped | patches within 1 km of any line of a test zone are dropped |
| Set by | `TEST`, `VAL`, `GUARD_M` of `make_patches_utah_all.py` | `TEST`, `VAL`, `GUARD_M` of `make_patches_california.py` |

Test sections and zones are never cut into patches. They are scored as whole maps. The guard distances are
defaults.

**Two private test blocks are also kept out of the coarse pool.** One through `EXCLUDE_3310` when the
California patches are made. Its coordinates are not published, so the default is empty. The copies of
`make_patches_california.py` and `ot_download.py` that ran on the lab machine carry the box as their
default. They are kept with the backup of the checkpoints, outside the repository. The other at
training time through `patches_ca_p512/exclude_gc.npy`, written by `ca_exclude_box.py`: 252 patches inside
the block and 97 within 1 km of it, 349 in all.

**What each region was used for.**

| Region | Use |
|---|---|
| Utah training sections, California training zones, the first training fault | training |
| Utah validation sections, validation blocks of the first training fault | choice of the checkpoint inside one run |
| Utah C, a box in the Weber section, about 23 km of lines | test. Also used to choose between recipes, so it is not a blind test |
| California test, six mosaics, 78.7 km of lines | test. Also used to choose between recipes |
| Nephi section | held out like Weber. No score on it is in the record, so it never influenced a choice. Whether the lidar covers it was not checked |
| California validation zones | their patches are written, but the final recipe does not read them |

## 8. The three patch sets of the final recipe

| Folder | Labels | Mask | Training patches (with a line) | Validation patches | Size on disk |
|---|---|---|---|---|---|
| `utah/patches_utahW_p512` | Utah, "Well Constrained" | precise | 11,091 (1,574) | 1,264 | 37 GB |
| `patches_wgf_p512` | one California fault, unpublished expert mapping with a certain and an approximate class | precise and coarse | 256 (199) | 26, plus 46 test patches | small |
| `california/patches_ca_p512` | California, "Accurately Located" | coarse | 42,888 in the folder, 42,539 used (15,452) | written, not read | 132 GB |

The counts are printed by the trainer at the start of every run (section 13.6). The patches of the first
training fault come from `make_patches_wgf_big.py`, which splits that area into blocks of 512 m and assigns
70% of the blocks to training, 15% to validation and 15% to test.

## 9. Step 4: model

`unet_models.py`, class `UNetR34`, 24.49 M parameters, all trained.

| Part | Definition |
|---|---|
| Input scaling | inside the model: channel 0 is shifted by 0.449 and divided by 0.226, the other channels by 0.5 and 0.25. These constants are assumptions, not statistics of the data |
| Encoder | ResNet34 from `microsoft/resnet-34` (ImageNet), 21.29 M parameters. The first convolution takes 5 channels: the pretrained filters are summed onto channel 0 and the other channels start near zero |
| Decoder | U-Net: bilinear upsampling, skip connection, two 3 by 3 convolutions with batch normalization, at strides 16, 8 and 4, then two more steps to full resolution without skips |
| Detail stem | three 3 by 3 convolutions with 32 channels on the raw input at full resolution, concatenated with the decoder output |
| Head 1 (index 0 in the code) | two 3 by 3 convolutions and a 1 by 1 convolution. Trained on the precise labels. The only head used for prediction |
| Head 2 (index 1) | the same shape. Trained on the coarse labels |

**Why a U-Net that is trained end to end.** Measured. Against a frozen DINOv2 with a small trained branch,
the U-Net was 7 to 10 points higher on Utah C and 6 to 7 points higher on California (3 seeds each).

**Why the ImageNet start.** Measured, weakly. Random and ImageNet starts tie on the two public regions.
ImageNet was kept because it was better and more stable on a third test block. With the hillshade channel
constant, the pretrained filters of the first layer no longer act (section 15).

**Why two heads.** Measured. The California lines are too coarse to be mixed into the precise target
(+0.7 on California, no gain). On a second head of the shared network they raised California from 31.1 to
37.1 with Utah C unchanged. The design follows Luo and Yang (ECCV 2020). The two arms also differ in the
amount of coarse data, 4,000 against 42,539 patches, so the head is not the only difference.

**Not measured.** The detail stem was carried over from the first model and never removed to see what it
adds.

## 10. Step 5: training

`train_dino_next.py` reads its settings from environment variables. The final recipe is the block of
`run_queue_b5.sh`. The trainer and the predictor keep the names of the first model: `train_dino_next.py`
trains the U-Net when `ARCH=unet_r34`, and `predict_region_v8.py` predicts with it.

| Setting | Value | Variable | Label |
|---|---|---|---|
| Model | ResNet34 U-Net, ImageNet start, two heads | `ARCH=unet_r34 UNET_PRETRAINED=1 N_HEADS=2` | measured |
| Hillshade | constant 0.5 | `DROP_HS=1` | measured |
| Batch | 16 patches: 8 precise and 8 coarse | `BATCH_SIZE=16 COARSE_MODE=quota QUOTA_C=0.5` | the share is a default |
| Coarse pool | all patches minus the exclusion list | `COARSE_DIR`, `COARSE_EXCLUDE`, `COARSE_MAX=0` | |
| Length | 12 epochs of 600 steps, 7,200 steps | `FIXED_EPOCHS=12 STEPS=600` | measured |
| Optimizer | AdamW, learning rate 1e-3, encoder 3e-4, weight decay 1e-4 | `ENC_LR_MULT=0.3`, `LR` | default |
| Schedule | linear warmup over 600 steps, then cosine to zero | `WARMUP_STEPS=600` | default |
| Weight averaging | exponential moving average, decay 0.999. The averaged weights are validated and saved | `EMA_DECAY=0.999` | default |
| Oversampling | a patch with a line is drawn with weight 15 | constant `FAULT_OVERSAMPLE` | inherited |
| Loss | weighted cross entropy, Tversky and clDice, see below | constants | inherited |
| Augmentation | flips and rotations by 90° with the aspect vector transformed, light noise | `AUG_ASPECT=1` | measured for the aspect part |
| Validation score | completeness at a 2% area budget within 10 m | `VAL_METRIC=area VAL_AREA=2 SEL_TOL_PX=20` | measured |
| Checkpoint | the epoch with the best harmonic mean of the two validation scores | `SELECT=hmean` | measured |
| Snapshots | every 2 epochs | `SNAP_EVERY=2` | |
| Seeds | 42, 43, 44, later 45 and 46 | `SEED` | |

`VIT_SIZE`, `THRESH_MIN` and `THRESH_MAX` are also set in the queue. The first is ignored by the U-Net. The
other two bound the threshold sweep of the final evaluation, and only the older scorers use its
thresholds.

**Target.** For every row, target = clip(precise mask + 0.6 × coarse mask), blurred as described in
section 6. The weight 0.6 has almost no effect, because the blur of a 5 m band saturates at 1 either way.

**Loss.** One loss over the 16 rows of a batch:

```
loss = BCE(logits, target, pos_weight = 10) + Tversky(prob, target) + 0.5 × clDice(prob, band)
```

* Tversky with a weight of 0.3 on false positives and 0.7 on false negatives, so a miss costs more than a
  false alarm.
* clDice compares soft skeletons, which rewards unbroken lines. `band` is the stored 5 m band, not blurred.
* The logit of a row comes from head 1 when the row is a precise patch and from head 2 when it is a coarse
  patch.

Inherited from the first model. In early October three alternatives were compared with the earlier
backbone on the first training fault (Skeleton Recall instead of clDice, a soft tolerant F1 instead of
clDice, ignore bands around the labels). None moved the score outside the seed range. The numbers are not
published because they were measured on the unpublished mapping. Focal loss was never tried, and the
comparison was not repeated with the U-Net or with the 10 m metric.

**Sampler.** The precise rows are drawn with replacement from one pool, Utah plus the first training
fault, with weight 15 for a patch that contains a line and 1 otherwise. The coarse rows are drawn the same
way from the California pool. With the counts of section 8 this gives:

| Rows | Share |
|---|---|
| Precise half: Utah with a line, Utah background, first fault | 65%, 26%, 8% |
| Coarse half: with a line, background | 90%, 10% |
| Times one precise patch with a line is drawn in a run | about 24 |
| Times one coarse patch with a line is drawn in a run | about 3 |

The trainer prints the same shares, as parts of the whole batch, at the start of a run (section 13.6).

**Why 12 epochs.** Measured. In runs of 40 epochs every arm reached its best validation score at epoch 2
to 4 and then declined while the training loss kept falling. The network memorizes the training area. The
sampler is a likely contributor, since a precise patch with a line is drawn about 24 times in 12 epochs,
but the oversampling weight was never varied.

**Checkpoint choice.** Measured. After every epoch the averaged weights are scored on the validation
patches with the test metric, computed on patches: the threshold is set so that 2% of the validation cells
are predicted, and the score is the share of label cells with a prediction within 10 m. The score of a run is the harmonic
mean over the two precise sources (1,264 Utah patches, 26 patches of the first fault). The best epoch is
saved as `best.pth`. Two facts led here:

* An earlier validation score used a threshold sweep. The best threshold hit the floor of the sweep, and
  later epochs were underrated. A validation metric that has no threshold range cannot fail that way.
* Fixed rules were compared on 5 seeds. The last epoch lowers Utah C by 8.1 and California by 2.0. The
  mean of the maps of epochs 8, 10 and 12 is also lower. The rule stayed.

The selected epochs of seeds 42 to 46 were 10, 2, 3, 10 and 10.

**Final evaluation runs in a second process.** With `SKIP_FINAL_EVAL=1` the training process stops after
the last epoch. A second call with `MAX_EPOCHS=0` loads `best.pth` and writes `test_results.json`. Inside
the training process this step stalled for hours on the shared memory machine. `test_results.json` holds
the configuration of the run, and `predict_region_v8.py` reads the architecture, the number of heads and
the hillshade setting from it.

**Where to look in the code.**

| Place | What it does |
|---|---|
| `FaultPatchDataset.item` in `train_dino_next.py` | reads one patch, builds the target before the blur, augments, sets channel 0 to the constant |
| the sampler block at the start of `main()` | batch composition, prints the expected share of every group |
| the epoch loop of `main()` | head choice per row, blur of the target, loss, weight averaging, validation, checkpoint |
| `area_matched_recall` | the validation score |
| `UNetR34` in `unet_models.py` | the network |

**Reproducibility of a seed.** The seed fixes the initial weights, the sampling and the augmentation.
`cudnn.benchmark` is on and no deterministic flags are set, so on the GPU a retrained seed is not
guaranteed to return the same number. One seed was never trained twice with identical settings, so the
spread at a fixed seed is unknown. Between seeds the standard deviation of the final recipe is 4 to 5
points.

## 11. Step 6: prediction and seed ensemble

`predict_region_v8.py <channel folder> <output prefix> <checkpoint>` writes `<prefix>_prob.tif`.

* The region is normalized with its own 1 to 99 percentiles, the same rule as for the patches.
* Windows of 512 cells with a stride of 256 are predicted and blended with a Hann window. Windows with
  fewer than 5% valid cells are skipped.
* Head 1 only. No test time augmentation by default. With 8 views (`TTA=1`) one seed of the previous
  recipe gained quality on Utah C (19.1 to 21.3) and nothing in completeness (+0.4). It was not adopted.

`ensemble_maps.py <name> <exp> <exp> ...` averages the probability maps of several runs. The final model
is `exp_ens_nohs3`, the mean of the seeds 42, 43 and 44 (measured: Utah C 58.5, California 37.9). The mean
of five seeds was lower (54.2 and 37.3), and averaging percentile ranks instead of probabilities was
lower too.

## 12. Step 7: scoring

`gc_class_recall.py` scores one probability map of a whole region.

1. Keep exactly the top 2% of the valid cells. Ties at the threshold are filled by growing the predicted
   set, not at random.
2. **Completeness** is the share of the cells on the mapped lines of the positive class that have a
   predicted cell within 10 m. It is recall with a tolerance.
3. **Correctness** is the share of predicted cells that have a mapped line of any class within 10 m. It is
   precision with a tolerance.
4. **Quality** is completeness × correctness / (completeness + correctness − completeness × correctness).

"Within 10 m" is a square window of 20 cells in each direction, so the reach is 14 m along a diagonal.

**Why this metric.** Each part answers a failure that was observed.

| Part | Reason | Label |
|---|---|---|
| Fixed area budget | a threshold that each model picks for itself is not comparable between regions, because the probability scale differs | measured |
| 10 m tolerance | the lines sit a median 5 m from the slope break, so a tolerance of 1.5 m mostly measures label error | measured |
| Correctness next to completeness | a rule with no learning reaches 62.8 completeness on Utah C by scattering detections over steep slopes. Its correctness is 4 to 6% | measured |
| 2% | not tuned. The sensitivity table in README.md shows the final model at 1%, 2% and 5% | default |

**California test.** `eval_california.sh` predicts the two mosaics with the most test line length of each
test zone, six in all. The reported number is the mean of the six completeness values weighted by line
length (`b1_extra.sh`).

The correctness of the final model on the six mosaics is 13.4 and 21.7 (Owens Valley), 15.4 and 12.5
(Hayward), 6.6 and 14.5 (Elsinore). With the same weights the mean is 14.7. It is a mean of six ratios,
not one ratio over the pooled area. The values are in the score file `ca_fast.txt` of the reported runs.

**Two baselines to keep next to every model.** The slope break rule (`slope_break_baseline.py`), and the
score on Utah B inside the training area (`indomain_ceiling.sh`), which shows memorization.

## 13. Recreate it: commands in order

Everything in 13.2 to 13.7 except the download scripts, `ca_exclude_box.py` and `make_patches_wgf_big.py`
was run end to end in December 2026 on small synthetic rasters (CPU, random start, a few steps, a stand in
folder for the first training fault) to check that the public scripts work together. Nothing was rerun on
the real data after the October runs.

### 13.1 Environment

```bash
python3 -m venv fault_env && source fault_env/bin/activate
pip install -r fall2026/requirements.txt
```

### 13.2 Utah: terrain, channels, patches

```bash
cd <work dir>/utah
# needed first: utah_ri280_10k.gpkg and ugrc/WasatchFront_LiDAR_2013_2014_2000m_DEMs_Index.shp (section 4)
python utah_sections.py                  # corridor of 1 km around the lines, request tiles
python download_utah_dtm.py plan         # counts only
python download_utah_dtm.py download     # zips into ugrc/zips, can be resumed
python download_utah_dtm.py mosaic       # ugrc/mosaic/<Section>_<k>.tif
python make_channels.py all              # ugrc/ch/<Section>_<k>/
python make_channels.py one pilot_c/output_be.tif pilot_c/ch     # the test box

PATCH=512 python make_patches_utah_all.py count patches_utahW_p512     # counts only
PATCH=512 python make_patches_utah_all.py write patches_utahW_p512
python to_fp16.py patches_utahW_p512/train_images.npy patches_utahW_p512/val_images.npy
```

With the same line file and lidar, the count is 11,091 training patches (1,574 with a line) and 1,264
validation patches.

### 13.3 California: lines, terrain, channels, patches

```bash
cd <work dir>/california
python cgs_ap_traces.py                  # cgs_ap_traces.gpkg
python cgs_lidar_coverage.py             # which 10 km cells have lidar on OpenTopography
python ot_download.py plan               # tiles and size per fault zone, nothing downloaded
python ot_download.py download           # ZONES="..." limits the download
python ot_download.py mosaic             # ot_mosaic/<dataset>_<cell>.tif
for t in ot_mosaic/*.tif; do python make_channels.py one "$t" "ot_ch/$(basename "$t" .tif)"; done

PATCH=512 python make_patches_california.py write patches_ca_p512
python make_patches_california.py count patches_ca     # writes patches_ca/ca_test_mosaics.csv
```

The exclusion list that the trainer expects:

```bash
# with the file of the private block
python ca_exclude_box.py patches_ca_p512 ../garlock_central/garlock_central_expert.gpkg 1000
# without it: an empty list
python -c "import numpy as np; np.save('patches_ca_p512/exclude_gc.npy', np.array([], dtype=np.int64))"
```

The pool of the reported runs held 42,888 patches. A new pool will not match that count exactly: it
depends on which tiles are downloaded, and without the coordinates of `EXCLUDE_3310` the patches near that
block are not removed (section 7 says where they are kept). How many patches that rule removed was not
recorded. The list of the patches of the reported runs is `patches.csv` in each patch folder: split, zone
or section, mosaic, position and fault flag of every patch, 42,888 training rows for California and
11,091 for Utah. Both lists are kept with the backup of the checkpoints, so a new pool can be compared
with them.

### 13.4 The first training fault (needs the unpublished labels)

```bash
cd <work dir>/utah
PATCH=512 python make_patches_wgf_big.py ../garlock_ground ../patches_wgf_p512
python convert_patches.py ../patches_wgf_p512
```

### 13.5 Train one seed

```bash
cd <work dir>/utah
CA=../california/patches_ca_p512
export USE_UTAH=1 SELECT=hmean VIT_SIZE=504 BATCH_SIZE=16 STEPS=600 GARLOCK_DIR=../patches_wgf_p512 \
       UTAH_DIR=patches_utahW_p512 AUG_ASPECT=1 THRESH_MIN=0.01 THRESH_MAX=0.97 \
       NUM_WORKERS=6 WARMUP_STEPS=600 EMA_DECAY=0.999 \
       VAL_METRIC=area VAL_AREA=2 SEL_TOL_PX=20 \
       ARCH=unet_r34 UNET_PRETRAINED=1 ENC_LR_MULT=0.3 \
       COARSE_DIR=$CA COARSE_EXCLUDE=$CA/exclude_gc.npy COARSE_MAX=0 N_HEADS=2 \
       DROP_HS=1 COARSE_MODE=quota QUOTA_C=0.5
export SEED=42
d=exp_new_s$SEED

FIXED_EPOCHS=12 SNAP_EVERY=2 SKIP_FINAL_EVAL=1 OUT_DIR=$d python train_dino_next.py > $d.log 2>&1
FIXED_EPOCHS=0 MAX_EPOCHS=0 NUM_WORKERS=0 SNAP_EVERY=0 INIT= OUT_DIR=$d python train_dino_next.py > $d.eval.log 2>&1
```

The second call is the final evaluation in a fresh process. It writes `$d/test_results.json` with
`best_epoch` −1. The epoch that was selected is the last line with `*saved*` in `$d.log`.

`bash run_queue_b5.sh` runs the same two calls for the seeds 42 to 44 and then scores everything. It
expects the control runs `exp_b3two_s42` to `exp_b3two_s44` and the unpublished folders, and it skips a
seed whose folder is complete. The seeds 45 and 46 were run by `overnight_1022.sh`, which copies this
queue with the seed line changed.

### 13.6 Check the start of the log

The first lines of `$d.log` state what the run reads. For the reported runs:

```
coarse: ../california/patches_ca_p512 42888 patches, excluded 349, using 42539 (15452 fault) | mode quota quota 0.5 | heads 2
patches: train Garlock 256 (199 fault) + Utah 11091 (1574 fault) | val Garlock 26 + Utah 1264 | test Garlock 46
expected batch share: Garlock fault 4%, Garlock bg 0%, Utah fault 33%, Utah bg 13%, coarse fault 45%, coarse bg 5%
sampler: pooled precise 8 + coarse quota 8 per batch, 600 steps per epoch
arch unet_r34 | pretrained True | trainable params: 24.49 M (encoder 21.29 M, lr x0.3) | patch 256 m
schedule: fixed 12 epochs x 600 steps, warmup 600 steps, cosine to 0, no early stop
```

"Garlock" is the name the trainer prints for the first training fault. The lines above are copied from the
log of seed 42, and the logs of the other four seeds hold the same six lines. Other lines of the log are
left out.

### 13.7 Predict, score, ensemble

```bash
# Utah C
PATCH=512 python predict_region_v8.py pilot_c/ch $d/utahC $d/best.pth
DTM=pilot_c/output_be.tif GPKG=utah_ri280_10k.gpkg FIELD=MappingConstraint CLASSES="Well Constrained" \
PROB=utahC_prob.tif python gc_class_recall.py $d

# California test: predict the six mosaics, then score each one at the exact 2% budget
bash eval_california.sh $d 2 512
while read m zone km; do
  DTM=../california/ot_mosaic/$m.tif GPKG=../california/cgs_ap_traces.gpkg FIELD=LINE_TYPE \
  CLASSES="Accurately Located" PROB=ca_${m}_prob.tif OUT=ca_fast.txt python gc_class_recall.py $d
done < $d/ca_eval_list.txt
# California score = mean of the six values weighted by the third column of $d/ca_eval_list.txt

# mean map of three seeds, written to exp_ens_new3 and scored like a model
python ensemble_maps.py ens_new3 exp_new_s42 exp_new_s43 exp_new_s44
DTM=pilot_c/output_be.tif GPKG=utah_ri280_10k.gpkg FIELD=MappingConstraint CLASSES="Well Constrained" \
PROB=utahC_prob.tif python gc_class_recall.py exp_ens_new3
```

`b1_extra.sh` makes the same table for many runs at once. It reads the list of test mosaics from
`exp_wide512a_s42/ca_eval_list.txt` and calls the scorer of a private block, so it only runs where those
exist.

### 13.8 What cannot be recreated from this repository alone

* **The reported models.** Every run reads the patches of the first training fault. They are 2.3% of the
  precise training patches and half of the validation score.
* **A run on public data only was never made.** The trainer has no switch to leave that fault out. It
  needs either a stand in folder in the same format or a small change of `main()`. Both give a model that
  differs from the reported one.
* **The weights** are not in the repository, because they were trained with the unpublished mapping. The
  runs of the final recipe are `exp_b5nohs_s42` to `exp_b5nohs_s46`, the final model is `exp_ens_nohs3`.

## 14. What was tried and not kept

| Tried | Outcome | Where |
|---|---|---|
| Frozen DINOv2 backbone with a small trained branch | 7 to 10 points lower on Utah C, 6 to 7 on California | EXPERIMENTS.md 3 |
| Random start of the U-Net | tie on the public regions | EXPERIMENTS.md 3 |
| Runs of 40 epochs | best epoch 2 to 4, then decline | EXPERIMENTS.md 3 |
| Coarse labels mixed into the precise target | no gain on California | EXPERIMENTS.md 4 |
| Pretraining on the coarse labels, whole network or encoder only | both public scores lower | EXPERIMENTS.md 5 |
| Hillshade as an input | a lighting shortcut | EXPERIMENTS.md 6 and 7 |
| Aspect replaced by the slope weighted gradient | 45.7 against 47.7 on Utah C, one seed | EXPERIMENTS.md 2 |
| Alignment of the coarse labels by a latent shift | stopped, validation collapsed | EXPERIMENTS.md 2 |
| Last epoch, or the mean of late epochs, as the checkpoint | lower on both regions | EXPERIMENTS.md 8 |
| Ensemble of five seeds, ensemble of percentile ranks | lower than the mean of three probability maps | EXPERIMENTS.md 7 |
| Three other losses | no gain beyond the seed range | section 10 |
| Test time augmentation | not adopted | section 11 |

The trainer still holds the switches of the earlier queues (positive unlabeled learning, distillation, a
quota between the two precise sources, ignore bands). They are off in the final recipe.

## 15. Known weaknesses and open questions

**Data and labels**

* **The target is a flat band about 11 m wide,** not a peak on the line. Candidate fix: a target with a
  true Gaussian profile, or a narrower band. Not tested. An earlier note in EXPERIMENTS.md and figure 07 of
  `explain_pipeline.py` gave 6 m, which is the blur of a line one cell wide. Both were corrected in
  December 2026.
* **Gentle slopes are compressed.** With linear scaling, a scarp of 1° to 4° gets about one fifth of the
  contrast of a slope of 20° to 35°. The upper bound of the scaling is the 99th percentile of each mosaic,
  so the same slope gets a different value in a different region. Candidate fix: the square root of slope
  with one fixed scale. Not tested.
* **The inherited settings were never tuned:** label band 2.5 m, blur sigma 3, background share 30%,
  oversampling weight 15, loss weights, learning rate.
* **The California validation patches are unused.**
* **The Utah line file has no script.** The package versions are not in the repository (section 3).

**Model and training**

* **The pretrained first layer is lost.** Its filters sit on the hillshade channel, which is now a
  constant. Candidate fix: place them on the slope channel. Not tested.
* **The checkpoint choice is unstable.** The selected epochs were 10, 2, 3, 10 and 10. Half of the
  validation score comes from 26 patches.
* **The seed standard deviation of the final recipe is 4 to 5 points** and most comparisons have 3 seeds.
  Differences under 5 points are not trusted.
* **Retraining needs the unpublished patches** (section 13.8).

**Evaluation**

* **Utah C and the California test are not blind,** because the recipes were chosen on them. Nephi is the
  one held out section that no score has touched.
* **Correctness is 21% on Utah C and 7 to 22% on the six California test mosaics.** Most of the detected
  area is away from every mapped line. Whether those
  detections are false alarms or scarps that are not mapped can only be decided by an expert.
* **Whether the ranking of the recipes holds at another budget or tolerance was not tested.**

## 16. Glossary for a machine learning reader

| Term | Meaning here |
|---|---|
| DTM, bare earth | elevation raster of the ground with vegetation and buildings removed. The only input |
| Fault scarp | the step in the ground along a fault. The object to detect |
| Hillshade | elevation rendered as a lit surface. A fixed function of slope and aspect |
| Slope break | the place where the slope changes abruptly, for example where a scarp meets the ground below it |
| Mosaic | one GeoTIFF merged from lidar tiles |
| Fault section, fault zone | a named stretch of a fault. The group in the group wise split |
| "Well Constrained", "Accurately Located" | the confidence classes of the two public line files that are used as positives |
| Precise and coarse labels | lines with a median offset of about 5 m from the terrain feature, and lines accurate to about 10 m |
| Completeness, correctness, quality | recall, precision and their combination with a distance tolerance. Names from the road extraction literature (Heipke and others, 1997) |
| Utah B, Utah C | two 5 km by 10 km boxes: B inside the training area, C held out |
| Area budget | the fixed share of cells that every model may predict, 2% |
