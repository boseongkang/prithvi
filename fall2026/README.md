# Fall 2026: U-Net fault scarp detection on 0.5 m lidar

All scripts of the fall 2026 work, 94 files. They sit in one folder because the queue scripts call the
others by name. The results and the reasoning behind each experiment are in [EXPERIMENTS.md](EXPERIMENTS.md),
the summary in the [main README](../README.md). The order in which the scripts are run, from the download
to the scored map, and the reason for every setting are in [HANDOVER.md](../HANDOVER.md).

Every script starts with a docstring or a header comment that states its purpose, its usage and the
environment variables it reads. Paths in those headers are relative to the working folder on the training
server (the scripts next to the data folders).

## Setup

```bash
pip install -r requirements.txt
```

Python 3 with PyTorch, `transformers` (ResNet34 and DINOv2 weights), `rasterio` and `geopandas`.
`fp_audit.py` also needs `pysheds`.

## Public data path

These steps need no unpublished data.

```bash
# Utah lidar (State of Utah, 0.5 m) along the mapped faults
python utah_sections.py
python download_utah_dtm.py plan        # counts only
python download_utah_dtm.py download
python download_utah_dtm.py mosaic

# California fault traces (keep the downloaded file out of the repository)
python cgs_ap_traces.py

# score a probability map on Utah C: exact 2% area budget, completeness within 10 m, correctness
DTM=pilot_c/output_be.tif GPKG=utah_ri280_10k.gpkg FIELD=MappingConstraint CLASSES="Well Constrained" \
PROB=utahC_prob.tif python gc_class_recall.py exp_ens_nohs3

# figures from public Utah data and one probability map
python story_figure.py exp_ens_nohs3/utahC_prob.tif story_fig
FIELD=MappingConstraint CLASSES="Well Constrained" python detection_figure.py \
    exp_ens_nohs3/utahC_prob.tif pilot_c/output_be.tif utah_ri280_10k.gpkg detection_utahC.png
```

The channel rasters, the patches, the training and the scoring are described step by step, with the
commands, in [HANDOVER.md](../HANDOVER.md).

## What needs unpublished data

Every training queue reads the patches of one California fault whose precise labels are unpublished
expert mapping (the folders `patches_wgf_*` and `garlock_ground`), so the reported models cannot be
retrained from this repository alone. Scripts for the two expert mapped test blocks (the folders
`garlock_central` and `saf`) are included as code only. In these scripts the names, coordinates and results
that belong to the unpublished mapping were removed, the file name of the mapping was made neutral
(`garlock_central_expert.gpkg`), and two defaults that held coordinates now have to be given
(`EXCLUDE_3310` in `make_patches_california.py` and `ot_download.py`, `SPLIT_X` in
`make_patches_garlock_central.py`).

## Script index


### 1. Public data: download and terrain channels

| Script | Purpose |
|---|---|
| `utah_sections.py` | Plan the Utah lidar download along the mapped lines, by Wasatch section |
| `utah_boxes.py` | Rank candidate Utah boxes by mapped fault length |
| `download_utah_dtm.py` | Download and mosaic the 0.5 m Wasatch Front DTM tiles |
| `cgs_ap_traces.py` | Download the California fault traces and summarize them (the file must stay out of the repository) |
| `cgs_lidar_coverage.py` | Find where accurately located California traces have high resolution lidar |
| `ot_download.py` | Download OpenTopography bare earth tiles around those traces |
| `make_channels.py` | Compute the five model channels from a DTM |
| `match_channels.py` | Recover how the first channel rasters were computed, by pixel comparison |
| `hs_azimuth_check.py` | Check which light direction a hillshade raster was made with |

### 2. Patches

| Script | Purpose |
|---|---|
| `make_patches_utah_all.py` | Utah patches from every section, split by fault section (the Utah training set) |
| `make_patches_california.py` | California patches split by fault zone (the coarse label pool) |
| `make_patches_utah.py` | Utah patches of one box (first transfer experiment) |
| `make_patches_utah_bands.py` | Utah patches with all three confidence classes |
| `make_patches_wgf_big.py` | Larger patches for the first California training fault (needs unpublished labels) |
| `make_patches_garlock_central.py` | Patches from one half of an expert mapped block (needs unpublished labels, not used in the final recipe) |
| `merge_patches.py` | Merge patch folders into one training set |
| `merge_patches_v2.py` | Identical copy of merge_patches.py |
| `convert_patches.py` | Convert patch archives to arrays that can be memory mapped |
| `to_fp16.py` | Write a half precision copy of a patch array |
| `ca_exclude_box.py` | List the coarse patches that fall inside a held out block plus a buffer |

### 3. Model and training

| Script | Purpose |
|---|---|
| `unet_models.py` | ResNet34 U-Net with a detail stem and optional second head |
| `train_dino_next.py` | Main trainer, called by almost every queue: frozen DINOv2 and U-Net arms, coarse label modes, hillshade option |
| `train_dino_exp.py` | Earlier trainer of the first queues (frozen DINOv2) |
| `train_dino_mix.py` | First version of the mixed training script |
| `fuse_heads.py` | Weight fusion of two models that share a starting point |
| `check_ckpt.py` | Check that a checkpoint loads under the installed library versions |

### 4. Prediction

| Script | Purpose |
|---|---|
| `predict_region_v8.py` | Full map inference for any region and both architectures, with optional test time views |
| `predict_utah_v8_gstats.py` | Earlier copy of the predictor |
| `predict_utah_v8_mac.py` | Earlier copy of the predictor for a laptop |
| `ensemble_maps.py` | Average the probability maps of several seeds into one |

### 5. Scoring

| Script | Purpose |
|---|---|
| `gc_class_recall.py` | The scorer: exact area budget, completeness per line class, correctness and quality |
| `area_match.py` | First version of the area matched comparison on Utah C |
| `ca_area_match.sh` | Area matched comparison on the California test mosaics |
| `eval_utah.py` | Boundary precision, recall and F1 of a probability map against mapped lines |
| `eval_california.sh` | Predict and score the California test zones |
| `eval_garlock_test.py` | Full map score on the test blocks of the first training fault (needs unpublished labels) |
| `eval_garlock_central.sh` | Score checkpoints on an expert mapped block (needs unpublished labels) |
| `eval_segformer.sh` | The same evaluation for SegFormer checkpoints |
| `indomain_ceiling.sh` | Score a model inside the training area with the same metric |
| `b1_extra.sh` | One table per experiment: Utah C, Utah B, California test and the expert block |
| `b0_summary.py` | Mean and spread per arm from the score files |

### 6. Experiment queues (see EXPERIMENTS.md)

| Script | Purpose |
|---|---|
| `run_queue.sh` | First queue: train, predict, score |
| `run_queue_big.sh` | 256 m patches |
| `run_queue_next.sh` | Recipes from the literature, round 1 |
| `run_queue_round2.sh` | Recipes from the literature, round 2 |
| `run_queue_round3.sh` | Extra seeds and positive unlabeled learning |
| `run_queue_utahW.sh` | Training on every Utah section, 128 m patches |
| `run_queue_utahW512.sh` | Training on every Utah section, 256 m patches |
| `run_queue_next2.sh` | Aspect vector augmentation and California patches |
| `run_queue_ca.sh` | California patches rebuilt after a coordinate system fix |
| `run_queue_ca4k.sh` | 4,000 coarse California patches as a second label class |
| `run_queue_grad.sh` | Aspect replaced by the slope weighted gradient |
| `run_queue_align.sh` | Latent shift alignment of the coarse labels |
| `run_queue_bg.sh` | California as background only, new checkpoint rule |
| `run_queue_b0.sh` | B0: backbone comparison, first attempt |
| `run_queue_b1.sh` | B1: backbone comparison with the checkpoint rule fixed, 40 epochs |
| `switch_to_b2.sh` | Stop B1 and start B2 |
| `run_queue_b2.sh` | B2: backbone comparison, 12 epochs |
| `run_queue_b3.sh` | B3: coarse labels, mixed or on a second head |
| `score_b3two_s43.sh` | Recovery of one B3 run whose final evaluation stalled |
| `run_queue_b4.sh` | B4: pretraining on the coarse labels |
| `run_queue_b4r.sh` | B4r: only the encoder taken from that pretraining |
| `run_queue_b5.sh` | B5: hillshade channel set to a constant (final recipe) |
| `overnight_1022.sh` | Snapshot sweep, then seeds 45 and 46 of the final recipe |

### 7. Diagnostics

| Script | Purpose |
|---|---|
| `channel_variants.py` | Altered input folders for the shortcut tests |
| `shortcut_run.sh` | Score finished checkpoints on the altered inputs |
| `shortcut_ledger.py` | Table of the changes per input variant |
| `run_track_a.sh` | Run all shortcut diagnostics |
| `run_track_a_b5.sh` | The same diagnostics on the final recipe |
| `resume_track_a.sh` | Resume the diagnostics after an interruption |
| `check_track_a.py` | Remove half written outputs before a resume |
| `view_test.sh` | Score a model on rotated and flipped terrain |
| `slope_break_baseline.py` | The rule with no learning: strongest slope breaks |
| `slope_strata.py` | Detections and false alarms by slope class |
| `snap_sweep.sh` | Score every saved epoch of the final runs |
| `snap_summary.py` | Summary of the snapshot sweep |
| `snap_rules.sh` | Compare checkpoint rules on saved epochs |
| `rules_summary.py` | Verdict of the checkpoint rule comparison |
| `fn_audit.py` | What the model outputs where it misses a mapped fault |
| `fp_audit.py` | Automatic tags for false alarm regions |
| `shape_filter.py` | Filter detections by shape, without training |

### 8. Label quality

| Script | Purpose |
|---|---|
| `label_quality.py` | Stacked terrain profiles across mapped lines |
| `profile_offset.py` | Offset between a mapped line and the scarp in the terrain |
| `toe_offset.py` | Distance from a mapped line to the nearest slope break |
| `label_ceiling.py` | Best score a perfect model could get against the labels |
| `cgs_label_quality.sh` | Label position check of the California traces |
| `cgs_toe_offset.sh` | Slope break check of the California traces |

### 9. Figures and expert review

| Script | Purpose |
|---|---|
| `explain_pipeline.py` | Twelve figures that follow one public Utah patch through the pipeline |
| `story_figure.py` | Profile, mapped traces and detections of one window (the figure in the main README) |
| `detection_figure.py` | What the model finds and misses on a mapped area, with close ups |
| `review_cards.py` | Review cards for detections that lie away from every mapped line |

### 10. Expert mapped test blocks (need unpublished inputs)

| Script | Purpose |
|---|---|
| `prep_garlock_central.py` | Prepare the evaluation files of the first block |
| `prep_saf.py` | Prepare the evaluation files of the second block |
| `saf_predict.sh` | Predict, score and make review cards for the second block |
