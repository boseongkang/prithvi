# Experiment record, fall 2026

Every experiment changes one thing, and the rule that decides the outcome is written down before the run.
Scores are for the two public test regions only: **Utah C** (a held out area in the Weber section of the
Wasatch fault zone) and the **California test** (fault zones Hayward, Owens Valley and Elsinore, six lidar
mosaics). Two more test blocks rely on unpublished expert mapping. Their results are not included here.

Unless stated otherwise the number is **completeness**: exactly the top 2% of the pixels of a region are
kept, and completeness is the share of mapped fault pixels with a detection within 10 m, in percent
(`gc_class_recall.py`). Three seeds per arm. With seed standard deviations of 2 to 6 points, differences
under 5 points are not trusted.

## 1. Starting point (frozen DINOv2 with a trained detail branch)

Boundary F1 at a 1.5 m tolerance on full maps of Utah C.

| Date | Training data, patch size | Utah C |
|---|---|---|
| July | First model: one California fault, 128 m patches | 0.023 |
| 10-06 | The same fault only, 3 seeds, 128 m | 0.034, 0.020, 0.020 |
| 10-06 | Plus one Utah box, 2 seeds, 128 m | 0.037, 0.051 |
| 10-06 | Plus one Utah box, 256 m patches | 0.034 and 0.046 (two checkpoint rules) |

Thresholds that each model picks for itself are not comparable between regions, because the probability
scale differs. From 10-07 on every comparison uses the same predicted area (2%).

## 2. More data and a bug fix (frozen DINOv2, one seed each)

| Run | Change | Utah C | California test |
|---|---|---|---|
| mix512 | One Utah box | 21.4 | |
| wide512 | Every Utah section except the test and validation sections | 38.7 | |
| wide512a | Flips and rotations also transform the aspect vector | 47.7 | 23.4 |
| wide512g | Aspect replaced by the slope weighted gradient | 45.7 | 22.4 |
| wide512ca4k | Plus 4,000 coarse California patches as a second label class | 42.0 | 28.9 |
| wide512cal | Plus latent shift alignment of the coarse labels | stopped, validation collapsed | |

Until then the only gains larger than the seed spread came from more data (21.4 to 38.7) and from the
aspect fix (38.7 to 47.7), not from tuning.

## 3. Backbone comparison (B0 to B2)

* **B0** was stopped. The checkpoint was chosen with a metric that depends on a threshold sweep, and the
  best threshold hit the floor of the sweep, so later epochs were underrated. Fix: validation uses the
  test metric (completeness at the 2% budget).
* **B1** (40 epochs): every arm peaked at epoch 2 to 4 and then declined while the training loss kept
  falling. The trainable networks memorize the training area.
* **B2** (12 epochs), rule: an arm is better only if the 3 seed mean of Utah C differs by more than
  3 points, with the sign confirmed on California.

| Arm | Utah C | Utah B (training area) | California test |
|---|---|---|---|
| Frozen DINOv2 with a trained CNN branch (0.69 M trained parameters) | 42.4 (sd 0.4) | 72.8 | 23.7 (sd 0.8) |
| ResNet34 U-Net, random start | 52.1 (sd 4.6) | 51.0 | 30.0 (sd 3.3) |
| ResNet34 U-Net, ImageNet start (24.5 M parameters) | 49.6 (sd 3.1) | 65.6 | 31.1 (sd 3.5) |

Outcome: both U-Nets beat the frozen DINOv2. ImageNet and random start tie on the two public regions.
The ImageNet start was kept because it was better and more stable on a third test block. Scores on the
training area and on the held out regions move in opposite directions.

## 4. Coarse California labels (B3)

Question: can the large pool of California traces, accurate to about 10 m, raise California without
losing Utah C? Rule: adopt if the California mean rises by more than 5 points (above 36.1) and Utah C
drops by less than 5.

| Arm | Utah C | California test |
|---|---|---|
| Control (ImageNet U-Net) | 49.6 (46.4, 49.8, 52.6) | 31.1 (27.7, 31.0, 34.7) |
| b3mix: 4,000 coarse patches mixed into the precise target | 49.1 (51.9, 51.8, 43.5) | 31.8 (34.4, 29.6, 31.4) |
| b3two: the whole pool (42,539 patches) as half of every batch, on a second head | 51.1 (52.6, 44.5, 56.2) | 37.1 (39.9, 30.9, 40.5) |

Outcome: b3mix rejected, b3two adopted (37.1 against the bar of 36.1). The California gain of 6.0 is
1.6 standard errors. The design follows Luo and Yang (ECCV 2020).

Operational note: the label arrays of the coarse pool did not fit in memory next to the GPU, which shares
memory with the CPU on this machine. The loader now memory maps the labels as well as the images.

## 5. Pretraining on the coarse labels (B4, B4r)

Rule: adopt if Utah C drops by less than 5 points and California rises by more than 5 (above 42.1).

| Arm | Utah C | California test |
|---|---|---|
| Control (b3two) | 51.1 | 37.1 |
| b4seq: whole network warm started from 24 epochs on the coarse labels | 46.2 | 33.6 |
| b4r: only the encoder warm started | 46.8 | 34.5 |

Outcome: not adopted. Both arms lower the two public scores. The seed spread becomes much smaller.

## 6. What does the model look at? (Track A, inference only)

Finished checkpoints of b3two are scored on altered inputs (`channel_variants.py`, `shortcut_run.sh`).
Change in completeness on Utah C, mean of 3 seeds, unchanged input 51.1.

| Input change | Change on Utah C |
|---|---|
| Hillshade replaced by its mean | −12.6 |
| Slope replaced by its mean | −27.4 |
| Aspect replaced by its mean | −4.5 |
| Roughness replaced by its mean | −1.5 |
| Whole terrain rotated or flipped, all channels consistent (8 views) | within 2.3 of the plain run |
| Hillshade recomputed with light from 0°, 45°, 90°, 135°, 180°, 225°, 270° | −5.3, −33.1, −42.4, −19.0, 0.0, −3.2, −10.0 |

Reading: slope is the main channel and roughness is not used. The model does not memorize absolute
directions. But its reading of hillshade is tied to the 315° lighting of the training data: with light
across the fault from another side, completeness on Utah C falls to 8.7. Hillshade is a fixed function of
slope and aspect, so it adds no information.

**A rule with no learning** (`slope_break_baseline.py`, the top 2% of pixels by profile curvature) reaches
62.8 on Utah C against 51.1 for the model, with a correctness of 4 to 6% against 19 to 38% for the
models. It scatters detections over steep slopes. Completeness is therefore reported with correctness.

## 7. Hillshade removed (B5)

Change: the hillshade channel is the constant 0.5 in training and inference. Rule: adopt if Utah C stays
at or above 48.1 and California at or above 34.1 (within 3 points of the control), because the lighting
dependence is then gone by construction.

| Arm | Utah C | California test |
|---|---|---|
| Control (b3two) | 51.1 (52.6, 44.5, 56.2) | 37.1 (39.9, 30.9, 40.5) |
| b5nohs | 57.1 (55.9, 62.6, 52.7) | 37.5 (41.2, 38.3, 33.0) |
| b5nohs, seeds 45 and 46 | 53.8, 53.5 | 40.9, 43.6 |
| b5nohs, mean of 5 seeds | 55.7 (sd 4.0) | 39.4 (sd 4.0) |
| Average of the probability maps of seeds 42 to 44 | 58.5 | 37.9 |
| Average of the probability maps of 5 seeds | 54.2 | 37.3 |

Outcome: adopted as the final recipe. What is established is that nothing is lost without hillshade.
The Utah C gain of 6.0 is not established: by seed it is +3.3, +18.1 and −3.5, and at equal epochs the
two recipes tie (50.4 against 50.3 at epoch 10). A repeat of Track A on b5nohs found no new shortcut.
Averaging percentile ranks instead of probabilities was tried and was worse.

## 8. Checkpoint choice (snapshot sweep and rule comparison, inference only)

Runs that pick an early epoch score higher on Utah C. Rule: adopt a fixed rule if California rises by
3 points with Utah C within 3 points.

| Rule (mean of 5 single models) | Utah C | California test |
|---|---|---|
| Epoch with the best validation score (current rule) | 55.7 | 39.4 |
| Last epoch (12) | 47.6 | 37.4 |
| Mean of the probability maps of epochs 8, 10 and 12 | 48.6 | 36.2 |

Outcome: no gain, the current rule stays.

## 9. Label quality

Method: a terrain profile across the mapped line at regular stations, a fit of one slope break, and the
same profile shifted 100 m as a control (`toe_offset.py`, `label_ceiling.py`).

| Label source | Clear slope break (control) | Break within 10 m of the line |
|---|---|---|
| Utah, "Well Constrained" | 62.3% (41.3%) | 77.6% |
| California test, "Accurately Located" | 44.0% (20.5%) | 58.6% |

Utah lines sit a median 5.0 m from the slope break. A tolerance of 1.5 m therefore measures label error,
and 10 m became the standard tolerance.

## 10. Open issues found by reading the pipeline

* **The training target is a flat band.** The target stays at 1 out to about 5.5 m from the line (0.83 at
  6.0 m, 0.34 at 6.5 m), so the model is trained to answer with a band about 11 m wide. Corrected in
  December 2026: an earlier version of this note said 3 m and 6 m. That is the blur of a line one cell
  wide, but the stored masks are bands 5 m wide (line buffered 2.5 m), and the trainer blurs those.
* **Gentle slopes are compressed.** With linear scaling of slope, a scarp of 1° to 4° gets about one
  fifth of the contrast of a slope of 20° to 35°.
* **The pretrained first layer is lost.** The ImageNet filters of the first convolution were placed on
  the hillshade channel, which the final recipe sets to a constant.

## 11. Metric sensitivity (2026-12-14)

Final model (average of 3 seeds) on Utah C, completeness / correctness.

| Budget | Within 5 m | Within 10 m | Within 20 m |
|---|---|---|---|
| 1% | 42.8 / 20.7 | 51.1 / 26.5 | 61.1 / 30.9 |
| 2% | 51.2 / 15.4 | 58.5 / 21.0 | 68.3 / 25.9 |
| 5% | 57.1 / 11.3 | 62.9 / 19.1 | 71.8 / 25.4 |

Completeness changes gradually with both settings. Correctness is at most 31%: most of the detected area
is away from the mapped lines. Whether the comparisons between recipes hold at other settings was not
tested.
