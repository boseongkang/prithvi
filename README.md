# Active Fault Scarp Detection in 0.5 m Lidar Terrain

Deep learning detection of active fault scarps in high resolution lidar terrain (0.5 m bare earth
elevation models). The model is trained on a few mapped faults and scored in regions it has never seen.
Undergraduate research project at San José State University.

![A terrain profile across a fault scarp, the fault traces mapped by geologists, and the detections of the model](fall2026/figures/overview_utahC.png)

*One 256 m window of the Utah test area, public data only. Left: a terrain profile across a mapped fault.
The scarp is a step in elevation and a peak in slope. Middle: fault traces mapped by the Utah Geological
Survey. Right: detections of the final model at the 2% area budget.*

This README covers the current work (fall 2026, folder [`fall2026/`](fall2026/)). Earlier phases are
preserved in [README_v3.md](README_v3.md) (SegFormer on DGX, spring 2026), [README_v2.md](README_v2.md)
and [README_v1.md](README_v1.md) (Colab).

**To recreate the pipeline or to continue the project, start with [HANDOVER.md](HANDOVER.md).** It is one
document on how the training patches are made and why, how the model is trained on them, and which
commands run each step.

## Contents

1. [Question](#1-question)
2. [Results on the public test regions](#2-results-on-the-public-test-regions)
3. [Findings](#3-findings)
4. [Method](#4-method)
5. [What is in this repository and what is not](#5-what-is-in-this-repository-and-what-is-not)
6. [Repository structure](#6-repository-structure)
7. [Limitations](#7-limitations)
8. [Data sources](#8-data-sources)

## 1. Question

A fault scarp is the step that an earthquake leaves in the ground surface. Geologists map scarps by eye
on lidar terrain. That work is slow and the maps are incomplete.

The first model of this project (a frozen DINOv2 backbone with a small trained branch, trained on one
California fault) did not transfer. In Utah, a region it had never seen, its boundary F1 was 0.023 at a
1.5 m tolerance and 0.065 at 10 m.

**Research question:** how can a scarp detector trained on a few mapped faults work in a region it has
never seen?

## 2. Results on the public test regions

Metric: keep exactly the top 2% of pixels of a region, then **completeness** is the share of mapped fault
pixels with a detection within 10 m (higher is better) and **correctness** is the share of detected pixels
within 10 m of a mapped line. Values are percent, mean over seeds, seed standard deviation in parentheses.

| Recipe | Seeds | Utah C | California test |
|---|---|---|---|
| Frozen DINOv2 with a trained CNN branch | 3 | 42.4 (0.4) | 23.7 (0.8) |
| ResNet34 U-Net, random start | 3 | 52.1 (4.6) | 30.0 (3.3) |
| ResNet34 U-Net, ImageNet start | 3 | 49.6 (3.1) | 31.1 (3.5) |
| ImageNet U-Net with coarse California labels mixed into the precise target | 3 | 49.1 (4.8) | 31.8 (2.4) |
| ImageNet U-Net with coarse California labels on a second head | 3 | 51.1 (6.0) | 37.1 (5.4) |
| Second head and the hillshade channel set to a constant (final recipe) | 3 | 57.1 (5.1) | 37.5 (4.2) |
| Final recipe, five seeds | 5 | 55.7 (4.0) | 39.4 (4.0) |

* **Utah C** is a held out area in the Weber section of the Wasatch fault zone with about 23 km of
  "Well Constrained" traces of the Utah Geological Survey.
* **California test** is three fault zones (Hayward, Owens Valley, Elsinore) that are never cut into
  training patches: six lidar mosaics with 78.7 km of "Accurately Located" traces of the California
  Geological Survey.
* With three seeds, differences under 5 points are not trusted.

**A rule with no learning** (the top 2% of pixels by profile curvature of the terrain) reaches a higher
completeness on Utah C than the model, because it scatters detections over steep slopes. Completeness
alone rewards scattering, so it is read together with correctness.

| Utah C, 2% budget, 10 m | Completeness | Correctness |
|---|---|---|
| Slope break rule | 62.8 | 4 to 6 |
| Final model (average of 3 seeds) | 58.5 | 21.0 |

**Sensitivity of the metric** (final model on Utah C, completeness / correctness):

| Budget | Within 5 m | Within 10 m | Within 20 m |
|---|---|---|---|
| 1% | 42.8 / 20.7 | 51.1 / 26.5 | 61.1 / 30.9 |
| 2% (used in this work) | 51.2 / 15.4 | 58.5 / 21.0 | 68.3 / 25.9 |
| 5% | 57.1 / 11.3 | 62.9 / 19.1 | 71.8 / 25.4 |

The experiment by experiment record, with the decision rule that was fixed before each run, is in
[fall2026/EXPERIMENTS.md](fall2026/EXPERIMENTS.md).

## 3. Findings

* **A trainable U-Net transfers better than a frozen DINOv2.** Both U-Net variants beat it by 7 to 10
  points on Utah C and 6 to 7 points on California. DINOv2 was tested frozen only.
* **Coarse labels helped on a second head.** The California traces are accurate to about 10 m. Mixed
  into the precise target they gave no gain on California (+0.7). On a second output head of the shared
  network they gave +6.0 (1.6 standard errors). The two arms also differ in the amount of coarse data
  (4,000 against 42,539 patches), so the head is not the only difference.
* **The model had learned a shortcut.** Hillshade is computed with one fixed light direction (315°).
  When it was recomputed with light from the east, with slope and aspect unchanged, completeness on
  Utah C fell from 51.1 to 8.7. Setting the hillshade channel to a constant and training again cost
  nothing (Utah C 51.1 to 57.1, California 37.1 to 37.5). The claim is only that nothing is lost: by
  seed the Utah C change is +3.3, +18.1 and −3.5.
* **Pretraining on the coarse labels was not adopted.** Warm starting from a network trained on the
  coarse labels alone lowered Utah C (46.2 and 46.8 against 51.1) and California (33.6 and 34.5 against
  37.1).
* **A fixed later checkpoint does not help.** Taking the last epoch instead of the epoch chosen on the
  validation sections lowers Utah C by 8.1 and California by 2.0 (5 seeds).
* **Mapped lines are not at the slope break.** Utah traces sit a median 5 m from the nearest slope
  break, so a 1.5 m tolerance mostly measures label error. Of the California test traces, 44% cross a
  clear slope break (20.5% for control lines shifted 100 m), so a California score mixes model quality
  with label quality.
* **Correctness is low.** At the 2% budget, 21% of the detected area on Utah C lies within 10 m of a
  mapped line. The rest is false alarms or scarps that are not mapped, which only an expert can decide.

## 4. Method

**Input.** One patch is 512 by 512 cells of a 0.5 m bare earth lidar DTM (256 m on a side). Five channels
are computed from elevation: hillshade, slope, aspect (sine and cosine) and roughness. No optical imagery.
The final recipe sets the hillshade channel to a constant.

**Labels.** Fault lines mapped by people, from three sources.

| Source | Kind | Training patches (with a fault) |
|---|---|---|
| Utah, Wasatch fault zone (Utah Geological Survey, RI-280, "Well Constrained") | precise | 11,091 (1,574) |
| One California fault (unpublished expert mapping, not distributed) | precise | 256 (199) |
| California (California Geological Survey, "Accurately Located") | coarse, about 10 m | 42,539 (15,452) |

**Model.** A U-Net with a ResNet34 encoder that starts from ImageNet weights, a full resolution detail
stem, and two output heads. Head 1 is trained on the precise labels and is the only head used for
prediction. Head 2 is trained on the coarse labels. All 24.5 M parameters are trained.

**Training.** Weighted cross entropy, a Tversky term that penalizes misses more than false alarms, and
clDice. 12 epochs of 600 steps, 8 precise and 8 coarse patches per batch, weight averaging (EMA). The
checkpoint is chosen by completeness on validation sections that are separate from the test regions.

**Splits.** Utah is split by fault section and California by fault zone. Test sections and zones are
never cut into patches, and patches within a guard distance of them are dropped (500 m in Utah, 1 km in
California).

**Protocol.** One change per experiment, three seeds, and a decision rule fixed before each run.

## 5. What is in this repository and what is not

In the repository:

* the handover document ([HANDOVER.md](HANDOVER.md)): patches, training and the commands to recreate them
* every script of the fall 2026 work ([`fall2026/`](fall2026/), 94 files, indexed in
  [fall2026/README.md](fall2026/README.md))
* the experiment record ([fall2026/EXPERIMENTS.md](fall2026/EXPERIMENTS.md))
* the earlier work ([`dgx/`](dgx/), [`notebook/`](notebook/), [`results/`](results/))

Not in the repository:

* **Lidar terrain.** Download scripts are included (`download_utah_dtm.py`, `ot_download.py`).
* **California Geological Survey fault traces.** Their terms do not allow redistribution. The download
  script is included (`cgs_ap_traces.py`).
* **Unpublished expert fault mapping.** It provides the precise labels of one California training fault
  and two independent test blocks. The mapping, the patches cut from it, every figure that shows it and
  every number measured on it are left out. Names, coordinates and results that belong to it were removed
  from the script comments, and the names of its files were made neutral.
* **Model weights**, because the models were trained with that mapping.

**What can be reproduced from public data:** the Utah and California data preparation, the scoring of a
probability map, the label quality measurements and the figures. Retraining the reported models also
needs the unpublished labels, because they are part of every training run.

## 6. Repository structure

```
prithvi/
  fall2026/                 current work: U-Net on 0.5 m lidar, Utah and California
    README.md               index of the scripts and how to run them
    EXPERIMENTS.md          experiments, decision rules and outcomes
    requirements.txt
    figures/
    *.py, *.sh              all scripts, in one folder because they call each other by name
  dgx/                      spring 2026: SegFormer on USGS 1 m DEMs
  notebook/                 earlier U-Net and Prithvi notebooks
  results/, assets/         earlier figures
  index.html                earlier project page
  HANDOVER.md               how the pipeline works and how to recreate it
  README.md                 this file
  README_v3.md              spring 2026 README (DGX, SegFormer)
  README_v2.md, README_v1.md  earlier READMEs
```

## 7. Limitations

* Three seeds per recipe. The seed standard deviation of the U-Net recipes is 2 to 6 points.
* The choice between recipes used the Utah C and California test scores, with rules fixed before each
  run. These two regions are therefore not blind tests.
* DINOv2 was tested frozen only. Fine tuning it was not tried.
* No published method was run for comparison.
* Every test region lies in one of the two states used for training.
* Low scarps on flat ground are often missed. This was diagnosed on a test block whose results are not
  published here.

## 8. Data sources

* **Utah lidar.** State of Utah (UGRC), 2013 to 2014 Wasatch Front lidar, 0.5 m bare earth DTM.
  https://gis.utah.gov/products/sgid/elevation/lidar/
* **Utah fault traces.** Utah Geological Survey Report of Investigation 280 (McDonald and others, 2020),
  "Fault trace mapping and surface-fault-rupture special study zone delineation of the Wasatch fault zone,
  Utah and Idaho". https://ugspub.nr.utah.gov/publications/reports_of_investigations/ri-280.pdf
* **California lidar.** OpenTopography hosted bare earth DEMs. https://opentopography.org
* **California fault traces.** California Geological Survey, fault traces of the Alquist-Priolo
  Earthquake Fault Zones. https://maps.conservation.ca.gov/cgs/metadata/SHP_Fault_Traces.html

## License

MIT. See [LICENSE](LICENSE).
