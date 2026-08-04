# SussexDrone evaluation protocol (frozen)

Applies to every detector evaluated in this thesis on SussexDrone,
including the YOLOv8n baseline, RT-DETR, cross-dataset models, and the
zero-shot open-vocabulary models. Deviations require a documented
amendment to this file.

## Split

All experiments use split manifest **splits_v2.0 / Scenario C master
session split / 2026-07-22** (`metadata/manifest_v2.csv`). Splits are
defined per recording session; sessions never span splits. The manifest,
not any training config, is the authority on split membership. The v1
independent splits are superseded and must not be used.

## Metrics, per run

- mAP@0.5 and mAP@0.5:0.95 (all classes), per-class AP@0.5.
- Size-stratified AP@0.5 using the Drone-vs-Bird challenge bins, applied
  to sqrt(box area) in native pixels: <16, 16-32, 32-48, 48-64, 64-80,
  80-96, >96.
- Bird-attributed false-positive rate: at a stated operating confidence
  (default 0.25), each drone-class FP is classified bird-overlap
  (IoU >= 0.1 with bird ground truth) versus background. Reported where
  bird ground truth exists.
- Per-image inference time and hardware stated (speed column).

Evaluation input size must equal training input size. Custom-metric
computation uses the repository evaluator (IoU 0.5 matching, 101-point
interpolated AP), cross-validated against Ultralytics within 0.006 on
the baseline. Confidence intervals are estimated by nonparametric
bootstrap over test videos (B = 1000, percentile method, seed 0);
videos, not frames, are the resampling unit, since frames within a
video are strongly correlated.

## Raw outputs, per run

- Per-class and per-bin results dumped as CSV/JSON, not only rendered
  tables.
- Raw per-frame predictions saved at confidence 0.001 for every
  test-split video: per-video files with frame indices, xyxy boxes in
  native pixels, class, confidence, and source fps. Required for the
  Chapter 6 tracking comparison.

## Documented caveats

1. **Sub-16px stratum.** Targets below 16px (and substantively below
   32px) fall beneath reliable single-frame detectability at 1280-input
   resolution and are reported as separate strata rather than folded
   silently into headline numbers.
2. **Session versus scene.** Sessions are recording-level units.
   Distinct sessions can share locations and backgrounds, so
   "detector-unseen" means the recording was never trained on, not that
   the scene is novel. This limitation is shared by the field's standard
   benchmarks, including Drone-vs-Bird and VisDrone, which likewise
   split by recording rather than by location; location-disjoint
   splitting is infeasible for datasets of this kind. Stated here as
   informed practice, consistent with those benchmarks.
3. **Accepted split cost.** The v2 split prioritises co-occurrence
   evaluation over training volume, since same-frame drone-bird footage
   is the dataset's scarcest and most valuable resource. Detection
   training volume is roughly a fifth of v1 and test is larger than
   train; this is deliberate. Mitigations: the DvB-trained cross-dataset
   model provides a second, high-training-volume view of the SussexDrone
   test set, and