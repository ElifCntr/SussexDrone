# Class mapping: Drone-vs-Bird vs SussexDrone (cross-dataset experiments)

## The asymmetry

- **Drone-vs-Bird (DvB)** annotates a single class: drone. Birds appear
  in the footage but carry no ground-truth boxes.
- **SussexDrone** annotates two classes: drone (0) and bird (1).

This asymmetry is designed into the cross-dataset experiments, with the
following consequences.

## SussexDrone -> DvB (train here, test there)

Only the drone class can be evaluated, because DvB has no bird ground
truth. The SussexDrone-trained model's bird outputs are discarded at
evaluation time. Reported metrics follow the frozen protocol restricted
to the drone class.

## DvB -> SussexDrone (train there, test here)

The DvB-trained model cannot predict birds; it has never seen a bird
label. Its drone detections on SussexDrone test are evaluated normally.
Critically, its false positives that overlap SussexDrone's bird ground
truth ARE the bird-attributed false-positive measurement: they quantify
how often a drone detector trained without bird supervision fires on
birds. This is not a flaw in the comparison; it is the measurement the
comparison exists to make, and it is only possible because SussexDrone
annotates birds.

## Summary table

| Direction          | Classes evaluated | Bird role                        |
|--------------------|-------------------|----------------------------------|
| SussexDrone -> DvB | drone only        | no bird GT; bird outputs dropped |
| DvB -> SussexDrone | drone             | bird GT attributes the FPs       |

Any table reporting cross-dataset numbers cites this file and the split
manifest version (splits_v2.0; DvB partitions per dvb_splits_v1).

## Preprocessing (cross-dataset training data)

DvB annotations can contain out-of-frame coordinates (negative origins
from keyframe-interpolated labelling; e.g. 2019_09_02_C0002_2527_inspire,
frames 196-204). Before conversion to training format, annotations pass
through tools/dvb_clean_annotations.py, which clips coordinates to frame
bounds and drops boxes whose area becomes zero after clipping; counts of
clipped and dropped boxes are recorded per run. This is a pre-processing
pass on DvB files only: the SussexDrone conversion path (extract_yolo.py)
is unmodified, and the tool is a verified no-op on SussexDrone's
pre-clipped annotations.

## Base dataset versus derivatives

All cross-dataset experiments use the original Drone-vs-Bird challenge
base dataset, not derivative re-packagings such as DvsB-Vid. Published
numbers on "Drone-vs-Bird" may refer to either; comparisons in this
thesis state which variant a cited work used, and are made against the
base dataset only.