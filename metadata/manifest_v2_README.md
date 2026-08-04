# Split manifest v2

    Version: splits_v2.0 / Scenario C master session split / 2026-07-22

    Supersedes the two independent v1 splits (detection_split, trajectory_split
    columns). Both subsets derive from one master session-to-split assignment;
    sessions move whole; conflicts between v1 assignments are resolved by the
    detection-assignment-wins rule.

    ## Documented exception

    Session dji_0006 was assigned to train by a single documented exception to
    the detection-assignment-wins rule, to preserve the trajectory training
    pool for the refinement chapter (111 vs 59 videos). The exception moves
    data toward train, never toward an evaluation split: the test split is
    byte-identical with and without it, and no reported result depends on the
    superseded v1 assignment.

    ## Chapter 6 evaluation set

    chapter6_eval marks detector-unseen co-occurrence videos (not present in
    detection train or val); none may appear in trajectory train.
    gopro_urban_023 is detector-unseen but resides in trajectory val (its
    session is anchored by detection-val session-mates); it is excluded from
    classifier training and remains eligible for Chapter 6 evaluation.

    ## Scope of the no-leakage guarantee

    Sessions are recording-level units. Distinct sessions can share locations
    and backgrounds, so "detector-unseen" means the recording was never
    trained on, not that the scene is novel. This limitation is shared by the
    field's standard benchmarks, including Drone-vs-Bird and VisDrone, which
    likewise split by recording rather than by location; location-disjoint
    splitting is infeasible for datasets of this kind. Stated here as informed
    practice, consistent with those benchmarks.
    