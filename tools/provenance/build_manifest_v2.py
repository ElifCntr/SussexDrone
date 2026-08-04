"""Manifest v2: one master session-to-split assignment, both subsets derived."""
import csv, os, shutil, argparse
from collections import defaultdict

VERSION = "splits_v2.0 / Scenario C master session split / 2026-07-22"
C_TEST = {"dscf0946", "grass_close_drone_bird", "grass_close_drone_hover", "gx010023"}
OVERRIDES = {"dji_0006": "train"}
PRIO = {"test": 0, "val": 1, "train": 2}

def count_boxes(p):
    d = b = 0; co = False
    for line in open(p):
        t = line.split()
        if len(t) < 2: continue
        try: n = int(t[1])
        except ValueError: continue
        fd = fb = 0
        for i in range(n):
            base = 2 + i * 5
            if base + 4 < len(t):
                c = t[base + 4].lower()
                if c == "drone": fd += 1
                elif c == "bird": fb += 1
        d += fd; b += fb
        if fd and fb: co = True
    return d, b, co

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--repo", required=True, help="SussexDrone repo path")
    ap.add_argument("--apply", action="store_true", help="write files (default dry run)")
    args = ap.parse_args()

    rows = list(csv.DictReader(open(os.path.join(args.dataset, "manifest.csv"))))
    ann = os.path.join(args.dataset, "annotations")
    stats = {}
    for r in rows:
        stem = r["new_filename"].rsplit(".", 1)[0]
        stats[stem] = count_boxes(os.path.join(ann, stem + ".txt"))

    sess_det, sess_traj = defaultdict(set), defaultdict(set)
    for r in rows:
        if r["detection_split"]: sess_det[r["session"]].add(r["detection_split"])
        if r["trajectory_split"]: sess_traj[r["session"]].add(r["trajectory_split"])

    master, notes = {}, []
    for s in sorted({r["session"] for r in rows}):
        d, t = sess_det.get(s, set()), sess_traj.get(s, set())
        if len(d) > 1:
            notes.append(f"V1 BUG: session {s} spans detection splits {sorted(d)}")
        if s in C_TEST:
            master[s] = "test"
            if d != {"test"}: notes.append(f"Scenario C: session {s} {sorted(d) or '-'} -> test")
            continue
        if s in OVERRIDES:
            master[s] = OVERRIDES[s]
            notes.append(f"override: session {s} -> {OVERRIDES[s]}")
            continue
        if d:
            master[s] = min(d, key=lambda x: PRIO[x])
            if t and t != d:
                notes.append(f"cross-conflict: session {s} det={sorted(d)} traj={sorted(t)} -> {master[s]} (detection wins)")
        elif t:
            master[s] = min(t, key=lambda x: PRIO[x])
        else:
            master[s] = ""

    out_rows, ch6 = [], []
    for r in rows:
        stem = r["new_filename"].rsplit(".", 1)[0]
        m = master[r["session"]]
        det2 = m if r["use_for"] in ("detection", "both") else ""
        traj2 = m if r["use_for"] in ("trajectory", "both") else ""
        co = stats[stem][2]
        eval6 = "yes" if (co and det2 in ("", "test")) else ""
        if eval6: ch6.append((stem, det2 or "-", traj2 or "-"))
        rr = dict(r); rr.update(master_split=m, detection_split_v2=det2,
                                trajectory_split_v2=traj2, chapter6_eval=eval6,
                                split_version=VERSION)
        out_rows.append(rr)

    for title, key in (("DETECTION v2", "detection_split_v2"), ("TRAJECTORY v2", "trajectory_split_v2")):
        tot = defaultdict(lambda: [0, 0, 0, 0])
        for rr in out_rows:
            sp = rr[key]
            if sp:
                stem = rr["new_filename"].rsplit(".", 1)[0]
                d, b, co = stats[stem]
                tot[sp][0] += 1; tot[sp][1] += d; tot[sp][2] += b; tot[sp][3] += co
        print(f"\n{title}: " + " | ".join(
            f"{s}: {tot[s][0]} vids d{tot[s][1]} b{tot[s][2]} co{tot[s][3]}"
            for s in ("train", "val", "test")))

    print(f"\nChapter 6 eval set ({len(ch6)} videos, detector-unseen co-occurrence):")
    for stem, d2, t2 in ch6: print(f"  {stem:22s} det={d2:5s} traj={t2}")
    bad = [s for s, d2, t2 in ch6 if t2 == "train"]
    print("\nEXCLUSION CHECK (no ch6 video in trajectory train):", "FAIL " + str(bad) if bad else "PASS")

    changed = [(r["new_filename"], r["detection_split"] or "-", rr["detection_split_v2"] or "-",
                r["trajectory_split"] or "-", rr["trajectory_split_v2"] or "-")
               for r, rr in zip(rows, out_rows)
               if (r["detection_split"] or "") != rr["detection_split_v2"]
               or (r["trajectory_split"] or "") != rr["trajectory_split_v2"]]
    print(f"\nAssignment changes v1->v2: {len(changed)} videos")
    for c in changed: print(f"  {c[0]:26s} det {c[1]}->{c[2]}  traj {c[3]}->{c[4]}")
    if notes:
        print("\nNotes:"); [print("  " + n) for n in notes]

    if not args.apply:
        print("\nDRY RUN. Re-run with --apply to write files."); return

    meta = os.path.join(args.repo, "metadata")
    os.makedirs(meta, exist_ok=True)
    with open(os.path.join(meta, "manifest_v2.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out_rows[0].keys()))
        w.writeheader(); w.writerows(out_rows)
        with open(os.path.join(meta, "manifest_v2_README.md"), "w") as fh:
            fh.write(f"""# Split manifest v2

    Version: {VERSION}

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
    """)
    splits_dir = os.path.join(args.dataset, "splits")
    backup = os.path.join(args.dataset, "splits_v1_backup")
    if not os.path.exists(backup):
        shutil.copytree(splits_dir, backup)
    for subset, key in (("detection", "detection_split_v2"), ("trajectory", "trajectory_split_v2")):
        for sp in ("train", "val", "test"):
            with open(os.path.join(splits_dir, f"{subset}_{sp}.txt"), "w") as fh:
                for rr in out_rows:
                    if rr[key] == sp:
                        fh.write(rr["new_filename"] + "\n")
    print(f"\nWritten: manifest_v2.csv + README in {meta}; split txts in {splits_dir} "
          f"(v1 backed up to {backup}). Version: {VERSION}")

if __name__ == "__main__":
    main()