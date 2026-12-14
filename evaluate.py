"""
evaluate.py
-----------
Fair comparison of the colour-classification methods under different lighting.

Experimental design
  1. Calibration  : reference Lab colours are measured from a SEPARATE calibration video
                    (seed 100) under NORMAL light, after each method's own correction.
  2. Test videos  : the SAME 30 objects (seed 1) are rendered under 5 lighting conditions.
  3. Sampling     : every 5th frame is tested; every object that is fully visible is one
                    test instance with a known true colour.
  4. Matching     : a detection whose centroid is within 25 px of the true centre is the
                    prediction for that object; no detection = "missed" (counted as wrong).
  5. Metrics      : accuracy = correct / all test instances, detection rate, false
                    detections, confusion matrix, processing speed (FPS).
  6. Stress test  : warm colour cast made gradually stronger (0x to 2x) to find where
                    each method starts to fail.

Usage
  python evaluate.py              # full experiment, about 1-3 minutes
  python evaluate.py --quick      # fewer objects, for a fast check
Results are written to ./results/
"""

import argparse
import csv
import os
import time

import cv2
import matplotlib
import matplotlib.pyplot as plt
import numpy as np

from conveyor_sim import BELT_BOTTOM, BELT_TOP, LIGHTING, ConveyorSim, warm_cast
from sorter_core import (COLOURS, METHODS, UNKNOWN, Sorter, detect_foreground, flat_field,
                         gray_world, object_lab, references_from_samples, save_calibration)

OUT = "results"
MATCH_DIST = 25          # px: max distance between true centre and detection centroid
FRAME_STEP = 5           # test every 5th frame
METHOD_ORDER = ["baseline", "lab_only", "improved", "flatfield"]
METHOD_NAMES = {"baseline": "Baseline (HSV thresholds)",
                "lab_only": "Lab + Delta-E, no correction",
                "improved": "Improved (Gray-World + Lab + Delta-E)",
                "flatfield": "Extension (flat-field + Lab + Delta-E)"}
TRUE_ROWS = COLOURS
PRED_COLS = COLOURS + [UNKNOWN, "missed"]


def belt_colour(background):
    """Median BGR colour of the empty belt (between the side rails)."""
    return np.median(background[BELT_TOP + 10:BELT_BOTTOM - 10].reshape(-1, 3), axis=0)


# ----------------------------------------------------------------------
# 1. CALIBRATION
# ----------------------------------------------------------------------
def calibrate(n_objects=25, seed=100):
    """
    Measure reference colours under normal light. For every Lab method the object colour
    is measured AFTER that method's correction, so references and test colours are
    always in the same colour space.
    """
    sim = ConveyorSim("normal", n_objects, seed=seed)
    background = sim.background()
    belt = belt_colour(background)
    frames = render_frames(sim)
    # Brightness target for Gray-World = average grey level of the scene under normal light
    gray_target = float(np.mean([f.mean() for _, f in frames]))
    corrections = {"lab_only": lambda f: f,
                   "improved": lambda f: gray_world(f, gray_target),
                   "flatfield": lambda f: flat_field(f, background, belt)}
    samples = {m: {c: [] for c in COLOURS} for m in corrections}
    for t, frame in frames:
        dets = detect_foreground(frame, background)
        corrected = {m: fn(frame) for m, fn in corrections.items()}
        for g in sim.labels(t):
            if not g["fully_visible"]:
                continue
            near = [d for d in dets if np.hypot(d["centroid"][0] - g["cx"],
                                                d["centroid"][1] - g["cy"]) < MATCH_DIST]
            if not near:
                continue
            for m in corrections:
                samples[m][g["colour"]].append(object_lab(corrected[m], near[0]["contour"]))
    cal = {"references": {m: references_from_samples(s) for m, s in samples.items()},
           "belt_bgr": [round(float(v), 2) for v in belt],
           "gray_target": round(gray_target, 2),
           "samples_per_colour": {c: len(samples["improved"][c]) for c in COLOURS},
           "note": "Reference Lab colours (L 0-100, a, b) measured under normal light, "
                   "seed 100, after each method's own correction."}
    return cal


# ----------------------------------------------------------------------
# 2-5. TEST ONE METHOD ON ONE VIDEO
# ----------------------------------------------------------------------
def test_method(method, sim, frames, background, cal):
    sorter = Sorter(method, calibration=cal, background=background)
    records, false_dets, proc_time = [], 0, 0.0
    for t, frame in frames:
        t0 = time.perf_counter()
        dets = sorter.process(frame)
        proc_time += time.perf_counter() - t0
        used = set()
        # Fully visible objects first; partly visible ones (entering/leaving the frame) are
        # matched only so that their detections are not counted as false detections.
        labels = sorted(sim.labels(t), key=lambda g: -g["fully_visible"])
        for g in labels:
            tol = MATCH_DIST if g["fully_visible"] else g["radius"] * 1.5
            best, best_d = None, tol
            for i, d in enumerate(dets):
                dist = np.hypot(d["centroid"][0] - g["cx"], d["centroid"][1] - g["cy"])
                if i not in used and dist < best_d:
                    best, best_d = i, dist
            if best is not None:
                used.add(best)
            if not g["fully_visible"]:
                continue
            pred = "missed" if best is None else dets[best]["label"]
            records.append({"frame": t, "object_id": g["object_id"], "true": g["colour"],
                            "predicted": pred, "correct": int(pred == g["colour"])})
        false_dets += len(dets) - len(used)
    n = len(records)
    stats = {"instances": n,
             "accuracy_pct": round(100 * sum(r["correct"] for r in records) / n, 1),
             "detected_pct": round(100 * sum(r["predicted"] != "missed" for r in records) / n, 1),
             "false_detections": false_dets,
             "fps": round(len(frames) / proc_time, 1)}
    return records, stats


def render_frames(sim):
    return [(t, sim.frame(t)) for t in range(0, sim.n_frames, FRAME_STEP)]


def confusion(records):
    m = np.zeros((len(TRUE_ROWS), len(PRED_COLS)), int)
    for r in records:
        m[TRUE_ROWS.index(r["true"]), PRED_COLS.index(r["predicted"])] += 1
    return m


# ----------------------------------------------------------------------
# FIGURES
# ----------------------------------------------------------------------
def plot_confusion(m, title, path):
    pct = 100 * m / np.maximum(m.sum(axis=1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    ax.imshow(pct, cmap="Blues", vmin=0, vmax=100)
    ax.set_xticks(range(len(PRED_COLS)), PRED_COLS, rotation=30, ha="right")
    ax.set_yticks(range(len(TRUE_ROWS)), TRUE_ROWS)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True colour")
    ax.set_title(title, fontsize=10)
    for i in range(m.shape[0]):
        for j in range(m.shape[1]):
            if m[i, j]:
                ax.text(j, i, f"{m[i, j]}\n{pct[i, j]:.0f}%", ha="center", va="center", fontsize=8,
                        color="white" if pct[i, j] > 60 else "black")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_accuracy(summary, lights, path):
    fig, ax = plt.subplots(figsize=(9, 4))
    width = 0.2
    for k, m in enumerate(METHOD_ORDER):
        vals = [next(s["accuracy_pct"] for s in summary if s["lighting"] == l and s["method"] == m)
                for l in lights]
        bars = ax.bar(np.arange(len(lights)) + (k - 1.5) * width, vals, width, label=METHOD_NAMES[m])
        ax.bar_label(bars, fmt="%.0f", fontsize=7, padding=1)
    ax.set_xticks(range(len(lights)), lights)
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(0, 110)
    ax.set_title("Classification accuracy by lighting condition (same objects in every condition)")
    ax.legend(fontsize=8, ncol=2, loc="lower left")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_stress(rows, path):
    fig, ax = plt.subplots(figsize=(7, 4))
    for m in METHOD_ORDER:
        pts = [(r["cast_strength"], r["accuracy_pct"]) for r in rows if r["method"] == m]
        ax.plot(*zip(*pts), marker="o", label=METHOD_NAMES[m])
    ax.set_xlabel("Warm colour-cast strength (0 = white light, 1 = 'warm' condition)")
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(0, 105)
    ax.set_title("Stress test: accuracy as the colour cast gets stronger")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def save_lighting_examples(path, seed):
    fig, axes = plt.subplots(1, len(LIGHTING), figsize=(17, 2.4))
    for ax, light in zip(axes, LIGHTING):
        sim = ConveyorSim(light, 8, seed=seed)
        ax.imshow(cv2.cvtColor(sim.frame(150), cv2.COLOR_BGR2RGB))
        ax.set_title(light)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def save_pipeline_figure(path, cal, seed, lighting="cool"):
    """Baseline vs improved on the same frame, step by step. Picks a frame where the
    baseline makes a mistake, if there is one, so the difference is visible."""
    from sorter_core import draw, hsv_masks
    sim = ConveyorSim(lighting, 10, seed=seed)
    bg, chosen = sim.background(), 150
    for t in range(100, sim.n_frames, 5):
        visible = [g for g in sim.labels(t) if g["fully_visible"]]
        if len(visible) < 3:
            continue
        dets = Sorter("baseline").process(sim.frame(t))
        wrong = [g for g in visible if not any(
            d["label"] == g["colour"] and np.hypot(d["centroid"][0] - g["cx"],
                                                   d["centroid"][1] - g["cy"]) < MATCH_DIST
            for d in dets)]
        if wrong:
            chosen = t
            break
    frame = sim.frame(chosen)
    masks = hsv_masks(frame)
    all_masks = np.zeros(frame.shape[:2], np.uint8)
    for mk in masks.values():
        all_masks |= mk
    base = draw(frame, Sorter("baseline").process(frame), method="baseline")
    imp = draw(frame, Sorter("improved", cal, bg).process(frame), method="improved")
    panels = [(frame, f"(a) Input frame, {lighting} light"),
              (cv2.cvtColor(all_masks, cv2.COLOR_GRAY2BGR), "(b) Baseline: union of HSV masks"),
              (base, "(c) Baseline result"),
              (cv2.cvtColor(detect_mask(frame, bg), cv2.COLOR_GRAY2BGR), "(d) Improved: background-difference mask"),
              (gray_world(frame), "(e) Improved: Gray-World corrected"),
              (imp, "(f) Improved result (label and Delta-E)")]
    fig, axes = plt.subplots(2, 3, figsize=(15, 6))
    for ax, (img, title) in zip(axes.ravel(), panels):
        ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        ax.set_title(title, fontsize=10)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def detect_mask(frame, background):
    """Cleaned background-difference mask (for figures)."""
    from sorter_core import DIFF_THRESHOLD, clean_mask
    diff = cv2.absdiff(cv2.GaussianBlur(frame, (5, 5), 0), cv2.GaussianBlur(background, (5, 5), 0))
    return clean_mask((diff.max(axis=2) > DIFF_THRESHOLD).astype(np.uint8) * 255)


def write_csv(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


# ----------------------------------------------------------------------
def main():
    # Save figures to files without opening windows. Set here (not at import) so that
    # importing calibrate() into a notebook does not switch off inline plots.
    matplotlib.use("Agg")
    ap = argparse.ArgumentParser(description="Compare colour-classification methods")
    ap.add_argument("--objects", type=int, default=30, help="objects per test video")
    ap.add_argument("--seed", type=int, default=1, help="seed of the test videos")
    ap.add_argument("--quick", action="store_true", help="10 objects, short stress test")
    ap.add_argument("--no-stress", action="store_true", help="skip the stress test")
    args = ap.parse_args()
    n_obj = 10 if args.quick else args.objects
    os.makedirs(OUT, exist_ok=True)

    print("1) Calibration under normal light (seed 100)...", flush=True)
    cal = calibrate()
    save_calibration(f"{OUT}/calibration.json", cal)
    for c, ref in cal["references"]["improved"].items():
        print(f"   {c:7s} Lab = {ref}")

    print(f"2) Testing {len(METHOD_ORDER)} methods x {len(LIGHTING)} lightings, {n_obj} objects each",
          flush=True)
    summary, all_records = [], []
    for light in LIGHTING:
        sim = ConveyorSim(light, n_obj, seed=args.seed)
        frames, background = render_frames(sim), sim.background()
        for m in METHOD_ORDER:
            records, stats = test_method(m, sim, frames, background, cal)
            summary.append({"lighting": light, "method": m, **stats})
            all_records += [dict(r, lighting=light, method=m) for r in records]
            print(f"   {light:7s} {m:9s} accuracy {stats['accuracy_pct']:5.1f}%  detected "
                  f"{stats['detected_pct']:5.1f}%  false {stats['false_detections']:3d}  "
                  f"{stats['fps']:6.1f} FPS", flush=True)
    write_csv(f"{OUT}/accuracy_table.csv", summary)
    write_csv(f"{OUT}/predictions.csv", all_records)

    lights = list(LIGHTING)
    plot_accuracy(summary, lights, f"{OUT}/accuracy_by_lighting.png")
    overall = []
    for m in METHOD_ORDER:
        recs = [r for r in all_records if r["method"] == m]
        mat = confusion(recs)
        plot_confusion(mat, f"{METHOD_NAMES[m]}\nall 5 lighting conditions", f"{OUT}/confusion_{m}.png")
        np.savetxt(f"{OUT}/confusion_{m}.csv", mat, fmt="%d", delimiter=",",
                   header="rows=" + "|".join(TRUE_ROWS) + "  cols=" + "|".join(PRED_COLS))
        rows = [s for s in summary if s["method"] == m]
        overall.append({"method": m,
                        "accuracy_pct": round(100 * sum(r["correct"] for r in recs) / len(recs), 1),
                        "worst_lighting": min(rows, key=lambda s: s["accuracy_pct"])["lighting"],
                        "worst_accuracy_pct": min(s["accuracy_pct"] for s in rows),
                        "mean_fps": round(float(np.mean([s["fps"] for s in rows])), 1)})
    write_csv(f"{OUT}/overall.csv", overall)

    if not args.no_stress:
        levels = [0, 1, 2] if args.quick else [0, 0.5, 1.0, 1.5, 2.0, 2.5]
        print("3) Stress test: stronger and stronger warm cast", flush=True)
        stress = []
        for s in levels:
            sim = ConveyorSim(warm_cast(s), n_obj, seed=args.seed)
            frames, background = render_frames(sim), sim.background()
            for m in METHOD_ORDER:
                _, st = test_method(m, sim, frames, background, cal)
                stress.append({"cast_strength": s, "method": m, "accuracy_pct": st["accuracy_pct"],
                               "detected_pct": st["detected_pct"]})
                print(f"   strength {s:3.1f} {m:9s} {st['accuracy_pct']:5.1f}%", flush=True)
        write_csv(f"{OUT}/stress_test.csv", stress)
        plot_stress(stress, f"{OUT}/stress_test.png")

    save_lighting_examples(f"{OUT}/lighting_examples.png", args.seed)
    save_pipeline_figure(f"{OUT}/pipeline_baseline_vs_improved.png", cal, args.seed)

    print("\nOverall accuracy (all lightings):")
    for o in overall:
        print(f"   {METHOD_NAMES[o['method']]:42s} {o['accuracy_pct']:5.1f}%   worst: "
              f"{o['worst_lighting']} {o['worst_accuracy_pct']}%   {o['mean_fps']} FPS")
    print(f"\nAll results saved in ./{OUT}/")


if __name__ == "__main__":
    main()
