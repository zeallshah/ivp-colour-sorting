"""
realtime_sorter.py
------------------
Virtual sorting demonstration. Detects and classifies coloured objects frame by frame
and counts each object into an on-screen bin when it crosses the gate line.
 
Sources
  --source sim:normal        simulated conveyor (normal | warm | cool | dim | uneven)
  --source 0                 webcam number 0
  --source path/to/video.mp4 any video (objects should move left -> right)
 
Examples
  python realtime_sorter.py --source sim:warm --method baseline
  python realtime_sorter.py --source sim:warm --method improved
  python realtime_sorter.py --source 0 --method improved            # webcam
  python realtime_sorter.py --source sim:cool --headless --save demo.mp4   # Colab / no screen
 
Background image (needed by the Lab methods)
  The FIRST frame is taken as the empty background, so start the video / webcam with no
  objects in view. Press 'b' to capture it again.
 
Webcam tips
  * Real objects look much bigger than the simulated ones, so for a webcam or video the
    maximum object size is raised automatically (--max-area). If objects still get no box,
    press m to see the detection mask: objects should be white blobs on black.
  * Keep the camera still, use a plain light background, and keep your hand out of view
    if you can (a hand joins the object into one large blob).
 
Keys (window mode)
  q quit | p pause | b re-capture background | m show/hide the detection mask
  1-5  teach mode: store the colour of the largest object in view as red/orange/yellow/green/blue
  s    save the taught colours to the calibration file
"""
 
import argparse
import csv
import os
import sys
import time
 
import cv2
import numpy as np
 
from sorter_core import (COLOURS, METHODS, Sorter, VirtualBins, draw, load_calibration,
                         object_lab, references_from_samples, save_calibration)
 
DEFAULT_CALIB = os.path.join("results", "calibration.json")
 
 
def open_source(source, seed):
    """Returns (read_function, fps). read_function() -> frame or None at the end."""
    if source.startswith("sim:"):
        from conveyor_sim import LIGHTING, ConveyorSim
        if source[4:] not in LIGHTING:
            sys.exit(f"ERROR: unknown lighting '{source[4:]}'. Use one of: {', '.join(LIGHTING)}")
        sim = ConveyorSim(source[4:], n_objects=30, seed=seed)
        it = sim.frames()
        return (lambda: next(it, (None, None, None))[1]), 30.0
    is_camera = source.isdigit()
    cap = cv2.VideoCapture(int(source) if is_camera else source)
    if not cap.isOpened():
        sys.exit(f"ERROR: could not open video source '{source}'")
    fps = cap.get(cv2.CAP_PROP_FPS)
    fps = fps if fps and fps > 1 else 30.0
 
    if is_camera:
        # Webcams (especially on macOS) return empty frames for the first second
        # while they start up and adjust exposure. Wait up to ~5 s for real frames,
        # then skip a few more so the background image is taken after auto-exposure settles.
        print("Waiting for the camera to start (keep the scene empty)...")
        got = 0
        for _ in range(100):
            ok, _frame = cap.read()
            if ok and _frame is not None:
                got += 1
                if got >= 15:
                    break
            else:
                time.sleep(0.05)
        if got == 0:
            sys.exit("ERROR: the camera opened but sent no frames. Check camera permission "
                     "(System Settings > Privacy & Security > Camera), close other apps "
                     "using the camera, or try --source 1")
 
    def read():
        tries = 10 if is_camera else 1        # a webcam can drop an occasional frame
        for _ in range(tries):
            ok, frame = cap.read()
            if ok and frame is not None:
                break
            time.sleep(0.02)
        else:
            cap.release()
            return None
        if frame.shape[1] != 640:                          # work at 640 px width
            frame = cv2.resize(frame, (640, int(frame.shape[0] * 640 / frame.shape[1])))
        return frame
    return read, fps
 
 
def get_calibration(path, method):
    """Load the calibration file; if it is missing, create it from the simulator."""
    if METHODS[method][1] != "lab":
        return None
    if not os.path.exists(path):
        print(f"No calibration at {path} - calibrating on the simulator (normal light)...")
        from evaluate import calibrate
        save_calibration(path, calibrate())
    return load_calibration(path)
 
 
def main():
    ap = argparse.ArgumentParser(description="Real-time virtual colour sorting")
    ap.add_argument("--source", default="sim:normal")
    ap.add_argument("--method", default="improved", choices=list(METHODS))
    ap.add_argument("--calib", default=DEFAULT_CALIB)
    ap.add_argument("--gate", type=float, default=0.75, help="gate line position (0-1 of width)")
    ap.add_argument("--save", default="", help="save the annotated video to this .mp4 file")
    ap.add_argument("--log", default="sort_log.csv", help="CSV log of sorted objects")
    ap.add_argument("--headless", action="store_true", help="no window (Google Colab)")
    ap.add_argument("--max-frames", type=int, default=0, help="stop after N frames (0 = all)")
    ap.add_argument("--seed", type=int, default=1, help="simulator seed")
    ap.add_argument("--min-area", type=int, default=None,
                    help="smallest object in pixels (default 500)")
    ap.add_argument("--max-area", type=int, default=None,
                    help="largest object in pixels (default 20000 for the simulator, "
                         "40%% of the frame for a webcam or video)")
    ap.add_argument("--diff", type=int, default=None,
                    help="background-difference threshold 0-255 (default 20; raise to 30-40 "
                         "if a webcam shows noise, lower if objects are missed)")
    ap.add_argument("--show-mask", action="store_true", help="open the mask window at start")
    args = ap.parse_args()
 
    cal = get_calibration(args.calib, args.method)
    read, src_fps = open_source(args.source, args.seed)
    first = read()
    if first is None:
        sys.exit("ERROR: the source returned no frames")
 
    from sorter_core import DIFF_THRESHOLD, MAX_AREA, MIN_AREA
    is_sim = args.source.startswith("sim:")
    h, w = first.shape[:2]
    max_area = args.max_area or (MAX_AREA if is_sim else int(0.4 * h * w))
    sorter = Sorter(args.method, calibration=cal, background=first,
                    min_area=args.min_area or MIN_AREA, max_area=max_area,
                    diff_threshold=args.diff or DIFF_THRESHOLD)
    print(f"Object size limits: {sorter.min_area} to {sorter.max_area} pixels "
          f"(frame {w} x {h}). Press m to see the detection mask.")
    show_mask = args.show_mask
    bins = VirtualBins(gate_x=args.gate * first.shape[1])
    writer, samples, paused = None, {c: [] for c in COLOURS}, False
    fps_avg, frame, n = 0.0, first, 0
 
    with open(args.log, "w", newline="") as log_file:
        log = csv.writer(log_file)
        log.writerow(["frame", "bin"])
        while True:
            if not paused:
                if n > 0:
                    frame = read()
                    if frame is None:
                        break
                t0 = time.perf_counter()
                dets = sorter.process(frame)
                dt = time.perf_counter() - t0
                fps_avg = 1 / dt if fps_avg == 0 else 0.9 * fps_avg + 0.1 / max(dt, 1e-6)
                for label in bins.update(dets):
                    log.writerow([n, label])
                    print(f"frame {n:5d}: object sorted into the {label} bin")
                n += 1
            out = draw(frame, dets, bins, args.method, fps_avg)
 
            if args.save:
                if writer is None:
                    folder = os.path.dirname(args.save)
                    if folder:
                        os.makedirs(folder, exist_ok=True)
                    writer = cv2.VideoWriter(args.save, cv2.VideoWriter_fourcc(*"mp4v"), src_fps,
                                             (out.shape[1], out.shape[0]))
                writer.write(out)
            if args.max_frames and n >= args.max_frames:
                break
            if args.headless:
                continue
 
            cv2.imshow("Virtual colour sorter", out)
            if show_mask:
                cv2.imshow("Detection mask (white = detected)", sorter.mask(frame))
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            elif key == ord("p"):
                paused = not paused
            elif key == ord("m"):
                show_mask = not show_mask
                if not show_mask:
                    cv2.destroyWindow("Detection mask (white = detected)")
            elif key == ord("b"):
                sorter.set_background(frame)
                print("Background captured - keep the scene empty when you press b")
            elif ord("1") <= key <= ord("5"):
                if sorter.classifier != "lab":
                    print("Teach mode works with the Lab methods (lab_only, improved, flatfield)")
                elif not dets:
                    print("No object in view to teach")
                else:
                    colour = COLOURS[key - ord("1")]
                    biggest = max(dets, key=lambda d: d["area"])
                    samples[colour].append(object_lab(sorter.correct(frame), biggest["contour"]))
                    sorter.references.update(references_from_samples(
                        {c: s for c, s in samples.items() if s}))
                    print(f"Taught {colour}: {len(samples[colour])} sample(s), "
                          f"Lab = {np.round(sorter.references[colour], 1)}")
            elif key == ord("s") and cal is not None:
                cal["references"][args.method] = sorter.references
                save_calibration(args.calib, cal)
                print(f"Calibration saved to {args.calib}")
 
    if writer:
        writer.release()
    if not args.headless:
        cv2.destroyAllWindows()
    print(f"\nProcessed {n} frames. Bin counts: {bins.counts}")
    print(f"Sort log: {args.log}" + (f"   Video: {args.save}" if args.save else ""))
 
 
if __name__ == "__main__":
    main()