"""
sorter_core.py
--------------
Reusable image-processing functions for the
"Illumination-Robust Colour-Based Object Classification and Virtual Sorting System".
 
STAGE 1 - Baseline (HSV thresholds)
    detect_hsv()          BGR -> HSV, one threshold mask per colour, morphology, contours
 
STAGE 2 - Improved (white balance + Lab + Delta-E)
    detect_foreground()   colour-independent detection: difference from an empty-belt image
    gray_world()          simple white balance (illumination correction)
    object_lab()          median CIELAB colour of an object
    delta_e76()           CIE76 colour difference
    classify_lab()        nearest calibrated reference colour
 
OPTIONAL EXTENSION
    flat_field()          per-pixel correction using the empty-belt image (handles uneven light)
 
SHARED
    Sorter                one object that runs any method on a frame
    VirtualBins           counts objects as they cross the gate line
    draw()                bounding boxes, labels and the virtual-bin panel
 
Only OpenCV and NumPy are used.
"""
 
import json
import os
 
import cv2
import numpy as np
 
COLOURS = ["red", "orange", "yellow", "green", "blue"]
UNKNOWN = "unknown"
 
# Colours used to draw boxes and bins (BGR)
DRAW_BGR = {"red": (40, 40, 220), "orange": (0, 140, 255), "yellow": (0, 220, 240),
            "green": (60, 190, 60), "blue": (220, 110, 30), UNKNOWN: (170, 170, 170)}
 
# Methods that can be compared.  name -> (illumination correction, classifier)
METHODS = {
    "baseline":  ("none",       "hsv"),   # Stage 1
    "lab_only":  ("none",       "lab"),   # Lab + Delta-E without correction (ablation)
    "improved":  ("grayworld",  "lab"),   # Stage 2: Gray-World + Lab + Delta-E
    "flatfield": ("flatfield",  "lab"),   # optional extension
}
 
# ======================================================================
# STAGE 1 - BASELINE: HSV THRESHOLD SEGMENTATION
# ======================================================================
# OpenCV HSV ranges: H 0-179, S 0-255, V 0-255.  Red wraps around 0/179, so it has two ranges.
# These are configurable: pass your own dict to detect_hsv() or edit them here.
# S >= 100 keeps the grey belt (S about 10-30 under normal light) out of every mask;
# V >= 50 ignores the dark side rails.
HSV_RANGES = {
    "red":    [((0, 100, 50), (7, 255, 255)), ((165, 100, 50), (179, 255, 255))],
    "orange": [((8, 100, 50), (19, 255, 255))],
    "yellow": [((20, 100, 50), (34, 255, 255))],
    "green":  [((35, 100, 50), (85, 255, 255))],
    "blue":   [((86, 100, 50), (130, 255, 255))],
}
MAX_AREA = 20000        # pixels; a blob bigger than any object (e.g. a tinted belt) is ignored
 
MIN_AREA = 500          # pixels; smaller blobs are treated as noise
OPEN_KERNEL = 5         # morphological opening kernel size (removes small specks)
CLOSE_KERNEL = 9        # morphological closing kernel size (fills small holes)
 
 
def clean_mask(mask, open_k=OPEN_KERNEL, close_k=CLOSE_KERNEL):
    """Morphological opening (erode then dilate) then closing (dilate then erode)."""
    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (open_k, open_k))
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_k, close_k))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k_open)
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k_close)
 
 
def find_objects(mask, min_area=MIN_AREA, max_area=MAX_AREA):
    """Contours of a binary mask -> list of objects {contour, bbox, centroid, area}."""
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    objects = []
    for c in contours:
        area = cv2.contourArea(c)
        if area < min_area or area > max_area:
            continue
        m = cv2.moments(c)
        if m["m00"] == 0:
            continue
        objects.append({"contour": c, "bbox": cv2.boundingRect(c), "area": area,
                        "centroid": (m["m10"] / m["m00"], m["m01"] / m["m00"])})
    return objects
 
 
def _remove_overlaps(dets):
    """
    One object can fall into two neighbouring hue ranges (e.g. half orange, half yellow)
    and give two detections. Keep the larger one when a centroid lies inside another's box.
    """
    dets = sorted(dets, key=lambda d: d["area"], reverse=True)
    kept = []
    for d in dets:
        cx, cy = d["centroid"]
        inside = any(k["bbox"][0] <= cx <= k["bbox"][0] + k["bbox"][2] and
                     k["bbox"][1] <= cy <= k["bbox"][1] + k["bbox"][3] for k in kept)
        if not inside:
            kept.append(d)
    return kept
 
 
def hsv_masks(frame_bgr, ranges=None):
    """Return {colour: cleaned binary mask} using HSV thresholds."""
    ranges = ranges or HSV_RANGES
    hsv = cv2.cvtColor(cv2.GaussianBlur(frame_bgr, (5, 5), 0), cv2.COLOR_BGR2HSV)
    masks = {}
    for colour, parts in ranges.items():
        mask = np.zeros(hsv.shape[:2], np.uint8)
        for lo, hi in parts:
            mask |= cv2.inRange(hsv, np.array(lo, np.uint8), np.array(hi, np.uint8))
        masks[colour] = clean_mask(mask)
    return masks
 
 
def detect_hsv(frame_bgr, ranges=None, min_area=MIN_AREA, max_area=MAX_AREA):
    """Baseline detector + classifier. Returns detections with a 'label'."""
    dets = []
    for colour, mask in hsv_masks(frame_bgr, ranges).items():
        for obj in find_objects(mask, min_area, max_area):
            obj["label"] = colour
            obj["delta_e"] = None
            dets.append(obj)
    return _remove_overlaps(dets)
 
 
# ======================================================================
# STAGE 2 - IMPROVED: WHITE BALANCE + LAB + DELTA-E
# ======================================================================
DIFF_THRESHOLD = 20     # min difference (0-255) from the empty belt to count as object
MAX_DELTA_E = 35.0      # if the nearest reference is further than this -> "unknown"
 
 
def foreground_mask(frame_bgr, background_bgr, threshold=DIFF_THRESHOLD):
    """Cleaned binary mask of pixels that differ from the empty-background image."""
    if background_bgr is None:
        raise ValueError("A background (empty belt) image is needed for the Lab methods")
    if background_bgr.shape != frame_bgr.shape:
        raise ValueError("Background and frame must have the same size")
    diff = cv2.absdiff(cv2.GaussianBlur(frame_bgr, (5, 5), 0),
                       cv2.GaussianBlur(background_bgr, (5, 5), 0))
    return clean_mask((diff.max(axis=2) > threshold).astype(np.uint8) * 255)
 
 
def detect_foreground(frame_bgr, background_bgr, threshold=DIFF_THRESHOLD, min_area=MIN_AREA,
                      max_area=MAX_AREA):
    """
    Colour-independent detection by comparing the frame with an image of the empty belt
    (simple background subtraction). Works for any colour, so detection does not depend on
    colour thresholds that lighting can break.
    """
    return find_objects(foreground_mask(frame_bgr, background_bgr, threshold), min_area, max_area)
 
 
def gray_world(frame_bgr, target_gray=None):
    """
    Gray-World white balance: assumes the average colour of the scene is grey, so each
    channel is scaled until its mean equals the same grey level:
        gain_c = target_gray / mean(channel c)
    target_gray = None  -> classic Gray-World, target = mean of the three channel means
                           (removes a colour cast but keeps the overall brightness)
    target_gray = value -> also normalises brightness to that grey level (we use the
                           scene's mean grey under normal light, measured at calibration),
                           so a dim scene is brightened back to the normal level.
    Limits: one gain per channel for the whole image, so it cannot fix uneven lighting,
    and it is biased when one colour covers a large part of the image.
    """
    f = frame_bgr.astype(np.float32)
    means = np.maximum(f.reshape(-1, 3).mean(axis=0), 1e-6)
    target = means.mean() if target_gray is None else float(target_gray)
    gains = target / means
    return np.clip(f * gains, 0, 255).astype(np.uint8)
 
 
def flat_field(frame_bgr, background_bgr, target_bgr):
    """
    OPTIONAL EXTENSION. Per-pixel, per-channel correction using the empty-belt image:
        corrected = frame / smooth(background) * target
    target = belt colour under normal light. Also corrects uneven and dim light,
    but needs an empty-belt image taken under the same lighting.
    """
    h, w = background_bgr.shape[:2]
    small = cv2.resize(background_bgr, (max(1, w // 8), max(1, h // 8)), interpolation=cv2.INTER_AREA)
    illum = cv2.resize(cv2.GaussianBlur(small, (0, 0), 3), (w, h)).astype(np.float32)
    out = frame_bgr.astype(np.float32) / (illum + 1.0) * np.asarray(target_bgr, np.float32)
    return np.clip(out, 0, 255).astype(np.uint8)
 
 
def to_lab(pixels_bgr):
    """uint8 BGR pixels (N,3) -> CIELAB with L in 0..100 and a, b roughly -128..127."""
    px = np.asarray(pixels_bgr, np.float32).reshape(-1, 1, 3) / 255.0
    return cv2.cvtColor(px, cv2.COLOR_BGR2LAB).reshape(-1, 3)
 
 
def object_lab(image_bgr, contour):
    """
    Median Lab colour of an object. The mask is eroded first so edge pixels that mix with
    the belt or the shadow are ignored; the median ignores the small bright highlight.
    """
    x, y, w, h = cv2.boundingRect(contour)
    mask = np.zeros((h, w), np.uint8)
    cv2.drawContours(mask, [contour - [x, y]], -1, 255, -1)
    k = max(3, int(min(w, h) * 0.25) | 1)
    inner = cv2.erode(mask, np.ones((k, k), np.uint8))
    if cv2.countNonZero(inner) < 20:
        inner = mask
    pixels = image_bgr[y:y + h, x:x + w][inner > 0]
    return np.median(to_lab(pixels), axis=0)
 
 
def delta_e76(lab1, lab2):
    """CIE76 colour difference: Euclidean distance in Lab space."""
    d = np.asarray(lab1, np.float64) - np.asarray(lab2, np.float64)
    return float(np.sqrt(np.sum(d * d)))
 
 
def classify_lab(lab, references, max_delta_e=MAX_DELTA_E):
    """Nearest reference colour. Returns (label, delta_e)."""
    if not references:
        raise ValueError("No reference colours - run calibration first")
    best, best_de = UNKNOWN, float("inf")
    for name, ref in references.items():
        de = delta_e76(lab, ref)
        if de < best_de:
            best, best_de = name, de
    if best_de > max_delta_e:
        return UNKNOWN, best_de
    return best, best_de
 
 
# ----------------------------------------------------------------------
# Calibration: reference colours are measured, not typed in
# ----------------------------------------------------------------------
def references_from_samples(samples):
    """samples: {colour: [lab, lab, ...]} -> {colour: median lab}"""
    refs = {c: [round(float(v), 2) for v in np.median(np.array(s), axis=0)]
            for c, s in samples.items() if len(s) > 0}
    if not refs:
        raise ValueError("No calibration samples were collected")
    return refs
 
 
def save_calibration(path, data):
    folder = os.path.dirname(path)
    if folder:
        os.makedirs(folder, exist_ok=True)
    with open(path, "w") as f:
        json.dump(data, f, indent=2)
 
 
def load_calibration(path):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Calibration file not found: {path}. Run evaluate.py or "
                                f"'python realtime_sorter.py --calibrate' first.")
    with open(path) as f:
        return json.load(f)
 
 
# ======================================================================
# ONE INTERFACE FOR ALL METHODS
# ======================================================================
class Sorter:
    """
    sorter = Sorter("improved", calibration=cal, background=empty_belt_frame)
    detections = sorter.process(frame)
    Each detection: {bbox, centroid, area, contour, label, delta_e}
    """
 
    def __init__(self, method="improved", calibration=None, background=None, hsv_ranges=None,
                 min_area=MIN_AREA, max_area=MAX_AREA, diff_threshold=DIFF_THRESHOLD):
        if method not in METHODS:
            raise ValueError(f"Unknown method '{method}'. Choose from {list(METHODS)}")
        self.method = method
        self.correction, self.classifier = METHODS[method]
        self.hsv_ranges = hsv_ranges
        self.min_area, self.max_area = min_area, max_area
        self.diff_threshold = diff_threshold
        self.background = background
        self.references = None
        self.belt_target = None
        self.gray_target = None
        if self.classifier == "lab":
            if calibration is None:
                raise ValueError(f"Method '{method}' needs a calibration (reference colours)")
            if method not in calibration.get("references", {}):
                raise ValueError(f"Calibration file has no references for method '{method}'")
            self.references = calibration["references"][method]
            self.belt_target = calibration.get("belt_bgr")
            self.gray_target = calibration.get("gray_target")
 
    def set_background(self, frame_bgr):
        self.background = frame_bgr.copy()
 
    def mask(self, frame_bgr):
        """The binary mask this method detects objects from (for the debug view)."""
        if self.classifier == "hsv":
            out = np.zeros(frame_bgr.shape[:2], np.uint8)
            for m in hsv_masks(frame_bgr, self.hsv_ranges).values():
                out |= m
            return out
        return foreground_mask(frame_bgr, self.background, self.diff_threshold)
 
    def correct(self, frame_bgr):
        """Apply this method's illumination correction."""
        if self.correction == "grayworld":
            return gray_world(frame_bgr, self.gray_target)
        if self.correction == "flatfield":
            if self.background is None or self.belt_target is None:
                raise ValueError("Flat-field needs a background image and a belt colour")
            return flat_field(frame_bgr, self.background, self.belt_target)
        return frame_bgr
 
    def process(self, frame_bgr):
        if frame_bgr is None or frame_bgr.ndim != 3:
            raise ValueError("Expected a colour (BGR) frame")
        if self.classifier == "hsv":
            return detect_hsv(frame_bgr, self.hsv_ranges, self.min_area, self.max_area)
        dets = detect_foreground(frame_bgr, self.background, self.diff_threshold,
                                 self.min_area, self.max_area)
        corrected = self.correct(frame_bgr)
        for d in dets:
            d["lab"] = object_lab(corrected, d["contour"])
            d["label"], d["delta_e"] = classify_lab(d["lab"], self.references)
        return dets
 
 
# ======================================================================
# VIRTUAL SORTING
# ======================================================================
class VirtualBins:
    """
    Counts each object once, when its centroid crosses a vertical gate line.
    Objects are matched to the previous frame by nearest centroid (simple tracking).
    """
 
    def __init__(self, gate_x, max_jump=40):
        self.gate_x, self.max_jump = gate_x, max_jump
        self.prev = []
        self.counts = {c: 0 for c in COLOURS + [UNKNOWN]}
        self.recent = []            # (label, frames_left) for the flash effect
 
    def update(self, detections):
        sorted_now = []
        for d in detections:
            cx, cy = d["centroid"]
            if not self.prev:
                continue
            px, py = min(self.prev, key=lambda p: (p[0] - cx) ** 2 + (p[1] - cy) ** 2)
            if np.hypot(px - cx, py - cy) <= self.max_jump and px < self.gate_x <= cx:
                self.counts[d["label"]] += 1
                sorted_now.append(d["label"])
                self.recent.append([d["label"], 8])
        self.prev = [d["centroid"] for d in detections]
        self.recent = [[l, n - 1] for l, n in self.recent if n > 1]
        return sorted_now
 
 
def draw(frame_bgr, detections, bins=None, method="", fps=None, panel_width=190):
    """Draw boxes, labels, the gate line and the virtual-bin panel."""
    out = frame_bgr.copy()
    H, W = out.shape[:2]
    for d in detections:
        x, y, w, h = d["bbox"]
        col = DRAW_BGR.get(d["label"], DRAW_BGR[UNKNOWN])
        cv2.rectangle(out, (x, y), (x + w, y + h), col, 2)
        text = d["label"] if d.get("delta_e") is None else f"{d['label']} dE={d['delta_e']:.0f}"
        cv2.putText(out, text, (x, max(14, y - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 2)
    if bins is not None:
        g = int(bins.gate_x)
        cv2.line(out, (g, 0), (g, H), (255, 255, 255), 2)
        cv2.putText(out, "GATE", (g + 4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
    info = f"method: {method}" + (f"   FPS: {fps:.0f}" if fps else "")
    cv2.putText(out, info, (8, H - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    if bins is None:
        return out
 
    panel = np.full((H, panel_width, 3), 30, np.uint8)
    cv2.putText(panel, "VIRTUAL BINS", (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
    names = COLOURS + [UNKNOWN]
    row = (H - 40) // len(names)
    flashing = {l for l, _ in bins.recent}
    for i, name in enumerate(names):
        y0 = 34 + i * row
        fill = -1 if name in flashing else 2            # bin fills when it receives an object
        cv2.rectangle(panel, (10, y0), (40, y0 + row - 10), DRAW_BGR[name], fill)
        cv2.putText(panel, f"{name}: {bins.counts[name]}", (50, y0 + row // 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    return np.hstack([out, panel])