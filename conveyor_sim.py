"""
conveyor_sim.py
---------------
Software "conveyor belt": generates reproducible test videos of coloured objects
moving from left to right across a grey belt, under different lighting, together
with ground-truth labels for every object in every frame.

Why a simulator?
  * No hardware is needed.
  * The same objects can be shown under every lighting condition (fair comparison).
  * The true colour and position of every object is known, so accuracy can be measured.

Lighting conditions (LIGHTING below)
  normal : white light
  warm   : tungsten / incandescent bulb  -> strong orange colour cast
  cool   : cool-white LED                -> blue colour cast
  dim    : 45 % brightness, more sensor noise
  uneven : left side of the belt much darker than the right side

Command line
  python conveyor_sim.py --lighting warm --objects 30 --seed 1 --out videos/warm.mp4
  -> writes videos/warm.mp4 and videos/warm_labels.csv
"""

import argparse
import csv
import os

import cv2
import numpy as np

COLOURS = ["red", "orange", "yellow", "green", "blue"]

# "Paint" colour of each object class (BGR) as seen under white light
PAINT_BGR = {
    "red": (45, 40, 200),
    "orange": (30, 120, 235),
    "yellow": (40, 205, 225),
    "green": (60, 165, 55),
    "blue": (185, 95, 35),
}

# name: (channel gains B, G, R), brightness, noise sigma, left-edge light level for a ramp (None = even)
LIGHTING = {
    "normal": ((1.00, 1.00, 1.00), 1.00, 3.0, None),
    "warm":   ((0.75, 0.92, 1.10), 1.00, 3.0, None),
    "cool":   ((1.12, 1.00, 0.80), 1.00, 3.0, None),
    "dim":    ((1.00, 1.00, 1.00), 0.45, 5.0, None),
    "uneven": ((1.00, 1.00, 1.00), 1.00, 3.0, 0.45),
}
WARM_GAINS = np.array(LIGHTING["warm"][0], np.float32)


def warm_cast(strength):
    """Lighting tuple for a warm cast of given strength (0 = none, 1 = 'warm', 2 = twice as strong)."""
    gains = tuple(float(g) for g in 1 + strength * (WARM_GAINS - 1))
    return (gains, 1.0, 3.0, None)

BELT_TOP, BELT_BOTTOM = 60, 300      # belt rows; above and below are dark side rails


class ConveyorSim:
    """
    Deterministic simulator. Every frame can be rendered on its own with frame(t),
    so the same seed always gives exactly the same video.
    """

    def __init__(self, lighting="normal", n_objects=30, seed=0, width=640, height=360,
                 speed=5, empty_frames=30):
        """lighting: a name from LIGHTING, or a tuple (gains, brightness, noise, ramp_left)."""
        if isinstance(lighting, str):
            if lighting not in LIGHTING:
                raise ValueError(f"Unknown lighting '{lighting}'. Choose from {list(LIGHTING)}")
            light = LIGHTING[lighting]
        else:
            light = lighting
        if n_objects < 1:
            raise ValueError("n_objects must be at least 1")
        self.lighting, self.seed = lighting, seed
        self.W, self.H, self.speed = width, height, speed
        self.empty_frames = empty_frames

        gains, brightness, self.noise, ramp_left = light
        self.gains = np.array(gains, np.float32) * brightness
        ramp = (np.linspace(ramp_left, 1.15, width, dtype=np.float32) if ramp_left is not None
                else np.ones(width, np.float32))
        vignette = 1.0 - 0.08 * np.abs(np.linspace(-1, 1, height, dtype=np.float32))
        self.light_map = (vignette[:, None] * ramp[None, :])[..., None]

        # The object list depends only on the seed, NOT on the lighting,
        # so every lighting condition shows the same objects in the same order.
        rng = np.random.default_rng(seed)
        tex = cv2.GaussianBlur(rng.normal(0, 6, (height, width)).astype(np.float32), (3, 3), 0)
        self.belt = np.dstack([np.full((height, width), v, np.float32) + tex for v in (120, 124, 126)])
        self.belt[:BELT_TOP] = 45
        self.belt[BELT_BOTTOM:] = 45

        self.objects, t = [], empty_frames
        for i in range(n_objects):
            r = int(rng.integers(26, 38))
            self.objects.append({
                "id": i,
                "colour": COLOURS[int(rng.integers(len(COLOURS)))],
                "shape": ["circle", "square", "ellipse"][int(rng.integers(3))],
                "r": r,
                "y": int(rng.integers(BELT_TOP + 50, BELT_BOTTOM - 50)),
                "start": t,                                   # frame when it enters on the left
                "jitter": rng.uniform(0.9, 1.1, 3).astype(np.float32),  # +-10 % paint variation
                "angle": float(rng.uniform(0, 180)),
            })
            t += int(rng.integers(26, 38))                    # gap to the next object
        last = self.objects[-1]
        self.n_frames = last["start"] + int((width + 2 * last["r"] + 10) / speed)

    # ------------------------------------------------------------------
    def object_x(self, o, t):
        return -o["r"] + self.speed * (t - o["start"])

    def labels(self, t):
        """Ground truth for frame t: objects at least partly in view."""
        out = []
        for o in self.objects:
            x = self.object_x(o, t)
            if t >= o["start"] and -o["r"] < x < self.W + o["r"]:
                out.append({"frame": t, "object_id": o["id"], "colour": o["colour"],
                            "cx": x, "cy": o["y"], "radius": o["r"],
                            "fully_visible": int(x - 1.2 * o["r"] > 0 and x + 1.2 * o["r"] < self.W)})
        return out

    def _light(self, scene, t):
        """Apply the lighting model and sensor noise: I = clip(S * M * g + n)."""
        img = scene * self.light_map * self.gains[None, None, :]
        noise_rng = np.random.default_rng(self.seed * 100003 + t)   # reproducible per frame
        img += noise_rng.normal(0, self.noise, img.shape).astype(np.float32)
        return np.clip(img, 0, 255).astype(np.uint8)

    def background(self):
        """Empty belt under this lighting (same as the first frames of the video)."""
        return self._light(self.belt.copy(), 0)

    def frame(self, t):
        """Render frame t (0 <= t < n_frames)."""
        scene = self.belt.copy()
        for g in self.labels(t):
            self._draw(scene, self.objects[g["object_id"]], int(g["cx"]))
        return self._light(scene, t)

    def frames(self):
        """Yields (frame_index, frame, labels) for the whole video."""
        for t in range(self.n_frames):
            yield t, self.frame(t), self.labels(t)

    # ------------------------------------------------------------------
    def _draw(self, scene, o, x):
        """Draw one object (shape, shading, highlight, soft shadow) in a small window."""
        y, r = o["y"], o["r"]
        pad = 2 * r + 12
        x0, x1 = max(0, x - pad), min(self.W, x + pad)
        y0, y1 = max(0, y - pad), min(self.H, y + pad)
        if x1 <= x0:
            return
        win = scene[y0:y1, x0:x1]
        lx, ly = x - x0, y - y0
        mask = np.zeros(win.shape[:2], np.uint8)
        if o["shape"] == "circle":
            cv2.circle(mask, (lx, ly), r, 255, -1, cv2.LINE_AA)
        elif o["shape"] == "square":
            box = cv2.boxPoints(((lx, ly), (1.6 * r, 1.6 * r), o["angle"])).astype(np.int32)
            cv2.fillPoly(mask, [box], 255, cv2.LINE_AA)
        else:
            cv2.ellipse(mask, (lx, ly), (r, int(0.65 * r)), o["angle"], 0, 360, 255, -1, cv2.LINE_AA)

        shifted = np.zeros_like(mask)                       # shadow, offset down-right
        shifted[5:, 4:] = mask[:-5, :-4]
        shadow = cv2.GaussianBlur(shifted, (0, 0), 4).astype(np.float32) / 255
        win *= (1 - 0.3 * shadow)[..., None]

        yy, xx = np.ogrid[:win.shape[0], :win.shape[1]]     # brighter centre, darker edges
        shade = np.clip(1.08 - 0.3 * np.sqrt((xx - lx) ** 2 + (yy - ly) ** 2) / (1.3 * r), 0.7, 1.08)
        colour = np.array(PAINT_BGR[o["colour"]], np.float32) * o["jitter"]
        a = (mask.astype(np.float32) / 255)[..., None]
        win[:] = win * (1 - a) + colour * shade[..., None].astype(np.float32) * a
        cv2.circle(win, (lx - r // 3, ly - r // 3), max(2, r // 7), (245, 245, 245), -1, cv2.LINE_AA)


def save_video(sim, path):
    """Write the video and a CSV with one row per object per frame."""
    folder = os.path.dirname(path)
    if folder:
        os.makedirs(folder, exist_ok=True)
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), 30, (sim.W, sim.H))
    if not writer.isOpened():
        raise RuntimeError(f"Could not open video writer for {path}")
    label_path = os.path.splitext(path)[0] + "_labels.csv"
    with open(label_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["frame", "object_id", "colour", "cx", "cy",
                                          "radius", "fully_visible"])
        w.writeheader()
        for t, frame, labels in sim.frames():
            writer.write(frame)
            w.writerows(labels)
    writer.release()
    return label_path


def main():
    ap = argparse.ArgumentParser(description="Generate a simulated conveyor video with labels")
    ap.add_argument("--lighting", default="normal", choices=list(LIGHTING))
    ap.add_argument("--objects", type=int, default=30)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", default="videos/conveyor_normal.mp4")
    args = ap.parse_args()
    sim = ConveyorSim(args.lighting, args.objects, args.seed)
    labels = save_video(sim, args.out)
    print(f"Saved {sim.n_frames} frames to {args.out} and labels to {labels}")


if __name__ == "__main__":
    main()
