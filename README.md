# Illumination-Robust Colour-Based Object Classification and Virtual Sorting System Using OpenCV

IVP mini project. Software only: Python, OpenCV and NumPy. No hardware, Arduino or real conveyor.

The program detects red, orange, yellow, green and blue objects on a (simulated) conveyor,
classifies their colour and counts them into virtual bins. It compares a simple HSV-threshold
baseline with an improved method (Gray-World white balance + CIELAB + Delta-E) under five
lighting conditions, using videos with known ground-truth labels.

## Files

| File | Purpose |
| --- | --- |
| `sorter_core.py` | All image-processing functions: HSV baseline, background difference, Gray-World, Lab, Delta-E, calibration helpers, `Sorter` class, virtual bins, drawing |
| `conveyor_sim.py` | Reproducible simulated conveyor videos + ground-truth labels (CSV) |
| `realtime_sorter.py` | Virtual sorting demo: simulator, webcam or your own video |
| `evaluate.py` | Calibration + fair comparison: accuracy tables, confusion matrices, graphs, FPS, stress test |
| `IVP_Colour_Sorting.ipynb` | The whole project step by step (Jupyter / Google Colab) |
| `requirements.txt` | Python packages |
| `results/` | Results of our run (created by `evaluate.py`) |

## Methods compared

| Name | Correction | Classifier | Role |
| --- | --- | --- | --- |
| `baseline` | none | HSV thresholds | Stage 1 |
| `lab_only` | none | Lab + Delta-E | Ablation: shows what correction adds |
| `improved` | Gray-World white balance | Lab + Delta-E | Stage 2 (main method) |
| `flatfield` | per-pixel flat-field | Lab + Delta-E | Optional extension |

## Setup in VS Code (Windows, macOS or Linux)

1. Install Python 3.9 or newer and VS Code with the Python extension.
2. Unzip the project and open the folder in VS Code (File > Open Folder).
3. Open a terminal (Terminal > New Terminal) and run:

```bash
python -m venv .venv
# Windows:      .venv\Scripts\activate
# macOS/Linux:  source .venv/bin/activate
pip install -r requirements.txt
```

4. In VS Code, select the `.venv` interpreter (Ctrl+Shift+P > "Python: Select Interpreter").

## Run it in stages

**Stage 1 - baseline only** (a window opens; press `q` to quit, `p` to pause):

```bash
python realtime_sorter.py --source sim:normal --method baseline
python realtime_sorter.py --source sim:cool   --method baseline      # watch errors appear
```

**Stage 2 - improved method** (the first run calibrates automatically if
`results/calibration.json` does not exist):

```bash
python realtime_sorter.py --source sim:cool --method improved
python realtime_sorter.py --source sim:uneven --method flatfield     # optional extension
```

**Stage 3 - evaluation** (about 5 minutes; `--quick` takes about 1 minute):

```bash
python evaluate.py
python evaluate.py --quick
```

Outputs in `results/`: `accuracy_table.csv`, `overall.csv`, `predictions.csv`,
`confusion_<method>.png/.csv`, `accuracy_by_lighting.png`, `stress_test.png/.csv`,
`lighting_examples.png`, `pipeline_baseline_vs_improved.png`, `calibration.json`.

**Optional - save a test video with labels**:

```bash
python conveyor_sim.py --lighting warm --objects 30 --seed 1 --out videos/warm.mp4
```

## Webcam or your own video

```bash
python realtime_sorter.py --source 0 --method improved          # webcam 0
python realtime_sorter.py --source myvideo.mp4 --method improved
```

* The first frame is used as the empty background, so start with no objects in view
  (press `b` to capture the background again).
* Use a plain, light-grey or white background and move objects from left to right.
* The reference colours come from the simulator. For real objects, hold each object in
  view and press `1`-`5` (red, orange, yellow, green, blue), then `s` to save.

## Google Colab

1. Zip the project folder as `ivp_colour_sorting.zip` (the provided zip is already in this form).
2. Open https://colab.research.google.com, File > Upload notebook > `IVP_Colour_Sorting.ipynb`.
3. Upload `ivp_colour_sorting.zip` in the Files panel (folder icon on the left).
4. Runtime > Run all. The first cell unzips and installs everything.

Colab has no display window, so the demo uses `--headless --save` and the notebook plays
the saved video. The webcam does not work in Colab.

## Command-line options

`realtime_sorter.py`: `--source`, `--method {baseline,lab_only,improved,flatfield}`,
`--calib`, `--gate` (0-1), `--save out.mp4`, `--log sort_log.csv`, `--headless`,
`--max-frames N`, `--seed`.

`evaluate.py`: `--objects N`, `--seed`, `--quick`, `--no-stress`.

## Troubleshooting

| Problem | Fix |
| --- | --- |
| `ModuleNotFoundError: cv2` | `pip install -r requirements.txt` in the active environment |
| Window does not open (server / Colab) | add `--headless --save out.mp4` |
| `could not open video source '0'` | another app is using the webcam, or try `--source 1` |
| Everything is detected as one big object | the first frame was not empty: press `b` with an empty scene |
| Wrong colours on real objects | teach the colours with keys `1`-`5`, then `s` |
| Saved .mp4 does not play in a browser | it uses the mp4v codec; open it in VLC, or re-encode with ffmpeg (the notebook does this) |

## Limitations (please read)

* All reported numbers come from simulated images. Real cameras add auto-exposure, automatic
  white balance, motion blur and glossy reflections, so real accuracy will differ.
* Gray-World assumes the scene is grey on average. It is biased when one colour fills much of
  the image, and it cannot correct uneven lighting.
* The Lab methods need an empty-background image taken under the same lighting.
* The method is illumination-robust within the tested range, not illumination-invariant.
