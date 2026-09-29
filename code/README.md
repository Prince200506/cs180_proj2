# CS180 Project 2 — Code

**Fun with Filters and Frequencies!** ([project spec](https://cal-cs180.github.io/fa26/hw/proj2/index.html))

This folder contains the complete, runnable code for CS180 Project 2 at UC Berkeley.

## Contents

| File | Description |
|---|---|
| `main.ipynb` | The main notebook (35 cells, 17 code cells): Part 1 (convolution from scratch, finite-difference edges, Derivative of Gaussian) and Part 2 (unsharp masking, hybrid images, multiresolution blending). Self-contained — just open and run. |
| `hybrid_image_starter.py` | Image alignment + hybrid-image pipeline for Part 2.2. Aligns a test pair interactively and writes the filtered/merged outputs to `result/`. |
| `utils.py` | Alignment helpers (`align_images`, point selection, recentering) plus `convolve2d_custom` / `convolve2d_scipy`, used by both the notebook and the starter script. |

## Requirements

- Python 3.9+
- `numpy`, `matplotlib`, `scipy`
- `opencv-python`
- `scikit-image` (imported by `utils.py`, which the notebook also uses)
- Jupyter (`notebook` or `jupyterlab`) to run `main.ipynb`

Install everything with:

```bash
pip install numpy matplotlib scipy opencv-python scikit-image jupyter
```

## How to run the notebook

All paths in the notebook are relative to this folder, so start Jupyter **from `code/`**:

```bash
cd code
jupyter notebook main.ipynb
```

Then run the cells top to bottom (**Kernel → Restart & Run All**).

The notebook expects input images at `../images/` and the precomputed Part 2.2
outputs at `../result/` (repo-root layout, as on the `main` branch). These data folders
are intentionally **not** part of this submission branch — place them next to `code/`
if you want to run the notebook end to end. The notebook itself never writes to
`../result/`; it only reads from it.

Expected runtime is several minutes (the from-scratch 2-loop convolution is pure NumPy
and intentionally unoptimized — that is the point of Part 1.1).

## How to run the alignment script (Part 2.2)

`hybrid_image_starter.py` regenerates the aligned / blurred / high-pass / merged images
for a test pair. It is **interactive**: a window pops up and you click 2 corresponding
points on each image to align them. The script refers to `images/` and `result/` relative
to the current working directory, so run it **from the repository root** with `code/` on
the Python path (so that `from utils import align_images` resolves):

```bash
PYTHONPATH=code python code/hybrid_image_starter.py
```

- As committed, the script is set up for **test 3**: both `idx` and the filenames
  (`xiaomi.jpg` / `tiger.jpg`) at the bottom of the script refer to `images/test3/`.
  To run another pair, edit `idx` **and** the two filenames accordingly.
- Outputs are written to `result/test{idx}/` (created automatically):
  `aligned_low.png`, `aligned_high.png`, `blurred.png`, `high_pass.png`, `merged.png`.
- `main.ipynb` (Part 2.2) visualizes these outputs, including their Fourier spectra.

## Notes on paths

The code is kept exactly as authored (Windows development machine):

- In `main.ipynb` (Part 1.2), the cameraman image is read with a Windows-style path
  (`..\images\cameraman.png`). It runs as-is on Windows; on macOS/Linux, change the
  backslashes to forward slashes (`../images/cameraman.png`) in that cell.
- `hybrid_image_starter.py` uses `images/...` and `result/...` relative to the working
  directory — hence the repo-root invocation above.

## Submission layout

```
code/
├── main.ipynb               # main notebook (Part 1 + Part 2)
├── hybrid_image_starter.py  # alignment + hybrid pipeline (Part 2.2)
├── utils.py                 # alignment helpers + convolution
└── README.md                # this file
web/
└── page.pdf                 # project webpage as PDF
```
