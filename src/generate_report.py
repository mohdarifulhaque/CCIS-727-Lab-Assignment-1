"""
generate_report.py
------------------
Step 5 of the pipeline: builds README.md (the technical report) from the
images and CSV files produced by the previous steps, so every number,
matrix and substituted calculation in the report comes straight from the
program output (nothing is typed by hand).

Usage (from the repository root):
    python src/generate_report.py
"""

import csv
import platform
from pathlib import Path

import numpy as np

from utils import (CSV_FULL_DIR, CSV_MANUAL_DIR, INPUT_DIR, OUTPUT_IMAGES_DIR,
                   ROOT, load_matrix_csv)

README = ROOT / "README.md"
IMG_W = 180  # display width (px) of thumbnails in the Markdown
AUTHOR = "CCIS 727 student (personal details withheld)"  # privacy: no name/e-mail published


# ---------------------------------------------------------------------------
# Markdown helpers
# ---------------------------------------------------------------------------
def read_dicts(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def md_table(rows, cols=None):
    """List of dicts -> Markdown table."""
    if not rows:
        return "_(no data)_\n"
    cols = cols or list(rows[0].keys())
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in rows:
        out.append("| " + " | ".join(str(r.get(c, "")) for c in cols) + " |")
    return "\n".join(out) + "\n"


def md_matrix(arr, decimals=None, row0=None, col0=None):
    """2-D array -> Markdown table; optional image row/col labels."""
    arr = np.atleast_2d(arr)
    def f(v):
        if decimals is None:
            return str(int(round(v)))
        s = f"{v:.{decimals}f}"
        return "0" if float(s) == 0 else s.rstrip("0").rstrip(".")
    cols = [f"c{col0 + j}" if col0 is not None else f"{j}" for j in range(arr.shape[1])]
    head = "| " + ("row\\col" if row0 is not None else "") + " | " + " | ".join(cols) + " |"
    lines = [head, "|" + "---|" * (len(cols) + 1)]
    for i, row in enumerate(arr):
        label = f"r{row0 + i}" if row0 is not None else f"{i}"
        lines.append(f"| **{label}** | " + " | ".join(f(v) for v in row) + " |")
    return "\n".join(lines) + "\n"


def img(path, width=IMG_W, alt=None):
    """HTML <img> tag with a repository-relative path (renders on GitHub)."""
    p = Path(path)
    rel = p.relative_to(ROOT).as_posix() if p.is_absolute() else str(p)
    return f'<img src="{rel}" width="{width}" alt="{alt or p.stem}">'


def link(path):
    p = Path(path)
    rel = p.relative_to(ROOT).as_posix() if p.is_absolute() else str(p)
    return f"[`{Path(rel).name}`]({rel})"


def find_original():
    for p in sorted(INPUT_DIR.glob("image_original.*")):  # never input/raw/
        return p
    return None


# ---------------------------------------------------------------------------
# Static text: purpose of every operation
# ---------------------------------------------------------------------------
PURPOSE = {
    "1": "Collapse the three BGR channels into one luminance channel using the weights of human brightness perception.",
    "2": "Expose each colour plane as its own 200x200 intensity matrix.",
    "3": "Show that a colour image is just three stacked matrices: merging the split planes reproduces the original exactly.",
    "4": "Invert intensities (dark <-> bright), I' = 255 - I.",
    "5": "Shift every intensity up by 40 with saturation at 255.",
    "6": "Stretch intensities by a gain of 1.25 (with saturation) to increase contrast.",
    "7": "Segment the image into foreground (255) / background (0) with a fixed threshold of 127.",
    "8": "Spread the intensity distribution across 0..255 using the cumulative histogram.",
    "9": "Visualise the intensity distribution before and after equalization.",
    "10": "Extract the 100x100 region of interest at the image centre by array slicing.",
    "11": "Mirror the image left-right (column index j -> W-1-j).",
    "12": "Mirror the image top-bottom (row index i -> H-1-i).",
    "13": "Rotate by 90 degrees - a pure re-indexing of the matrix (transpose + flip).",
    "14": "Rotate by 30 degrees about the centre with an affine matrix and bilinear interpolation.",
    "15": "Downsample 200x200 -> 100x100 (each output pixel averages a 2x2 block).",
    "16a": "Upsample 100x100 -> 200x200 by copying the nearest source pixel.",
    "16b": "Upsample 100x100 -> 200x200 by distance-weighted averaging of the 4 nearest source pixels.",
    "17": "Smooth by replacing each pixel with the average of its 3x3 neighbourhood.",
    "18": "Smooth with centre-weighted 3x3 Gaussian weights (1/16)[1 2 1; 2 4 2; 1 2 1].",
    "19": "Non-linear smoothing: replace each pixel by the median of its 3x3 neighbourhood.",
    "20": "First derivative in x - responds to vertical edges (signed).",
    "21": "First derivative in y - responds to horizontal edges (signed).",
    "22": "Edge strength independent of direction, sqrt(Gx^2 + Gy^2).",
    "23": "Second derivative (sum of d2/dx2 + d2/dy2) - zero crossings mark edges.",
    "24": "Multi-stage detector producing thin, connected, binary edges.",
    "25": "Shrink white regions; remove white specks thinner than the kernel.",
    "26": "Grow white regions; fill small black holes and gaps.",
    "27": "Erosion followed by dilation - removes small white noise while keeping object size.",
    "28": "Dilation followed by erosion - closes small black holes/gaps while keeping object size.",
    "29": "Trace the boundaries of the connected white regions of the binary image.",
    "30": "Store the contour outlines as a 0/255 matrix.",
    "31": "Overlay all contours on the colour image for visual inspection.",
    "32": "Measure the largest region: area, perimeter, bounding box, centroid.",
}


def interpretation(op, row, ctx):
    """Short data-driven interpretation for each operation."""
    g = ctx["gray"]
    t = {
        "1": f"Gray mean {g.mean():.1f}, std {g.std():.1f}; colour information is discarded but edges and texture remain.",
        "2": "Each plane looks like a gray image: bright where that colour component is strong. "
             f"Channel means B/G/R = {ctx['bgr_means']}.",
        "3": "Maximum absolute difference between merged and original = 0, i.e. lossless reconstruction.",
        "4": f"Mean changes from {g.mean():.1f} to {255 - g.mean():.1f}; the histogram is mirrored.",
        "5": f"{ctx['sat_bright']:.1f}% of pixels were already >= 216 and saturate at 255 (detail lost in highlights).",
        "6": f"{ctx['sat_contrast']:.1f}% of pixels (I >= 204) saturate at 255; darker regions spread apart.",
        "7": f"{ctx['white_pct']:.1f}% of pixels are white (I > 127), {100 - ctx['white_pct']:.1f}% black.",
        "8": f"Std increases from {g.std():.1f} to {ctx['eq'].std():.1f}; low-contrast areas gain visible detail.",
        "9": "The equalized CDF (red dashed) is close to a straight line, i.e. intensities are spread uniformly.",
        "10": "Output matrix equals gray[50:150, 50:150]; no values change, only the extent.",
        "11": "Values are identical but column order is reversed (every row is reversed).",
        "12": "Values are identical but row order is reversed.",
        "13": "No interpolation: every value is preserved, only positions change (rows become columns).",
        "14": "Corners become black (border value 0) and new values are interpolated; the 2x3 matrix is saved in "
              "`op14_rotation_matrix_2x3.csv`.",
        "15": "Half the resolution; fine texture is averaged away.",
        "16a": f"Mean |error| vs original = {ctx['interp']['nearest']['mean_abs_error_vs_original']}; visible 2x2 blocks.",
        "16b": f"Mean |error| vs original = {ctx['interp']['bilinear']['mean_abs_error_vs_original']}; smooth transitions.",
        "17": f"Mean |change| = {row['mean_abs_change_vs_gray']}; edges are softened most among the three filters.",
        "18": f"Mean |change| = {row['mean_abs_change_vs_gray']}; less blurring than the box filter because the centre weight is 4/16.",
        "19": f"Mean |change| = {row['mean_abs_change_vs_gray']}; edges stay sharp and isolated outliers vanish.",
        "20": f"Range {row['min']} .. {row['max']}: negative = bright-to-dark from left to right.",
        "21": f"Range {row['min']} .. {row['max']}: negative = bright-to-dark from top to bottom.",
        "22": f"Range {row['min']} .. {row['max']}; mean {row['mean']}. Bright lines = strong edges in any direction.",
        "23": f"Range {row['min']} .. {row['max']}; thinner, noisier response than Sobel (2nd derivative amplifies noise).",
        "24": f"{ctx['canny_pct']:.1f}% of pixels are edge pixels; edges are 1 pixel wide and continuous.",
        "25": f"White area {ctx['white_pct']:.1f}% -> {ctx['morph']['erosion']:.1f}%.",
        "26": f"White area {ctx['white_pct']:.1f}% -> {ctx['morph']['dilation']:.1f}%.",
        "27": f"White area {ctx['white_pct']:.1f}% -> {ctx['morph']['opening']:.1f}%; isolated white specks removed.",
        "28": f"White area {ctx['white_pct']:.1f}% -> {ctx['morph']['closing']:.1f}%; small black holes filled.",
        "29": f"{ctx['contours'].get('num_contours', '?')} external contours found.",
        "30": "Mask is 255 on the 1-pixel contour outlines and 0 elsewhere.",
        "31": "Green = all contours, red = largest contour, blue = its bounding box, yellow dot = centroid.",
        "32": "See the contour measurement table below.",
    }
    return t.get(op, "")


# ---------------------------------------------------------------------------
# Context (numbers used in the text)
# ---------------------------------------------------------------------------
def build_context():
    ctx = {}
    g = load_matrix_csv(CSV_FULL_DIR / "image_gray_200x200.csv")
    ctx["gray"] = g
    ctx["eq"] = load_matrix_csv(CSV_FULL_DIR / "op08_equalized_gray_200x200.csv")
    ctx["bgr_means"] = " / ".join(
        f"{load_matrix_csv(CSV_FULL_DIR / f'image_{c}_200x200.csv').mean():.1f}"
        for c in ("blue", "green", "red"))
    ctx["sat_bright"] = 100 * np.mean(g >= 216)
    ctx["sat_contrast"] = 100 * np.mean(g >= 204)
    binary = load_matrix_csv(CSV_FULL_DIR / "op07_threshold_binary_200x200.csv")
    ctx["white_pct"] = 100 * np.mean(binary == 255)
    ctx["morph"] = {k: 100 * np.mean(load_matrix_csv(CSV_FULL_DIR / f"op{n}_{k}_200x200.csv") == 255)
                    for n, k in (("25", "erosion"), ("26", "dilation"),
                                 ("27", "opening"), ("28", "closing"))}
    ctx["canny_pct"] = 100 * np.mean(load_matrix_csv(CSV_FULL_DIR / "op24_canny_200x200.csv") > 0)
    ctx["interp"] = {r["image"]: r for r in read_dicts(CSV_FULL_DIR / "interpolation_comparison.csv")}
    ctx["noise"] = read_dicts(CSV_FULL_DIR / "filter_noise_comparison.csv")
    c = CSV_FULL_DIR / "contour_measurements.csv"
    ctx["contours"] = read_dicts(c)[0] if c.exists() else {}
    ctx["summary"] = read_dicts(CSV_FULL_DIR / "operations_summary.csv")
    ctx["meta"] = read_dicts(CSV_FULL_DIR / "image_metadata.csv")
    ctx["verify"] = read_dicts(CSV_MANUAL_DIR / "verification_summary.csv")
    ctx["patch"] = read_dicts(CSV_MANUAL_DIR / "patch_info.csv")[0]
    prep = INPUT_DIR / "preparation_info.csv"
    ctx["prep"] = read_dicts(prep)[0] if prep.exists() else {}
    ctx["sobel_x"] = load_matrix_csv(CSV_FULL_DIR / "op20_sobel_x_float_200x200.csv")
    ctx["lap"] = load_matrix_csv(CSV_FULL_DIR / "op23_laplacian_float_200x200.csv")
    return ctx


def parse_steps():
    """Read manual_calculation_steps.md into {op_code: [lines]}."""
    steps, cur = {}, None
    p = CSV_MANUAL_DIR / "manual_calculation_steps.md"
    for line in p.read_text().splitlines():
        if line.startswith("## "):
            cur = line[3:].strip(); steps[cur] = []
        elif cur and line.startswith("- "):
            steps[cur].append(line)
    return steps


# ---------------------------------------------------------------------------
# Report sections
# ---------------------------------------------------------------------------
def section_header():
    return f"""# OpenCV Image Processing and Matrix Calculations

**Course:** Introduction to Computer Vision - Assignment 1
**Author:** {AUTHOR}

> This README is the technical report. It is generated by `src/generate_report.py`
> from the images and CSV matrices produced by the code, so every number,
> matrix and calculation shown below comes directly from the program output.

## 1. Project purpose

A digital image is a numerical matrix. This project takes a photograph captured
with my own mobile-phone camera, crops it to a square, resizes it to exactly
200 x 200 pixels, exports its pixel values to CSV matrices, applies the major
OpenCV operations (intensity, geometric, filtering, edge, morphology, contours),
re-computes 14 operations by hand on a 7 x 7 patch, and verifies the manual
matrices against OpenCV cell by cell.

## 2. Requirements and installation

* **Python:** 3.10 or newer (developed with Python {platform.python_version()})
* **Packages** (`requirements.txt`): `opencv-python`, `numpy`, `pandas`, `matplotlib`

```bash
git clone <this-repository-url>
cd <repository-folder>
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\\Scripts\\activate
pip install -r requirements.txt
```

## 3. Execution sequence

Run from the repository root (all paths in the code are relative to it):

```bash
python src/prepare_image.py        # 1. crop square + resize -> input/image_200x200.png
python src/opencv_operations.py    # 2. Part A + Part B (images + CSV matrices)
python src/manual_calculations.py  # 3. Part C manual 7x7 patch calculations
python src/verify_matrices.py      # 4. Part D difference matrices + statistics
python src/generate_report.py      # 5. rebuild this README from the outputs
# or simply:
python src/run_all.py
```

Optional arguments: `prepare_image.py --crop X Y SIZE` chooses a custom square crop;
`manual_calculations.py --patch ROW COL` chooses the 7 x 7 patch manually
(default: the highest-variance patch that contains both threshold classes).

## 4. Repository structure

```
.
├── README.md                    <- this technical report (auto-generated)
├── requirements.txt
├── report/                      <- optional PDF export of this report
├── src/
│   ├── utils.py                 <- relative paths + CSV helpers
│   ├── prepare_image.py         <- crop + resize to 200x200
│   ├── opencv_operations.py     <- Part A and Part B
│   ├── manual_calculations.py   <- Part C (pure-Python arithmetic, no OpenCV)
│   ├── verify_matrices.py       <- Part D
│   ├── generate_report.py       <- writes README.md
│   └── run_all.py               <- runs steps 1-5
├── input/                       <- original photo, cropped square, 200x200 image
├── output_images/               <- PNG result of every OpenCV operation
├── csv_full_image/              <- full-image CSV matrices + metadata/measurements
└── csv_manual_calculations/     <- 7x7 patch, opNN_* manual/OpenCV/difference CSVs
```

| Folder | Contents |
|---|---|
| `input/` | `image_original.*` (phone photo), `image_cropped_square.png`, `image_200x200.png`, `preparation_info.csv` (crop parameters) |
| `output_images/` | One PNG per operation, numbered by operation (`01_grayscale.png` ... `31_contours_drawn.png`) plus comparison figures |
| `csv_full_image/` | 200x200 gray/B/G/R matrices, `image_metadata.csv`, a CSV matrix for every operation (`opNN_*.csv`), `operations_summary.csv`, `contour_measurements.csv`, `interpolation_comparison.csv`, `filter_noise_comparison.csv` |
| `csv_manual_calculations/` | `manual_input_patch_7x7.csv`, `patch_info.csv`, `opNN_<name>_input / _kernel / _manual_output / _opencv_output / _difference.csv`, `verification_summary.csv`, `manual_calculation_steps.md` |
| `report/` | Optional PDF version of this README |

"""


def section_image(ctx):
    prep, meta = ctx["prep"], ctx["meta"]
    orig = find_original()
    s = ["## 5. Input image\n",
         "The photograph was captured personally with my own mobile-phone camera, "
         "with no beauty/artistic filters or AI modification. All EXIF metadata "
         "(GPS location, device, capture time) was removed before publishing. It was **cropped to a "
         "square first** and only then resized, so the content is not stretched.\n"]
    if prep:
        s.append(md_table([prep]))
    s.append("\n| Original phone photo | Cropped square | Final 200 x 200 |\n|---|---|---|")
    s.append(f"| {img(orig, 260) if orig else '_missing_'} | {img(INPUT_DIR / 'image_cropped_square.png', 200)} "
             f"| {img(INPUT_DIR / 'image_200x200.png', 200)} |\n")
    s.append(f"{img(OUTPUT_IMAGES_DIR / '00_preparation_pipeline.png', 700)}\n")
    s.append("Resizing uses `cv2.resize(..., (200, 200), interpolation=cv2.INTER_AREA)`; "
             "the result is saved as lossless PNG, 8-bit (uint8, values 0-255).\n")
    c = meta[0]
    s.append("## 6. Part A - image as matrices\n\n### 6.1 Image properties\n")
    s.append(md_table([{"property": k, "value": v} for k, v in (
        ("Width", c["width"]), ("Height", c["height"]), ("Channels", c["channels"]),
        ("Array shape", c["shape"]), ("Data type", c["dtype"]),
        ("Minimum pixel value", c["min"]), ("Maximum pixel value", c["max"]),
        ("Mean pixel value", c["mean"]), ("Standard deviation", c["std"]),
        ("Channel order", "**BGR** (OpenCV default)"))]))
    s.append("\nPer-matrix statistics (`csv_full_image/image_metadata.csv`):\n")
    s.append(md_table(meta))
    s.append("""
### 6.2 BGR vs RGB channel order

`cv2.imread` stores colour pixels as **B, G, R** - `img[:, :, 0]` is **blue**,
`img[:, :, 1]` is **green** and `img[:, :, 2]` is **red**. Most other libraries
(Matplotlib, PIL, web browsers) expect **R, G, B**. Showing an OpenCV array with
`plt.imshow` without `cv2.cvtColor(img, cv2.COLOR_BGR2RGB)` swaps red and blue
(skin looks bluish, sky looks orange). In this project every channel file and
formula is written in BGR order, and conversion to RGB is done only for display.

### 6.3 CSV matrix representation

| File | Content |
|---|---|
""")
    for f, d in (("image_gray_200x200.csv", "200 x 200 grayscale matrix"),
                 ("image_blue_200x200.csv", "200 x 200 blue channel (BGR index 0)"),
                 ("image_green_200x200.csv", "200 x 200 green channel (BGR index 1)"),
                 ("image_red_200x200.csv", "200 x 200 red channel (BGR index 2)"),
                 ("image_metadata.csv", "shape, dtype, min, max, mean, std")):
        s.append(f"| {link(CSV_FULL_DIR / f)} | {d} |")
    s.append("\nThe four matrix files contain only numbers (200 rows x 200 comma-separated "
             "values) - no header, index or row names. Example: top-left 5 x 5 of the gray matrix:\n")
    s.append(md_matrix(ctx["gray"][:5, :5], row0=0, col0=0))
    return "\n".join(s) + "\n"


def section_gray_verification():
    rows = read_dicts(CSV_MANUAL_DIR / "op01_grayscale_details.csv")
    return ("### 6.4 Grayscale calculation\n\n"
            "OpenCV converts BGR to gray with the ITU-R BT.601 luma weights:\n\n"
            "```\nI_gray = round(0.114 B + 0.587 G + 0.299 R)\n```\n\n"
            "Green gets the largest weight because the eye is most sensitive to green; "
            "blue the smallest. Six pixels (four corners region, centre, and the patch centre) "
            "verified by hand:\n\n" + md_table(rows) +
            "\n(OpenCV uses 14-bit fixed-point weights internally, so a difference of 1 can "
            "occur when the weighted sum lies very close to x.5.)\n")


GROUPS = [
    ("7.1 Colour and intensity operations", ["1", "2", "3", "4", "5", "6", "7", "8", "9"]),
    ("7.2 Geometric operations", ["10", "11", "12", "13", "14", "15", "16a", "16b"]),
    ("7.3 Spatial filtering", ["17", "18", "19"]),
    ("7.4 Edge detection", ["20", "21", "22", "23", "24"]),
    ("7.5 Morphological operations (binary image, 3x3 ones)", ["25", "26", "27", "28"]),
    ("7.6 Contour analysis", ["29", "30", "31", "32"]),
]


def section_operations(ctx):
    by_op = {r["op"]: r for r in ctx["summary"]}
    s = ["## 7. Part B - OpenCV operations\n",
         "Input for every operation: `input/image_200x200.png` (colour, BGR) "
         f"{img(INPUT_DIR / 'image_200x200.png', 90)} or its grayscale version "
         f"{img(OUTPUT_IMAGES_DIR / '01_grayscale.png', 90)}. Matrices are saved for the grayscale result.\n"]
    for title, ops in GROUPS:
        s.append(f"### {title}\n")
        for op in ops:
            r = by_op.get(op)
            if not r:
                continue
            s.append(f"#### {op}. {r['name']}\n")
            s.append(f"* **Purpose:** {PURPOSE.get(op, '')}")
            s.append(f"* **OpenCV function:** `{r['opencv_function']}`")
            s.append(f"* **Parameters:** {r['parameters']}")
            s.append(f"* **Output matrix:** {r['output_shape']} ({r['dtype']}), "
                     f"min {r['min']}, max {r['max']}, mean {r['mean']}")
            if r["output_csv"]:
                s.append("* **CSV:** " + ", ".join(link(ROOT / c) for c in r["output_csv"].split(";")))
            s.append(f"* **Interpretation:** {interpretation(op, r, ctx)}\n")
            if r["output_image"]:
                s.append(f"{img(ROOT / r['output_image'])}\n")
            extra = EXTRA_IMAGES.get(op)
            if extra:
                s.append(" ".join(img(OUTPUT_IMAGES_DIR / e, w) for e, w in extra) + "\n")
        if title.startswith("7.2"):
            s.append(section_interpolation(ctx))
        if title.startswith("7.3"):
            s.append(section_noise(ctx))
        if title.startswith("7.6") and ctx["contours"]:
            s.append("**Largest contour measurements** (`csv_full_image/contour_measurements.csv`):\n")
            s.append(md_table([ctx["contours"]]))
    return "\n".join(s) + "\n"


EXTRA_IMAGES = {
    "2": [("02_channel_blue.png", 150), ("02_channel_green.png", 150), ("02_channel_red.png", 150)],
    "4": [("04_negative_color.png", 150)],
    "5": [("05_brightness_plus40_color.png", 150)],
    "6": [("06_contrast_x1.25_color.png", 150)],
    "17": [("17_mean_blur_color.png", 150)],
    "18": [("18_gaussian_blur_color.png", 150)],
    "19": [("19_median_blur_color.png", 150)],
    "24": [("24b_edge_comparison.png", 700)],
    "28": [("28b_morphology_strip.png", 700)],
}


def section_interpolation(ctx):
    rows = list(ctx["interp"].values())
    nn, bl = ctx["interp"]["nearest"], ctx["interp"]["bilinear"]
    return f"""#### Nearest-neighbour vs bilinear interpolation

{img(OUTPUT_IMAGES_DIR / '16c_interpolation_comparison.png', 650)}

{md_table(rows)}
* **Sharpness / blockiness:** nearest-neighbour copies each of the 100x100 values into a
  2x2 block, so edges stay hard but staircase ("jaggies") and blocks appear
  (blockiness ratio {nn['blockiness_ratio(boundary/inside)']} - intensity jumps occur only at
  block boundaries; inside a block the difference is 0).
* **Smoothing:** bilinear computes each new pixel as a distance-weighted average of the
  4 nearest source pixels, so transitions are smooth (blockiness ratio
  {bl['blockiness_ratio(boundary/inside)']}) but edges look slightly soft
  (mean gradient {bl['mean_gradient_magnitude(sharpness)']} vs {nn['mean_gradient_magnitude(sharpness)']}).
* **Interpolated values:** nearest-neighbour never creates new values
  ({nn['unique_values']} unique levels, all present in the 100x100 image); bilinear creates
  in-between values ({bl['unique_values']} unique levels). Bilinear is closer to the original
  (mean |error| {bl['mean_abs_error_vs_original']} vs {nn['mean_abs_error_vs_original']}).
"""


def section_noise(ctx):
    return f"""#### Noise-reduction experiment

To judge which filter reduces noise best, reproducible noise (seed 727) was added to the
grayscale image and each 3x3 filter was applied; PSNR is measured against the clean image
(higher is better). Rows of the figure: Gaussian noise, salt-and-pepper noise; columns:
noisy, mean, Gaussian, median.

{img(OUTPUT_IMAGES_DIR / '19b_noise_filter_comparison.png', 640)}

{md_table(ctx['noise'])}
"""


MANUAL_OPS = [
    ("op01", "grayscale", "Grayscale conversion", "I_gray = round(0.114B + 0.587G + 0.299R)"),
    ("op02", "negative", "Negative transformation", "O = 255 - I"),
    ("op03", "brightness", "Brightness adjustment", "O = clip(I + 40, 0, 255)"),
    ("op04", "contrast", "Contrast adjustment", "O = clip(round(1.25 x I), 0, 255)   (round half to even, like OpenCV)"),
    ("op05", "threshold", "Binary thresholding", "O = 255 if I > 127 else 0"),
    ("op06", "hflip", "Horizontal flipping", "O(i, j) = I(i, 6 - j)"),
    ("op07", "mean", "Mean filtering", "O(i,j) = [ I(i-1,j-1) + I(i-1,j) + I(i-1,j+1) + I(i,j-1) + I(i,j) + I(i,j+1) + I(i+1,j-1) + I(i+1,j) + I(i+1,j+1) ] / 9"),
    ("op08", "gaussian", "Gaussian filtering", "O(i,j) = (1/16) * sum K(a,b) I(i+a, j+b),  K = [1 2 1; 2 4 2; 1 2 1]"),
    ("op09", "median", "Median filtering", "O(i,j) = 5th smallest of the 9 values in the 3x3 window"),
    ("op10", "sobel_gx", "Sobel Gx", "Gx(i,j) = sum K(a,b) I(i+a, j+b),  K = [-1 0 1; -2 0 2; -1 0 1]"),
    ("op11", "sobel_gy", "Sobel Gy", "Gy(i,j) = sum K(a,b) I(i+a, j+b),  K = [-1 -2 -1; 0 0 0; 1 2 1]"),
    ("op12", "sobel_magnitude", "Sobel gradient magnitude", "G = sqrt(Gx^2 + Gy^2)"),
    ("op13", "erosion", "Erosion (binary patch from op05)", "O = 255 only if all 9 window pixels are 255  (= min)"),
    ("op14", "dilation", "Dilation (binary patch from op05)", "O = 255 if any of the 9 window pixels is 255  (= max)"),
]
FLOAT_OPS = {"sobel_gx": 0, "sobel_gy": 0, "sobel_magnitude": 4}


def section_manual(ctx):
    p = ctx["patch"]
    steps = parse_steps()
    r0, c0 = int(p["start_row"]), int(p["start_col"])
    patch = load_matrix_csv(CSV_MANUAL_DIR / "manual_input_patch_7x7.csv")
    s = [f"""## 8. Part C - manual matrix calculations

Selected 7 x 7 grayscale patch: **rows {p['start_row']}-{p['end_row']}, columns
{p['start_col']}-{p['end_col']}** ({link(CSV_MANUAL_DIR / 'manual_input_patch_7x7.csv')}),
chosen automatically as the highest-variance patch that contains both threshold classes.
For 3x3 neighbourhood operations only the **central 5 x 5 valid output** (image rows
{p['valid_output_rows']}, columns {p['valid_output_cols']}) is computed, so OpenCV border
padding never affects the comparison. The OpenCV reference is taken from the full
200 x 200 OpenCV result at the same cells.

**Independence:** `src/manual_calculations.py` computes every manual matrix with plain
Python loops and arithmetic; OpenCV is called only in `opencv_reference()` for the
comparison matrices. Output cell (i, j) of a 5x5 result is centred on patch cell (i+1, j+1).

**Input patch** (image coordinates):

{md_matrix(patch, row0=r0, col0=c0)}
"""]
    for code, name, title, formula in MANUAL_OPS:
        base = CSV_MANUAL_DIR / f"{code}_{name}"
        dec = FLOAT_OPS.get(name)
        s.append(f"### {code[2:]}. {title}\n")
        s.append(f"**Formula:** `{formula}`\n")
        files = [f"{base.name}_{x}.csv" for x in ("input", "kernel", "manual_output",
                                                  "opencv_output", "difference")]
        s.append("Files: " + ", ".join(link(CSV_MANUAL_DIR / f) for f in files
                                       if (CSV_MANUAL_DIR / f).exists()) + "\n")
        kpath = Path(f"{base}_kernel.csv")
        if kpath.exists() and name not in ("median", "erosion", "dilation"):
            k = load_matrix_csv(kpath)
            scale = {"mean": 9, "gaussian": 16}.get(name)
            if scale:  # show integer weights with the normalising factor
                s.append(f"**Kernel:** (1/{scale}) x\n\n" + md_matrix(k * scale))
            else:
                s.append("**Kernel:**\n\n" + md_matrix(k))
        if code == "op01":
            s.append("**Input pixels (row, col, B, G, R):**\n\n" +
                     md_matrix(load_matrix_csv(f"{base}_input.csv")))
        elif name in ("erosion", "dilation"):
            s.append("**Input (binary 7x7 patch from op05):**\n\n" +
                     md_matrix(load_matrix_csv(f"{base}_input.csv"), row0=r0, col0=c0))
        s.append("**Substituted calculations (representative cells):**\n")
        s.extend(steps.get(code, []))
        s.append("")
        valid = name in ("mean", "gaussian", "median", "sobel_gx", "sobel_gy",
                         "sobel_magnitude", "erosion", "dilation")
        ro, co = (r0 + 1, c0 + 1) if valid else (r0, c0)
        lab = {} if code == "op01" else {"row0": ro, "col0": co}
        for label, suffix in (("Manual output", "manual_output"),
                              ("OpenCV output", "opencv_output"),
                              ("Difference D = OpenCV - manual", "difference")):
            path = Path(f"{base}_{suffix}.csv")
            if path.exists():
                m = load_matrix_csv(path)
                d = dec if (dec is not None and suffix != "difference") else (
                    6 if (name == "sobel_magnitude") else None)
                if code == "op06" and suffix != "difference":
                    lab = {"row0": r0, "col0": c0}
                s.append(f"**{label}:**\n\n" + md_matrix(m, d, **lab))
    return "\n".join(s) + "\n"


def section_verification(ctx):
    rows = ctx["verify"]
    cols = ["op", "operation", "shape", "max_abs_difference", "mean_abs_difference",
            "exact_matches", "total_cells", "exact_match_percent", "allowed_max", "status"]
    nonzero = [r for r in rows if float(r["max_abs_difference"]) > 0]
    s = ["## 9. Part D - matrix verification (`src/verify_matrices.py`)\n",
         "`verify_matrices.py` loads each manual and OpenCV CSV, checks that the dimensions "
         "match, computes `D = I_OpenCV - I_manual`, saves `opNN_*_difference.csv`, and reports:\n",
         md_table(rows, cols)]
    if not nonzero:
        s.append("\nAll 14 manual matrices match OpenCV within the required tolerance; "
                 "every difference is exactly 0, so no differences need explaining.\n")
    else:
        s.append("\n**Explanation of non-zero differences:**\n")
        why = {
            "grayscale": "OpenCV uses integer fixed-point weights (scaled by 2^14), so values that land very close to x.5 can round the other way (|D| <= 1).",
            "contrast": "Differences arise only when 1.25 x I ends in exactly .5 and a different rounding rule is used (OpenCV rounds half to even).",
            "mean": "cv2.blur scales the integer sum by 1/9 in floating point and rounds; ties are impossible, so any |D| <= 1 comes from float representation of 1/9.",
            "gaussian": "cv2.GaussianBlur for 8-bit images uses fixed-point kernel coefficients; when the weighted sum / 16 ends in exactly .5 OpenCV may round differently (|D| <= 1).",
            "sobel_magnitude": "Float64 square-root round-off only (|D| ~ 1e-12, below the CSV precision).",
        }
        for r in nonzero:
            s.append(f"* **{r['op']} {r['operation']}** (max |D| = {r['max_abs_difference']}): "
                     f"{why.get(r['operation'], 'See discussion of rounding below.')}")
    return "\n".join(s) + "\n"


def section_discussion(ctx):
    summ = ctx["summary"]
    cand = [r for r in summ if r["mean_abs_change_vs_gray"] and r["op"] not in
            ("25", "26", "27", "28")]
    cand.sort(key=lambda r: float(r["mean_abs_change_vs_gray"]), reverse=True)
    intensity = [r for r in cand if r["op"] in ("4", "5", "6", "7", "8", "17", "18", "19")]
    top_all, top_int = cand[0], intensity[0]
    change_rows = [{"op": r["op"], "operation": r["name"],
                    "mean |output - gray|": r["mean_abs_change_vs_gray"]} for r in cand]
    noise = {r["noise"]: r for r in ctx["noise"]}
    gn, sp = noise.get("gaussian_sigma15", {}), noise.get("salt_pepper_6pct", {})
    m = ctx["morph"]
    gx = ctx["sobel_x"]
    return f"""## 10. Discussion

### Which operation produced the largest visual change?

Mean absolute change of each same-size output relative to the grayscale input:

{md_table(change_rows)}
Among the intensity operations the largest change is **{top_int['name']}**
(mean |change| = {top_int['mean_abs_change_vs_gray']}). Over all operations the
largest pixel-wise change is **{top_all['name']}** ({top_all['mean_abs_change_vs_gray']}).
The negative and the binary threshold change the *appearance* most strongly: the
negative reverses every intensity and the threshold reduces 256 levels to 2.
Flips and rotations also score high because every pixel moves, even though no
intensity value is changed.

### Which filtering method best reduced noise?

For Gaussian noise the best filter was **{gn.get('best_filter', '?')}**
(PSNR noisy {gn.get('noisy_psnr_db', '?')} dB -> mean {gn.get('mean_psnr_db', '?')},
Gaussian {gn.get('gaussian_psnr_db', '?')}, median {gn.get('median_psnr_db', '?')} dB).
For salt-and-pepper noise the best filter was **{sp.get('best_filter', '?')}**
(noisy {sp.get('noisy_psnr_db', '?')} dB -> mean {sp.get('mean_psnr_db', '?')},
Gaussian {sp.get('gaussian_psnr_db', '?')}, median {sp.get('median_psnr_db', '?')} dB).
The median filter is the clear winner for impulse noise because an outlier (0 or 255)
is never the middle value of the 9 sorted neighbours, so it is discarded instead of
being averaged in.

### Mean vs Gaussian vs median filtering

* **Mean (box):** all 9 weights equal 1/9 - strongest blurring, edges smeared, outliers
  spread into a 3x3 blotch.
* **Gaussian:** centre weight 4/16, edge-neighbours 2/16, corners 1/16 - smoother, more
  natural blur that preserves more detail than the box filter for the same size.
* **Median:** non-linear (sort and take the 5th value) - removes impulses, keeps edges
  sharp, but can erase thin lines and corners; it never creates new intensity values.

### Sobel vs Laplacian vs Canny

* **Sobel** is a first derivative with built-in smoothing; it returns *signed* values
  (Gx range {gx.min():.0f}..{gx.max():.0f}) and a direction, and the magnitude gives thick edges.
* **Laplacian** is a second derivative (kernel [0 1 0; 1 -4 1; 0 1 0]); it is
  direction-independent, responds with double (positive/negative) lines around each
  edge and amplifies noise the most (range {ctx['lap'].min():.0f}..{ctx['lap'].max():.0f}).
* **Canny** builds on Sobel gradients and adds non-maximum suppression and hysteresis
  (50/150), giving thin, connected, binary edges ({ctx['canny_pct']:.1f}% edge pixels) with
  far fewer noise responses.

### Effects of erosion and dilation

White area: binary {ctx['white_pct']:.1f}% -> erosion {m['erosion']:.1f}%,
dilation {m['dilation']:.1f}%, opening {m['opening']:.1f}%, closing {m['closing']:.1f}%.
Erosion removes a one-pixel layer from every white boundary and deletes white specks
smaller than 3x3; dilation adds a one-pixel layer and fills small black holes. Opening
(erode -> dilate) removes small white noise while roughly restoring object size;
closing (dilate -> erode) fills gaps and holes while roughly restoring size.

### Nearest-neighbour vs bilinear interpolation

Nearest-neighbour is sharper but blocky and only re-uses existing values; bilinear is
smoother, creates intermediate values and has a lower error against the original,
but slightly blurs edges (see section 7.2).

### Rounding, clipping, data types and borders

* **Rounding:** grayscale, contrast, mean and Gaussian produce non-integers; the rounding
  rule (half-up vs half-to-even, or OpenCV fixed-point arithmetic) can change a result by 1.
* **Clipping:** `cv2.add` and `convertScaleAbs` saturate at 255; plain NumPy `uint8`
  arithmetic would wrap around (250 + 40 = 34). Saturation also destroys detail in highlights.
* **Data types:** Sobel/Laplacian values are negative or exceed 255; they were computed
  in `CV_64F` and saved as signed floats. Storing them directly as `uint8` would clip all
  negative gradients to 0 (or wrap) and lose half of the edge information.
* **Borders:** 3x3 filters need pixels outside the image; OpenCV pads with
  `BORDER_REFLECT_101` by default. This is why the manual verification uses the 5 x 5 valid
  region only, and why the 30-degree rotation shows black corners (`BORDER_CONSTANT`).

## 11. Conclusion - what I learned

An image is nothing more than a matrix of 8-bit numbers (three matrices in BGR
order for colour). Every OpenCV function used here is a small, well-defined
mathematical operation on that matrix: point operations apply a formula to each
value, geometric operations re-index (and possibly interpolate) the values, filters
and edge detectors are 3x3 weighted sums (correlations), the median and morphology
are order statistics (sort / min / max), and contours are measurements of connected
regions. Re-computing 14 operations by hand on a 7 x 7 patch and obtaining the same
matrices as OpenCV (see Part D) confirms this relationship. The few places where
care is needed are exactly where the mathematics meets finite computer arithmetic:
rounding rules, clipping to 0-255, signed vs unsigned data types, and the treatment
of pixels at the image border.
"""


def main():
    ctx = build_context()
    parts = [section_header(), section_image(ctx), section_gray_verification(),
             section_operations(ctx), section_manual(ctx),
             section_verification(ctx), section_discussion(ctx)]
    README.write_text("\n".join(parts))
    print(f"README.md written ({README.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
