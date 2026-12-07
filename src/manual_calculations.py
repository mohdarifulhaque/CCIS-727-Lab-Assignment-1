"""
manual_calculations.py
----------------------
Step 3 of the pipeline: Part C - manual matrix calculations on a 7x7 patch.

INDEPENDENT-CALCULATION RULE
  Every `manual_*` function below uses only plain Python arithmetic
  (loops, +, *, sorted, math.sqrt). None of them calls OpenCV. OpenCV is used
  ONLY in `opencv_reference()` to produce the comparison matrices, which are
  taken from the FULL 200x200 OpenCV result and cropped to the same cells, so
  the manual 5x5 "valid" outputs are not affected by OpenCV border padding.

For each operation NN the script writes into csv_manual_calculations/:
    opNN_<name>_input.csv, opNN_<name>_kernel.csv (when a kernel is used),
    opNN_<name>_manual_output.csv, opNN_<name>_opencv_output.csv
The difference matrices are produced afterwards by verify_matrices.py.
It also writes manual_calculation_steps.md with the substituted arithmetic.

Usage (from the repository root):
    python src/manual_calculations.py               # auto-select patch
    python src/manual_calculations.py --patch R C   # patch top-left = (R, C)
"""

import argparse
import csv
import math

import numpy as np

from utils import (CSV_MANUAL_DIR, ensure_dirs, load_working_image, rel,
                   save_matrix_csv)

PATCH = 7          # 7x7 input patch
VALID = PATCH - 2  # 5x5 valid output of a 3x3 neighbourhood operation
REP_CELLS = [(0, 0), (2, 2), (4, 4)]  # representative 5x5 output cells to explain

# Kernels written out explicitly (lists of lists - plain Python)
K_MEAN = [[1, 1, 1], [1, 1, 1], [1, 1, 1]]          # times 1/9
K_GAUSS = [[1, 2, 1], [2, 4, 2], [1, 2, 1]]         # times 1/16
K_SOBEL_X = [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]
K_SOBEL_Y = [[-1, -2, -1], [0, 0, 0], [1, 2, 1]]
K_ONES = [[1, 1, 1], [1, 1, 1], [1, 1, 1]]


# ---------------------------------------------------------------------------
# Small pure-Python helpers
# ---------------------------------------------------------------------------
def round_half_up(x):
    """Conventional rounding: 0.5 goes up (used for gray, mean, Gaussian)."""
    return int(math.floor(x + 0.5))


def clip255(x):
    """Saturate to the 8-bit range [0, 255]."""
    return 0 if x < 0 else 255 if x > 255 else x


def window(P, i, j):
    """3x3 neighbourhood centred on patch cell (i, j) as a list of 3 rows."""
    return [[P[i + di][j + dj] for dj in (-1, 0, 1)] for di in (-1, 0, 1)]


def fmt_window_sum(W, K=None):
    """Return the substituted expression, e.g. '1*52 + 2*60 + ...'."""
    terms = []
    for a in range(3):
        for b in range(3):
            terms.append(f"{W[a][b]}" if K is None else f"({K[a][b]})({W[a][b]})")
    return " + ".join(terms)


def patch_ij(oi, oj):
    """Map a 5x5 output cell to its centre cell in the 7x7 patch."""
    return oi + 1, oj + 1


# ---------------------------------------------------------------------------
# Manual operations (no OpenCV!)
# ---------------------------------------------------------------------------
def manual_grayscale(pixels):
    """pixels: list of (row, col, B, G, R). Y = round(0.114B + 0.587G + 0.299R)."""
    out, steps = [], []
    for (r, c, B, G, R) in pixels:
        y = 0.114 * B + 0.587 * G + 0.299 * R
        out.append(round_half_up(y))
        steps.append(f"pixel ({r},{c}): 0.114({B}) + 0.587({G}) + 0.299({R}) = "
                     f"{0.114 * B:.3f} + {0.587 * G:.3f} + {0.299 * R:.3f} = {y:.3f} "
                     f"-> round = **{out[-1]}**")
    return out, steps


def manual_pointwise(P, f, label):
    """Apply a per-pixel function f to every patch cell; log 3 cells."""
    out = [[f(P[i][j]) for j in range(PATCH)] for i in range(PATCH)]
    steps = [f"cell ({i},{j}): I = {P[i][j]} -> {label(P[i][j])} = **{out[i][j]}**"
             for (i, j) in [(0, 0), (3, 3), (6, 6)]]
    return out, steps


def manual_negative(P):
    return manual_pointwise(P, lambda v: 255 - v, lambda v: f"255 - {v}")


def manual_brightness(P):
    return manual_pointwise(P, lambda v: clip255(v + 40),
                            lambda v: f"clip({v} + 40) = clip({v + 40})")


def manual_contrast(P):
    # Python's round() is round-half-to-even, which is what OpenCV's
    # saturate_cast/cvRound uses; e.g. 1.25*2 = 2.5 -> 2, 1.25*6 = 7.5 -> 8.
    return manual_pointwise(P, lambda v: clip255(round(1.25 * v)),
                            lambda v: f"clip(round(1.25 x {v})) = clip(round({1.25 * v}))")


def manual_threshold(P):
    return manual_pointwise(P, lambda v: 255 if v > 127 else 0,
                            lambda v: f"{v} {'>' if v > 127 else '<='} 127 ->")


def manual_hflip(P):
    """Horizontal flip: out(i, j) = in(i, N-1-j)."""
    n = PATCH
    out = [[P[i][n - 1 - j] for j in range(n)] for i in range(n)]
    steps = [f"out({i},{j}) = in({i},{n - 1 - j}) = **{out[i][j]}**"
             for (i, j) in [(0, 0), (3, 1), (6, 6)]]
    return out, steps


def manual_correlate(P, K, scale, name, rounder=None):
    """
    3x3 correlation over the valid 5x5 region:
        O(i,j) = scale * sum_{a,b} K[a][b] * I(i+a-1, j+b-1)
    `rounder` converts the real result to an integer (None = keep float).
    (Correlation, not flipped convolution - this matches OpenCV filter2D/Sobel.)
    """
    out, steps = [], []
    for oi in range(VALID):
        row = []
        for oj in range(VALID):
            i, j = patch_ij(oi, oj)
            W = window(P, i, j)
            s = sum(K[a][b] * W[a][b] for a in range(3) for b in range(3))
            v = s * scale
            row.append(rounder(v) if rounder else v)
            if (oi, oj) in REP_CELLS:
                expr = fmt_window_sum(W, None if K is K_MEAN else K)
                if scale != 1:
                    den = round(1 / scale)
                    txt = (f"O({oi},{oj}) [patch centre ({i},{j})] = [{expr}] / {den} = "
                           f"{s} / {den} = {v:.4f} -> **{row[-1]}**")
                else:
                    txt = f"{name}({oi},{oj}) [patch centre ({i},{j})] = {expr} = **{s}**"
                steps.append(txt)
        out.append(row)
    return out, steps


def manual_median(P):
    out, steps = [], []
    for oi in range(VALID):
        row = []
        for oj in range(VALID):
            i, j = patch_ij(oi, oj)
            vals = sorted(v for r in window(P, i, j) for v in r)
            row.append(vals[4])  # 5th of 9 sorted values
            if (oi, oj) in REP_CELLS:
                raw = [v for r in window(P, i, j) for v in r]
                steps.append(f"O({oi},{oj}) [patch centre ({i},{j})]: values {raw} -> "
                             f"sorted {vals} -> 5th value = **{vals[4]}**")
        out.append(row)
    return out, steps


def manual_magnitude(GX, GY):
    out, steps = [], []
    for oi in range(VALID):
        row = []
        for oj in range(VALID):
            gx, gy = GX[oi][oj], GY[oi][oj]
            m = math.sqrt(gx * gx + gy * gy)
            row.append(m)
            if (oi, oj) in REP_CELLS:
                steps.append(f"G({oi},{oj}) = sqrt(({gx})^2 + ({gy})^2) = "
                             f"sqrt({gx * gx} + {gy * gy}) = sqrt({gx * gx + gy * gy}) = **{m:.4f}**")
        out.append(row)
    return out, steps


def manual_morph(B, kind):
    """Erosion = min of 3x3 window (all must be 255); dilation = max (any 255)."""
    out, steps = [], []
    for oi in range(VALID):
        row = []
        for oj in range(VALID):
            i, j = patch_ij(oi, oj)
            vals = [v for r in window(B, i, j) for v in r]
            v = min(vals) if kind == "erosion" else max(vals)
            row.append(v)
            if (oi, oj) in REP_CELLS:
                rule = ("all 9 are 255?" if kind == "erosion" else "any of 9 is 255?")
                ans = "yes" if v == 255 else "no"
                steps.append(f"O({oi},{oj}) [patch centre ({i},{j})]: window {vals}; "
                             f"{rule} {ans} -> **{v}**")
        out.append(row)
    return out, steps


# ---------------------------------------------------------------------------
# OpenCV reference results (only place where cv2 is used)
# ---------------------------------------------------------------------------
def opencv_reference(img, r0, c0, pixels):
    """Compute every OpenCV result on the full image, then crop the patch cells."""
    import cv2

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, binary = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)
    k = np.ones((3, 3), np.uint8)
    full7 = (slice(r0, r0 + PATCH), slice(c0, c0 + PATCH))           # 7x7 cells
    valid5 = (slice(r0 + 1, r0 + 1 + VALID), slice(c0 + 1, c0 + 1 + VALID))  # 5x5
    W = gray.shape[1]
    hflip_full = cv2.flip(gray, 1)
    # Mirrored location of the patch inside the horizontally flipped image
    hflip_cols = slice(W - (c0 + PATCH), W - c0)

    gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    return {
        "grayscale": np.array([[gray[r, c]] for (r, c, *_rest) in pixels]),
        "negative": cv2.bitwise_not(gray)[full7],
        "brightness": cv2.add(gray, 40)[full7],
        "contrast": cv2.convertScaleAbs(gray, alpha=1.25, beta=0)[full7],
        "threshold": binary[full7],
        "hflip": hflip_full[r0:r0 + PATCH, hflip_cols],
        "mean": cv2.blur(gray, (3, 3))[valid5],
        "gaussian": cv2.GaussianBlur(gray, (3, 3), 0)[valid5],
        "median": cv2.medianBlur(gray, 3)[valid5],
        "sobel_gx": gx[valid5],
        "sobel_gy": gy[valid5],
        "sobel_magnitude": cv2.magnitude(gx, gy)[valid5],
        "erosion": cv2.erode(binary, k)[valid5],
        "dilation": cv2.dilate(binary, k)[valid5],
    }, gray, binary


# ---------------------------------------------------------------------------
# Patch / pixel selection
# ---------------------------------------------------------------------------
def select_patch(gray, binary):
    """
    Choose the 7x7 patch with the largest intensity standard deviation that
    also contains both binary classes (so thresholding, erosion and dilation
    are non-trivial). Patches touching the outer 5-pixel frame are skipped.
    """
    best, best_score = None, -1.0
    H, W = gray.shape
    for r in range(5, H - PATCH - 5):
        for c in range(5, W - PATCH - 5):
            p = gray[r:r + PATCH, c:c + PATCH]
            b = binary[r:r + PATCH, c:c + PATCH]
            white = int((b == 255).sum())
            mixed = 10 <= white <= 39  # a real mix of foreground/background
            score = float(p.std()) + (1000.0 if mixed else 0.0)
            if score > best_score:
                best, best_score = (r, c), score
    return best


def select_pixels(img, r0, c0):
    """Five spread-out pixels + the patch centre: (row, col, B, G, R)."""
    locs = [(20, 20), (20, 179), (100, 100), (179, 20), (179, 179),
            (r0 + PATCH // 2, c0 + PATCH // 2)]
    return [(r, c, int(img[r, c, 0]), int(img[r, c, 1]), int(img[r, c, 2]))
            for (r, c) in locs]


# ---------------------------------------------------------------------------
def save_op(code, name, inp, manual, opencv, kernel=None, kernel_scale=1.0, decimals=None):
    """Write the input / kernel / manual / OpenCV CSVs for one operation."""
    base = CSV_MANUAL_DIR / f"{code}_{name}"
    save_matrix_csv(np.array(inp), f"{base}_input.csv")
    if kernel is not None:
        save_matrix_csv(np.array(kernel, dtype=np.float64) * kernel_scale
                        if kernel_scale != 1 else np.array(kernel), f"{base}_kernel.csv")
    man = np.array(manual)
    ocv = np.asarray(opencv)
    if decimals is not None:
        man, ocv = man.astype(np.float64), ocv.astype(np.float64)
    save_matrix_csv(man, f"{base}_manual_output.csv", decimals)
    save_matrix_csv(ocv, f"{base}_opencv_output.csv", decimals)


def main():
    parser = argparse.ArgumentParser(description="Manual 7x7 patch calculations.")
    parser.add_argument("--patch", nargs=2, type=int, metavar=("ROW", "COL"),
                        help="top-left corner of the 7x7 patch")
    args = parser.parse_args()
    ensure_dirs(CSV_MANUAL_DIR)

    img = load_working_image()  # BGR, 200x200, uint8
    # Build the grayscale image once (OpenCV) only to *select* the patch.
    import cv2
    gray0 = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    binary0 = np.where(gray0 > 127, 255, 0).astype(np.uint8)
    r0, c0 = tuple(args.patch) if args.patch else select_patch(gray0, binary0)
    if not (1 <= r0 <= 200 - PATCH - 1 and 1 <= c0 <= 200 - PATCH - 1):
        raise SystemExit("[ERROR] patch must lie at least 1 pixel inside the image.")

    pixels = select_pixels(img, r0, c0)
    ref, gray, binary = opencv_reference(img, r0, c0, pixels)

    # The 7x7 input patch as plain Python ints (the OpenCV grayscale is the
    # official input of every operation after op01).
    P = [[int(v) for v in row] for row in gray[r0:r0 + PATCH, c0:c0 + PATCH]]
    save_matrix_csv(np.array(P), CSV_MANUAL_DIR / "manual_input_patch_7x7.csv")
    with open(CSV_MANUAL_DIR / "patch_info.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["start_row", "end_row", "start_col", "end_col", "size",
                    "valid_output_rows", "valid_output_cols"])
        w.writerow([r0, r0 + PATCH - 1, c0, c0 + PATCH - 1, "7x7",
                    f"{r0 + 1}-{r0 + VALID}", f"{c0 + 1}-{c0 + VALID}"])
    print(f"Selected 7x7 patch rows {r0}-{r0 + PATCH - 1}, cols {c0}-{c0 + PATCH - 1}")

    steps = {}

    # op01 grayscale (five+ colour pixels)
    man, steps["op01"] = manual_grayscale(pixels)
    save_op("op01", "grayscale", [list(p) for p in pixels], [[v] for v in man], ref["grayscale"])
    with open(CSV_MANUAL_DIR / "op01_grayscale_details.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["row", "col", "B", "G", "R", "weighted_sum", "calculated_gray",
                    "opencv_gray", "difference(opencv-manual)"])
        for (r, c, B, G, R), m, o in zip(pixels, man, ref["grayscale"].ravel()):
            w.writerow([r, c, B, G, R, f"{0.114 * B + 0.587 * G + 0.299 * R:.3f}",
                        m, int(o), int(o) - m])

    # op02-op06 point operations on the 7x7 patch
    man, steps["op02"] = manual_negative(P);   save_op("op02", "negative", P, man, ref["negative"])
    man, steps["op03"] = manual_brightness(P); save_op("op03", "brightness", P, man, ref["brightness"])
    man, steps["op04"] = manual_contrast(P);   save_op("op04", "contrast", P, man, ref["contrast"])
    Bm, steps["op05"] = manual_threshold(P);   save_op("op05", "threshold", P, Bm, ref["threshold"])
    man, steps["op06"] = manual_hflip(P);      save_op("op06", "hflip", P, man, ref["hflip"])

    # op07-op09 smoothing filters (valid 5x5)
    man, steps["op07"] = manual_correlate(P, K_MEAN, 1 / 9, "O", round_half_up)
    save_op("op07", "mean", P, man, ref["mean"], K_MEAN, 1 / 9)
    man, steps["op08"] = manual_correlate(P, K_GAUSS, 1 / 16, "O", round_half_up)
    save_op("op08", "gaussian", P, man, ref["gaussian"], K_GAUSS, 1 / 16)
    man, steps["op09"] = manual_median(P)
    save_op("op09", "median", P, man, ref["median"], K_ONES)

    # op10-op12 Sobel (signed integers / floats - never uint8)
    GX, steps["op10"] = manual_correlate(P, K_SOBEL_X, 1, "Gx")
    save_op("op10", "sobel_gx", P, GX, ref["sobel_gx"], K_SOBEL_X, decimals=3)
    GY, steps["op11"] = manual_correlate(P, K_SOBEL_Y, 1, "Gy")
    save_op("op11", "sobel_gy", P, GY, ref["sobel_gy"], K_SOBEL_Y, decimals=3)
    man, steps["op12"] = manual_magnitude(GX, GY)
    save_op("op12", "sobel_magnitude", P, man, ref["sobel_magnitude"], decimals=4)

    # op13-op14 morphology on the 7x7 binary patch from op05
    man, steps["op13"] = manual_morph(Bm, "erosion")
    save_op("op13", "erosion", Bm, man, ref["erosion"], K_ONES)
    man, steps["op14"] = manual_morph(Bm, "dilation")
    save_op("op14", "dilation", Bm, man, ref["dilation"], K_ONES)

    # Substituted arithmetic for the report
    md = ["# Manual calculation steps (auto-logged by manual_calculations.py)\n",
          f"Patch rows {r0}-{r0 + PATCH - 1}, cols {c0}-{c0 + PATCH - 1}. "
          "5x5 output cell (i,j) is centred on patch cell (i+1,j+1).\n"]
    for k in sorted(steps):
        md.append(f"\n## {k}\n")
        md.extend(f"- {s}" for s in steps[k])
    (CSV_MANUAL_DIR / "manual_calculation_steps.md").write_text("\n".join(md) + "\n")
    print(f"Manual calculations written to {rel(CSV_MANUAL_DIR)}/")


if __name__ == "__main__":
    main()
