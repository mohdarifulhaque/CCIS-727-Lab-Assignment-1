"""
verify_matrices.py
------------------
Step 4 of the pipeline: Part D - matrix verification.

For every csv_manual_calculations/opNN_<name>_manual_output.csv this program
  1. loads the manual-output matrix,
  2. loads the matching opNN_<name>_opencv_output.csv,
  3. confirms the dimensions match,
  4. computes the signed difference  D = I_OpenCV - I_manual,
  5. saves D as opNN_<name>_difference.csv,
  6. reports max |D|, mean |D|, exact-match count and percentage,
and writes everything to csv_manual_calculations/verification_summary.csv.

Tolerance policy (from the assignment):
  * exact (0)      - negative, threshold, flip, erosion, dilation, and the
                     integer-only operations brightness, median, Sobel Gx/Gy
  * <= 1 level     - rounding / floating-point operations: grayscale, contrast,
                     mean, Gaussian, gradient magnitude

Usage (from the repository root):
    python src/verify_matrices.py
"""

import sys

import numpy as np
import pandas as pd

from utils import CSV_MANUAL_DIR, load_matrix_csv, rel, save_matrix_csv

EXACT_OPS = {"negative", "threshold", "hflip", "erosion", "dilation",
             "brightness", "median", "sobel_gx", "sobel_gy"}
FLOAT_EPS = 1e-6  # tolerance for float CSV round-off when testing "exact"


def tolerance_for(name):
    """Allowed max |difference| for an operation name."""
    return 0.0 if name in EXACT_OPS else 1.0


def verify_pair(manual_path):
    """Verify one manual/OpenCV pair and return a summary dict."""
    stem = manual_path.name.replace("_manual_output.csv", "")  # e.g. op07_mean
    code, name = stem.split("_", 1)
    opencv_path = manual_path.with_name(f"{stem}_opencv_output.csv")
    if not opencv_path.exists():
        raise FileNotFoundError(f"Missing OpenCV output for {stem}: {opencv_path.name}")

    manual = load_matrix_csv(manual_path)
    opencv = load_matrix_csv(opencv_path)

    # 3. dimensions must match before subtracting
    if manual.shape != opencv.shape:
        raise ValueError(f"{stem}: shape mismatch manual {manual.shape} vs OpenCV {opencv.shape}")

    # 4. signed difference D = OpenCV - manual (float64, so negatives survive)
    D = opencv - manual
    is_float = name in {"sobel_magnitude"}
    D_clean = np.where(np.abs(D) < FLOAT_EPS, 0.0, D)  # remove 1e-12 float noise
    diff_path = manual_path.with_name(f"{stem}_difference.csv")
    if is_float:
        save_matrix_csv(D_clean, diff_path, decimals=6)
    else:
        save_matrix_csv(np.rint(D_clean).astype(np.int64), diff_path)

    absD = np.abs(D_clean)
    exact = int(np.sum(absD == 0))
    total = D.size
    tol = tolerance_for(name)
    passed = float(absD.max()) <= tol + FLOAT_EPS
    return {
        "op": code, "operation": name, "shape": f"{manual.shape[0]}x{manual.shape[1]}",
        "max_abs_difference": round(float(absD.max()), 6),
        "mean_abs_difference": round(float(absD.mean()), 6),
        "exact_matches": exact, "total_cells": total,
        "exact_match_percent": round(100.0 * exact / total, 2),
        "allowed_max": tol, "status": "PASS" if passed else "CHECK",
        "difference_csv": rel(diff_path),
    }


def main():
    manual_files = sorted(CSV_MANUAL_DIR.glob("op*_manual_output.csv"))
    if not manual_files:
        sys.exit("[ERROR] No manual outputs found. Run src/manual_calculations.py first.")

    rows = [verify_pair(p) for p in manual_files]

    # Tabulate with pandas: printed to the console and saved as CSV (no index).
    df = pd.DataFrame(rows)
    show = ["op", "operation", "shape", "max_abs_difference", "mean_abs_difference",
            "exact_matches", "total_cells", "exact_match_percent", "status"]
    print(df[show].to_string(index=False))
    out = CSV_MANUAL_DIR / "verification_summary.csv"
    df.to_csv(out, index=False)
    print(f"Summary saved to {rel(out)}")
    failed = [r["op"] for r in rows if r["status"] != "PASS"]
    if failed:
        print(f"[NOTE] Differences above tolerance in {failed} - explain them in the report.")


if __name__ == "__main__":
    main()
