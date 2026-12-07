"""
utils.py
--------
Shared helpers: repository-relative paths, folder creation, and CSV matrix I/O.

All paths are computed relative to the repository root (the folder that
contains this `src/` directory), so the code runs on any machine without
editing absolute paths.
"""

from pathlib import Path

import numpy as np

# Repository root = parent of the src/ folder.
ROOT = Path(__file__).resolve().parent.parent

INPUT_DIR = ROOT / "input"
OUTPUT_IMAGES_DIR = ROOT / "output_images"
CSV_FULL_DIR = ROOT / "csv_full_image"
CSV_MANUAL_DIR = ROOT / "csv_manual_calculations"
REPORT_DIR = ROOT / "report"

FINAL_IMAGE = INPUT_DIR / "image_200x200.png"
CROPPED_IMAGE = INPUT_DIR / "image_cropped_square.png"

TARGET_SIZE = 200  # required working size: 200 x 200


def ensure_dirs(*dirs):
    """Create every folder in `dirs` if it does not already exist."""
    for d in dirs:
        Path(d).mkdir(parents=True, exist_ok=True)


def rel(path):
    """Return `path` relative to the repository root (for printing / Markdown)."""
    return Path(path).resolve().relative_to(ROOT).as_posix()


def save_matrix_csv(matrix, path, decimals=None):
    """
    Save a 1-D or 2-D NumPy array as a plain numeric CSV.

    * No header row, no index column - numbers only (assignment rule 3.1).
    * Integer arrays are written as integers.
    * Float arrays are written with `decimals` places (default 6) so signed
      gradient values are preserved exactly enough for verification.
    """
    arr = np.asarray(matrix)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    if np.issubdtype(arr.dtype, np.integer) or arr.dtype == bool:
        fmt = "%d"
        arr = arr.astype(np.int64)
    else:
        fmt = f"%.{6 if decimals is None else decimals}f"
    ensure_dirs(Path(path).parent)
    np.savetxt(path, arr, delimiter=",", fmt=fmt)


def load_matrix_csv(path):
    """Load a numeric CSV written by `save_matrix_csv` as a 2-D float64 array."""
    return np.loadtxt(path, delimiter=",", ndmin=2, dtype=np.float64)


def load_working_image(path=FINAL_IMAGE):
    """
    Load the final 200x200 working image with OpenCV and validate it.

    Returns the image as a NumPy uint8 array in **BGR** channel order
    (OpenCV's default), shape (200, 200, 3).
    """
    import cv2  # local import keeps utils importable without OpenCV

    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(
            f"Could not load '{rel(path) if Path(path).exists() else path}'. "
            "Run `python src/prepare_image.py` first."
        )
    h, w = img.shape[:2]
    if (h, w) != (TARGET_SIZE, TARGET_SIZE):
        raise ValueError(f"Working image must be 200x200, got {w}x{h}.")
    if img.dtype != np.uint8:
        raise ValueError(f"Working image must be 8-bit (uint8), got {img.dtype}.")
    return img
