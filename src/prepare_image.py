"""
prepare_image.py
----------------
Step 1 of the pipeline.

Takes the personally captured mobile-phone photograph in `input/`,
crops it to a SQUARE region (no stretching), resizes the square to exactly
200 x 200 pixels, and saves the 8-bit result as `input/image_200x200.png`.

Privacy: the camera file usually carries EXIF metadata (GPS location, phone
model, capture time, owner name). Put the untouched camera file in
`input/raw/` (git-ignored, never published). This script writes a clean,
metadata-free copy as `input/image_original.jpg` for the public repository.

Usage (run from the repository root):
    python src/prepare_image.py                       # centre square crop
    python src/prepare_image.py --crop X Y SIZE       # custom square crop
    python src/prepare_image.py --input input/my.jpg  # different file name
"""

import argparse
import sys
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")  # file output only, no GUI window needed
import matplotlib.pyplot as plt
import numpy as np

from utils import (CROPPED_IMAGE, FINAL_IMAGE, INPUT_DIR, OUTPUT_IMAGES_DIR,
                   TARGET_SIZE, ensure_dirs, rel)

RAW_DIR = INPUT_DIR / "raw"                      # private, git-ignored
CLEAN_ORIGINAL = INPUT_DIR / "image_original.jpg"  # public, metadata-free
SUPPORTED = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp", ".heic")


def find_original(explicit=None):
    """
    Return the path of the original photograph.
    Search order: --input PATH, input/raw/<any image>, input/image_original.*
    """
    if explicit:
        p = Path(explicit)
        if not p.exists():
            sys.exit(f"[ERROR] Input file not found: {explicit}")
        return p
    raw = sorted(p for p in RAW_DIR.glob("*") if p.suffix.lower() in SUPPORTED)
    if raw:
        return raw[0]
    for ext in SUPPORTED:
        for cand in (INPUT_DIR / f"image_original{ext}", INPUT_DIR / f"image_original{ext.upper()}"):
            if cand.exists():
                return cand
    sys.exit("[ERROR] Put your phone photo in input/raw/ (private) or in input/ as "
             "image_original.jpg (or pass --input PATH).")


def has_metadata(path):
    """True if the file contains an EXIF/XMP block (may include GPS, device, owner)."""
    data = Path(path).read_bytes()
    return any(tag in data for tag in (b"Exif\x00\x00", b"GPS", b"http://ns.adobe.com/xap/"))


def save_clean_original(img):
    """
    Write the upright photo as input/image_original.jpg WITHOUT any metadata.
    cv2.imwrite only stores pixels, so EXIF/GPS/device/owner tags are dropped.
    Returns the path.
    """
    cv2.imwrite(str(CLEAN_ORIGINAL), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
    assert not has_metadata(CLEAN_ORIGINAL), "metadata still present"
    return CLEAN_ORIGINAL


def load_original(path):
    """
    Load the original photo as an 8-bit BGR array.

    cv2.imread applies the EXIF orientation flag, so portrait phone photos are
    upright. HEIC (iPhone) files are read through pillow-heif when installed.
    """
    img = None
    if path.suffix.lower() == ".heic":
        try:
            from PIL import Image, ImageOps
            from pillow_heif import register_heif_opener
            register_heif_opener()
            pil = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
            img = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)
        except ImportError:
            sys.exit("[ERROR] HEIC needs `pip install pillow pillow-heif`, "
                     "or export the photo as JPG.")
    else:
        img = cv2.imread(str(path), cv2.IMREAD_COLOR)

    # Required check: was the image loaded successfully?
    if img is None:
        sys.exit(f"[ERROR] OpenCV could not read {path}.")
    return img


def square_crop(img, crop=None):
    """
    Crop a square region.

    crop=None -> the largest centred square (side = min(height, width)).
    crop=(x, y, size) -> a user-chosen square, top-left corner (x, y).
    Returns (cropped_image, (x, y, size)).
    """
    h, w = img.shape[:2]
    if crop is None:
        size = min(h, w)
        x = (w - size) // 2
        y = (h - size) // 2
    else:
        x, y, size = crop
        if x < 0 or y < 0 or x + size > w or y + size > h:
            sys.exit(f"[ERROR] Crop {crop} falls outside the {w}x{h} photo.")
    # NumPy slicing: rows (y) first, then columns (x).
    return img[y:y + size, x:x + size].copy(), (x, y, size)


def resize_to_target(square):
    """
    Resize the square to 200x200.
    INTER_AREA averages source pixels, which is the recommended method for
    shrinking (it avoids aliasing / moire).
    """
    return cv2.resize(square, (TARGET_SIZE, TARGET_SIZE), interpolation=cv2.INTER_AREA)


def save_pipeline_figure(original, box, cropped, final):
    """Save a figure: original (with crop box) -> cropped square -> 200x200."""
    x, y, s = box
    preview = original.copy()
    thickness = max(3, original.shape[1] // 200)
    cv2.rectangle(preview, (x, y), (x + s - 1, y + s - 1), (0, 255, 0), thickness)

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.6))
    titles = [f"Original {original.shape[1]}x{original.shape[0]} (green = crop)",
              f"Cropped square {s}x{s}", "Final 200x200"]
    for ax, im, t in zip(axes, [preview, cropped, final], titles):
        # Matplotlib expects RGB, OpenCV stores BGR -> convert for display only.
        ax.imshow(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
        ax.set_title(t)
        ax.axis("off")
    fig.tight_layout()
    out = OUTPUT_IMAGES_DIR / "00_preparation_pipeline.png"
    fig.savefig(out, dpi=110)
    plt.close(fig)
    return out


def main():
    parser = argparse.ArgumentParser(description="Crop + resize phone photo to 200x200.")
    parser.add_argument("--input", help="path to the original photo")
    parser.add_argument("--crop", nargs=3, type=int, metavar=("X", "Y", "SIZE"),
                        help="custom square crop (top-left x, y and side length)")
    args = parser.parse_args()

    ensure_dirs(INPUT_DIR, RAW_DIR, OUTPUT_IMAGES_DIR)
    src = find_original(args.input)
    original = load_original(src)
    print(f"Loaded original photo  shape={original.shape} dtype={original.dtype}")

    # Privacy: publish only a metadata-free copy of the original photograph.
    if src.resolve() != CLEAN_ORIGINAL.resolve() or has_metadata(src):
        if has_metadata(src):
            print("  EXIF/GPS metadata found in the camera file -> removed in the public copy")
        save_clean_original(original)
        print(f"Saved {rel(CLEAN_ORIGINAL)} (metadata-free)")

    cropped, box = square_crop(original, tuple(args.crop) if args.crop else None)
    final = resize_to_target(cropped)

    # Required check: final working image must be exactly 200 x 200, 8-bit.
    assert final.shape[:2] == (TARGET_SIZE, TARGET_SIZE), final.shape
    assert final.dtype == np.uint8

    cv2.imwrite(str(CROPPED_IMAGE), cropped)
    cv2.imwrite(str(FINAL_IMAGE), final)  # PNG = lossless, keeps exact values
    fig = save_pipeline_figure(original, box, cropped, final)

    # Record the preparation parameters so the report can cite them.
    info = INPUT_DIR / "preparation_info.csv"
    info.write_text(
        "original_file,original_width,original_height,crop_x,crop_y,crop_size,"
        "final_width,final_height,resize_interpolation\n"
        f"{CLEAN_ORIGINAL.name},{original.shape[1]},{original.shape[0]},{box[0]},{box[1]},{box[2]},"
        f"{final.shape[1]},{final.shape[0]},INTER_AREA\n")

    print(f"Crop box (x, y, size) = {box}")
    print(f"Saved {rel(CROPPED_IMAGE)}  ({cropped.shape[1]}x{cropped.shape[0]})")
    print(f"Saved {rel(FINAL_IMAGE)}  ({final.shape[1]}x{final.shape[0]}, uint8, BGR)")
    print(f"Saved {rel(fig)}")


if __name__ == "__main__":
    main()
