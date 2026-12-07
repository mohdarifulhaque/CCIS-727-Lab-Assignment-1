"""
opencv_operations.py
--------------------
Step 2 of the pipeline: Part A (image -> CSV matrices) and Part B (all 32
required OpenCV operations).

Every operation saves
  * a PNG visual result in output_images/
  * one or more numeric CSV matrices in csv_full_image/
and is logged in csv_full_image/operations_summary.csv (used by the report).

IMPORTANT - channel order: cv2.imread returns pixels in **B, G, R** order.
img[:, :, 0] is Blue, img[:, :, 1] is Green, img[:, :, 2] is Red.

Usage (from the repository root):
    python src/opencv_operations.py
"""

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from utils import (CSV_FULL_DIR, OUTPUT_IMAGES_DIR, ensure_dirs,
                   load_working_image, rel, save_matrix_csv)

KERNEL_3X3 = np.ones((3, 3), np.uint8)  # structuring element for morphology
SUMMARY_ROWS = []                        # filled by record()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def save_png(name, image):
    """Write an 8-bit image (gray or BGR) to output_images/<name>.png."""
    path = OUTPUT_IMAGES_DIR / f"{name}.png"
    cv2.imwrite(str(path), image)
    return path


def save_csv(name, matrix, decimals=None):
    """Write a numeric matrix to csv_full_image/<name>.csv (numbers only)."""
    path = CSV_FULL_DIR / f"{name}.csv"
    save_matrix_csv(matrix, path, decimals)
    return path


def to_display(signed):
    """
    Map a signed/float response (Sobel, Laplacian) to 0..255 for viewing only:
    |value| then saturate to uint8 (cv2.convertScaleAbs). The CSV keeps the
    original signed float values.
    """
    return cv2.convertScaleAbs(signed)


def record(num, name, func, params, png, csvs, result, reference=None):
    """
    Store one row of the operations summary.

    `reference` (optional) is the input grayscale image; when the result has the
    same shape we compute the mean absolute change, used in the discussion to
    find "which operation produced the largest visual change".
    """
    res = np.asarray(result)
    change = ""
    if reference is not None and res.shape == reference.shape:
        change = f"{np.mean(np.abs(res.astype(np.float64) - reference.astype(np.float64))):.3f}"
    SUMMARY_ROWS.append({
        "op": num, "name": name, "opencv_function": func, "parameters": params,
        "output_image": rel(png) if png else "",
        "output_csv": ";".join(rel(c) for c in csvs),
        "output_shape": "x".join(str(s) for s in res.shape),
        "dtype": str(res.dtype),
        "min": f"{float(res.min()):.3f}", "max": f"{float(res.max()):.3f}",
        "mean": f"{float(res.mean()):.3f}",
        "mean_abs_change_vs_gray": change,
    })
    print(f"  op{num:02d} {name:<32} -> {res.shape} {res.dtype}")


def stats_row(label, arr, channels, order):
    """One metadata row for image_metadata.csv."""
    return {
        "matrix": label, "shape": str(arr.shape), "width": arr.shape[1],
        "height": arr.shape[0], "channels": channels, "dtype": str(arr.dtype),
        "channel_order": order, "min": int(arr.min()), "max": int(arr.max()),
        "mean": round(float(arr.mean()), 4), "std": round(float(arr.std()), 4),
    }


def write_dict_csv(path, rows):
    """Write a list of dicts as a CSV table with a header row (pandas, no index)."""
    pd.DataFrame(rows).to_csv(path, index=False)


# ---------------------------------------------------------------------------
# Part A - image properties and CSV matrices
# ---------------------------------------------------------------------------
def part_a(img):
    """Report properties, export gray/B/G/R matrices and metadata."""
    h, w = img.shape[:2]
    channels = img.shape[2] if img.ndim == 3 else 1
    print("Part A - image properties (OpenCV loads colour images as BGR)")
    print(f"  width={w} height={h} channels={channels} shape={img.shape} dtype={img.dtype}")
    print(f"  min={img.min()} max={img.max()} mean={img.mean():.4f} std={img.std():.4f}")

    # Weighted grayscale: Y = 0.114 B + 0.587 G + 0.299 R
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    # cv2.split returns the planes in storage order -> (B, G, R)
    b, g, r = cv2.split(img)

    save_csv("image_gray_200x200", gray)
    save_csv("image_blue_200x200", b)
    save_csv("image_green_200x200", g)
    save_csv("image_red_200x200", r)

    rows = [stats_row("color_image_BGR", img, channels, "B,G,R"),
            stats_row("grayscale", gray, 1, "single (luma)"),
            stats_row("blue_channel", b, 1, "index 0 of BGR"),
            stats_row("green_channel", g, 1, "index 1 of BGR"),
            stats_row("red_channel", r, 1, "index 2 of BGR")]
    write_dict_csv(CSV_FULL_DIR / "image_metadata.csv", rows)
    return gray, (b, g, r)


# ---------------------------------------------------------------------------
# Part B 4.1 - colour and intensity
# ---------------------------------------------------------------------------
def color_intensity_ops(img, gray, channels):
    b, g, r = channels

    # 1. BGR -> grayscale
    p = save_png("01_grayscale", gray)
    record(1, "Grayscale conversion", "cv2.cvtColor", "code=COLOR_BGR2GRAY",
           p, [CSV_FULL_DIR / "image_gray_200x200.csv"], gray)

    # 2. Channel separation. Each channel is shown as a gray image and as a
    #    colour image where the other two channels are zero.
    zeros = np.zeros_like(b)
    save_png("02_channel_blue", b)
    save_png("02_channel_green", g)
    save_png("02_channel_red", r)
    tinted = np.hstack([cv2.merge([b, zeros, zeros]),
                        cv2.merge([zeros, g, zeros]),
                        cv2.merge([zeros, zeros, r])])
    p = save_png("02_channels_tinted_BGR", tinted)
    record(2, "Channel separation (B, G, R)", "cv2.split", "returns B, G, R planes",
           p, [CSV_FULL_DIR / f"image_{c}_200x200.csv" for c in ("blue", "green", "red")],
           np.stack([b, g, r]))

    # 3. Merge back; reconstruction must be bit-identical to the original.
    merged = cv2.merge([b, g, r])
    assert np.array_equal(merged, img), "merge(split(img)) must equal img"
    p = save_png("03_merged_reconstruction", merged)
    c = save_csv("op03_merged_abs_difference_200x200",
                 np.abs(merged.astype(int) - img.astype(int)).max(axis=2))
    record(3, "Merge channels (reconstruction)", "cv2.merge", "order [B, G, R]",
           p, [c], merged)

    # 4. Negative: 255 - I  (bitwise NOT of an 8-bit value equals 255 - value)
    neg_gray = cv2.bitwise_not(gray)
    save_png("04_negative_color", cv2.bitwise_not(img))
    p = save_png("04_negative", neg_gray)
    c = save_csv("op04_negative_gray_200x200", neg_gray)
    record(4, "Negative", "cv2.bitwise_not", "I_neg = 255 - I", p, [c], neg_gray, gray)

    # 5. Brightness +40 with saturation: cv2.add clips to [0, 255]
    #    (plain NumPy uint8 addition would wrap around 250+40 -> 34!).
    bright = cv2.add(gray, 40)
    save_png("05_brightness_plus40_color", cv2.add(img, (40, 40, 40, 0)))
    p = save_png("05_brightness_plus40", bright)
    c = save_csv("op05_brightness_gray_200x200", bright)
    record(5, "Brightness +40", "cv2.add", "value=40, saturating", p, [c], bright, gray)

    # 6. Contrast x1.25: convertScaleAbs computes saturate(round(|1.25*I + 0|))
    contrast = cv2.convertScaleAbs(gray, alpha=1.25, beta=0)
    save_png("06_contrast_x1.25_color", cv2.convertScaleAbs(img, alpha=1.25, beta=0))
    p = save_png("06_contrast_x1.25", contrast)
    c = save_csv("op06_contrast_gray_200x200", contrast)
    record(6, "Contrast x1.25", "cv2.convertScaleAbs", "alpha=1.25, beta=0",
           p, [c], contrast, gray)

    # 7. Binary threshold: 255 if I > 127 else 0
    _, binary = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)
    p = save_png("07_threshold", binary)
    c = save_csv("op07_threshold_binary_200x200", binary)
    record(7, "Binary threshold", "cv2.threshold",
           "thresh=127, maxval=255, THRESH_BINARY", p, [c], binary, gray)

    # 8. Histogram equalisation: maps intensities through the normalised CDF
    equalized = cv2.equalizeHist(gray)
    p = save_png("08_equalized", equalized)
    c = save_csv("op08_equalized_gray_200x200", equalized)
    record(8, "Histogram equalization", "cv2.equalizeHist", "8-bit grayscale input",
           p, [c], equalized, gray)

    # 9. Histograms (256 bins each)
    hist_o = cv2.calcHist([gray], [0], None, [256], [0, 256]).ravel()
    hist_e = cv2.calcHist([equalized], [0], None, [256], [0, 256]).ravel()
    c = save_csv("op09_histograms_256x2", np.column_stack([hist_o, hist_e]).astype(int))
    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    axes[0, 0].imshow(gray, cmap="gray", vmin=0, vmax=255); axes[0, 0].set_title("Original gray")
    axes[0, 1].imshow(equalized, cmap="gray", vmin=0, vmax=255); axes[0, 1].set_title("Equalized")
    for ax in axes[0]:
        ax.axis("off")
    axes[1, 0].bar(range(256), hist_o, width=1.0, color="#4a4a4a")
    axes[1, 0].set_title("Original histogram")
    axes[1, 1].bar(range(256), hist_e, width=1.0, color="#2b6cb0")
    axes[1, 1].set_title("Equalized histogram")
    for ax in axes[1]:
        ax.set_xlim(0, 255); ax.set_xlabel("Intensity"); ax.set_ylabel("Pixel count")
    # Cumulative distributions (dashed) on a twin axis show the flattening.
    for ax, hst in zip(axes[1], (hist_o, hist_e)):
        tw = ax.twinx(); tw.plot(np.cumsum(hst) / hst.sum(), "r--", lw=1); tw.set_ylim(0, 1.02)
        tw.set_ylabel("CDF", color="r")
    fig.tight_layout()
    p = OUTPUT_IMAGES_DIR / "09_histograms.png"
    fig.savefig(p, dpi=110); plt.close(fig)
    record(9, "Histograms (original vs equalized)", "cv2.calcHist",
           "channels=[0], histSize=[256], ranges=[0,256]", p, [c],
           np.column_stack([hist_o, hist_e]))

    return binary


# ---------------------------------------------------------------------------
# Part B 4.2 - geometric
# ---------------------------------------------------------------------------
def geometric_ops(img, gray):
    h, w = gray.shape

    # 10. Centre 100x100 crop: rows/cols 50..149
    y0, x0 = (h - 100) // 2, (w - 100) // 2
    center = img[y0:y0 + 100, x0:x0 + 100]
    p = save_png("10_center_crop_100x100", center)
    c = save_csv("op10_center_crop_gray_100x100", gray[y0:y0 + 100, x0:x0 + 100])
    record(10, "Centre 100x100 crop", "NumPy slicing img[50:150, 50:150]",
           "rows 50-149, cols 50-149", p, [c], gray[y0:y0 + 100, x0:x0 + 100])

    # 11. Horizontal flip (mirror left-right): out(r, c) = in(r, W-1-c)
    hflip = cv2.flip(img, 1)
    p = save_png("11_flip_horizontal", hflip)
    c = save_csv("op11_flip_horizontal_gray_200x200", cv2.flip(gray, 1))
    record(11, "Horizontal flip", "cv2.flip", "flipCode=1", p, [c], cv2.flip(gray, 1), gray)

    # 12. Vertical flip (upside-down): out(r, c) = in(H-1-r, c)
    vflip = cv2.flip(img, 0)
    p = save_png("12_flip_vertical", vflip)
    c = save_csv("op12_flip_vertical_gray_200x200", cv2.flip(gray, 0))
    record(12, "Vertical flip", "cv2.flip", "flipCode=0", p, [c], cv2.flip(gray, 0), gray)

    # 13. 90-degree clockwise rotation (pure index permutation, no interpolation)
    rot90 = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
    p = save_png("13_rotate_90_clockwise", rot90)
    g90 = cv2.rotate(gray, cv2.ROTATE_90_CLOCKWISE)
    c = save_csv("op13_rotate90_gray_200x200", g90)
    record(13, "Rotate 90 degrees", "cv2.rotate", "ROTATE_90_CLOCKWISE", p, [c], g90, gray)

    # 14. 30-degree rotation about the centre (counter-clockwise, positive angle).
    #     M = [[a, b, (1-a)cx - b cy], [-b, a, b cx + (1-a) cy]], a=cos30, b=sin30
    M = cv2.getRotationMatrix2D((w / 2, h / 2), 30, 1.0)
    rot30 = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR,
                           borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    g30 = cv2.warpAffine(gray, M, (w, h), flags=cv2.INTER_LINEAR)
    p = save_png("14_rotate_30_center", rot30)
    c1 = save_csv("op14_rotate30_gray_200x200", g30)
    c2 = save_csv("op14_rotation_matrix_2x3", M, decimals=6)
    record(14, "Rotate 30 degrees about centre", "cv2.getRotationMatrix2D + cv2.warpAffine",
           "center=(100,100), angle=30, scale=1, INTER_LINEAR, black border",
           p, [c1, c2], g30, gray)

    # 15. Downscale 200 -> 100 (INTER_AREA = average of each 2x2 block)
    small = cv2.resize(img, (100, 100), interpolation=cv2.INTER_AREA)
    small_g = cv2.resize(gray, (100, 100), interpolation=cv2.INTER_AREA)
    p = save_png("15_resize_100x100", small)
    c = save_csv("op15_resize_gray_100x100", small_g)
    record(15, "Resize 200 -> 100", "cv2.resize", "dsize=(100,100), INTER_AREA",
           p, [c], small_g)

    # 16. Upscale 100 -> 200 with nearest-neighbour and bilinear
    up_nn = cv2.resize(small, (200, 200), interpolation=cv2.INTER_NEAREST)
    up_bl = cv2.resize(small, (200, 200), interpolation=cv2.INTER_LINEAR)
    up_nn_g = cv2.resize(small_g, (200, 200), interpolation=cv2.INTER_NEAREST)
    up_bl_g = cv2.resize(small_g, (200, 200), interpolation=cv2.INTER_LINEAR)
    p1 = save_png("16a_upscale_nearest_200x200", up_nn)
    p2 = save_png("16b_upscale_bilinear_200x200", up_bl)
    c1 = save_csv("op16a_upscale_nearest_gray_200x200", up_nn_g)
    c2 = save_csv("op16b_upscale_bilinear_gray_200x200", up_bl_g)
    record(16, "Upscale 100 -> 200 (nearest)", "cv2.resize", "dsize=(200,200), INTER_NEAREST",
           p1, [c1], up_nn_g, gray)
    SUMMARY_ROWS[-1]["op"] = "16a"
    record(16, "Upscale 100 -> 200 (bilinear)", "cv2.resize", "dsize=(200,200), INTER_LINEAR",
           p2, [c2], up_bl_g, gray)
    SUMMARY_ROWS[-1]["op"] = "16b"
    compare_interpolation(gray, up_nn_g, up_bl_g, up_nn, up_bl, img)


def compare_interpolation(gray, nn, bl, nn_c, bl_c, img):
    """Quantitative + visual comparison of nearest-neighbour vs bilinear."""
    def grad_energy(a):
        gx = cv2.Sobel(a, cv2.CV_64F, 1, 0, ksize=3)
        gy = cv2.Sobel(a, cv2.CV_64F, 0, 1, ksize=3)
        return float(np.mean(np.hypot(gx, gy)))

    def blockiness(a):
        # mean |difference| across the 2-pixel block boundaries vs. inside blocks
        d = np.abs(np.diff(a.astype(np.float64), axis=1))
        return float(d[:, 1::2].mean() / max(d[:, 0::2].mean(), 1e-9))

    rows = []
    for label, a in (("original_gray", gray), ("nearest", nn), ("bilinear", bl)):
        err = a.astype(np.float64) - gray.astype(np.float64)
        rows.append({
            "image": label,
            "unique_values": int(len(np.unique(a))),
            "mean_abs_error_vs_original": round(float(np.mean(np.abs(err))), 4),
            "rmse_vs_original": round(float(np.sqrt(np.mean(err ** 2))), 4),
            "mean_gradient_magnitude(sharpness)": round(grad_energy(a), 4),
            "blockiness_ratio(boundary/inside)": round(blockiness(a), 4),
        })
    rows.append({"image": "nearest_minus_bilinear_mean_abs",
                 "unique_values": "", "mean_abs_error_vs_original":
                 round(float(np.mean(np.abs(nn.astype(float) - bl.astype(float)))), 4),
                 "rmse_vs_original": "", "mean_gradient_magnitude(sharpness)": "",
                 "blockiness_ratio(boundary/inside)": ""})
    write_dict_csv(CSV_FULL_DIR / "interpolation_comparison.csv", rows)

    # Visual: full images + a 4x zoom of the centre 40x40 region
    fig, axes = plt.subplots(2, 3, figsize=(12, 8))
    zoom = slice(80, 120)
    for k, (t, im) in enumerate((("Original 200x200", img), ("Nearest-neighbour", nn_c),
                                 ("Bilinear", bl_c))):
        axes[0, k].imshow(cv2.cvtColor(im, cv2.COLOR_BGR2RGB)); axes[0, k].set_title(t)
        axes[1, k].imshow(cv2.cvtColor(im[zoom, zoom], cv2.COLOR_BGR2RGB),
                          interpolation="nearest")
        axes[1, k].set_title(t + " - zoom rows/cols 80-119")
    for ax in axes.ravel():
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(OUTPUT_IMAGES_DIR / "16c_interpolation_comparison.png", dpi=110)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Part B 4.3 - spatial filters
# ---------------------------------------------------------------------------
def filtering_ops(img, gray):
    # 17. 3x3 mean (box) filter: every output = average of 9 neighbours
    mean_g = cv2.blur(gray, (3, 3))
    save_png("17_mean_blur_color", cv2.blur(img, (3, 3)))
    p = save_png("17_mean_blur", mean_g)
    c = save_csv("op17_mean_gray_200x200", mean_g)
    record(17, "Mean (box) filter 3x3", "cv2.blur",
           "ksize=(3,3), kernel=(1/9)*ones, BORDER_REFLECT_101", p, [c], mean_g, gray)

    # 18. 3x3 Gaussian: with sigma=0 and ksize=3 OpenCV builds [1,2,1]/4 per
    #     axis, i.e. the (1/16)[[1,2,1],[2,4,2],[1,2,1]] kernel.
    gauss_g = cv2.GaussianBlur(gray, (3, 3), 0)
    save_png("18_gaussian_blur_color", cv2.GaussianBlur(img, (3, 3), 0))
    p = save_png("18_gaussian_blur", gauss_g)
    c = save_csv("op18_gaussian_gray_200x200", gauss_g)
    record(18, "Gaussian filter 3x3", "cv2.GaussianBlur",
           "ksize=(3,3), sigmaX=0 -> (1/16)[1 2 1;2 4 2;1 2 1]", p, [c], gauss_g, gray)

    # 19. 3x3 median: middle value (5th of 9 sorted) - non-linear
    med_g = cv2.medianBlur(gray, 3)
    save_png("19_median_blur_color", cv2.medianBlur(img, 3))
    p = save_png("19_median_blur", med_g)
    c = save_csv("op19_median_gray_200x200", med_g)
    record(19, "Median filter 3x3", "cv2.medianBlur", "ksize=3", p, [c], med_g, gray)

    noise_experiment(gray)


def psnr(a, b):
    """Peak signal-to-noise ratio in dB (higher = closer to the clean image)."""
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return float("inf") if mse == 0 else 10 * np.log10(255.0 ** 2 / mse)


def noise_experiment(gray):
    """
    Which filter reduces noise best? Add reproducible Gaussian noise and
    salt-and-pepper noise, filter with each method, and measure PSNR.
    """
    rng = np.random.default_rng(727)  # fixed seed -> reproducible results
    gauss_noisy = np.clip(gray + rng.normal(0, 15, gray.shape), 0, 255).astype(np.uint8)
    sp_noisy = gray.copy()
    u = rng.random(gray.shape)
    sp_noisy[u < 0.03] = 0
    sp_noisy[u > 0.97] = 255

    filters = {"mean": lambda a: cv2.blur(a, (3, 3)),
               "gaussian": lambda a: cv2.GaussianBlur(a, (3, 3), 0),
               "median": lambda a: cv2.medianBlur(a, 3)}
    rows, tiles = [], []
    for noise_name, noisy in (("gaussian_sigma15", gauss_noisy), ("salt_pepper_6pct", sp_noisy)):
        row = {"noise": noise_name, "noisy_psnr_db": round(psnr(gray, noisy), 3)}
        tiles_row = [noisy]
        for fname, f in filters.items():
            out = f(noisy)
            row[f"{fname}_psnr_db"] = round(psnr(gray, out), 3)
            tiles_row.append(out)
        row["best_filter"] = max(filters, key=lambda k: row[f"{k}_psnr_db"])
        rows.append(row)
        tiles.append(np.hstack(tiles_row))
    write_dict_csv(CSV_FULL_DIR / "filter_noise_comparison.csv", rows)
    save_png("19b_noise_filter_comparison", np.vstack(tiles))


# ---------------------------------------------------------------------------
# Part B 4.4 - edges (signed float data types!)
# ---------------------------------------------------------------------------
def edge_ops(gray):
    # Sobel must be computed in CV_64F: negative gradients would be clipped to 0
    # (or wrap) if stored straight into uint8.
    gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)  # Gx=[-1 0 1;-2 0 2;-1 0 1]
    gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)  # Gy=[-1 -2 -1;0 0 0;1 2 1]
    mag = cv2.magnitude(gx, gy)                      # sqrt(Gx^2 + Gy^2)

    p = save_png("20_sobel_x_abs", to_display(gx))
    c = save_csv("op20_sobel_x_float_200x200", gx, 3)
    record(20, "Sobel horizontal (Gx)", "cv2.Sobel",
           "ddepth=CV_64F, dx=1, dy=0, ksize=3", p, [c], gx)
    p = save_png("21_sobel_y_abs", to_display(gy))
    c = save_csv("op21_sobel_y_float_200x200", gy, 3)
    record(21, "Sobel vertical (Gy)", "cv2.Sobel",
           "ddepth=CV_64F, dx=0, dy=1, ksize=3", p, [c], gy)
    p = save_png("22_sobel_magnitude", to_display(mag))
    c = save_csv("op22_sobel_magnitude_float_200x200", mag, 4)
    record(22, "Sobel gradient magnitude", "cv2.magnitude",
           "sqrt(Gx^2 + Gy^2), float64", p, [c], mag)

    # Laplacian (ksize=1 kernel [0 1 0;1 -4 1;0 1 0]) - second derivative
    lap = cv2.Laplacian(gray, cv2.CV_64F, ksize=1)
    p = save_png("23_laplacian_abs", to_display(lap))
    c = save_csv("op23_laplacian_float_200x200", lap, 3)
    record(23, "Laplacian", "cv2.Laplacian",
           "ddepth=CV_64F, ksize=1 -> [0 1 0;1 -4 1;0 1 0]", p, [c], lap)

    # Canny: Gaussian-free here (input used directly), Sobel gradients,
    # non-maximum suppression and hysteresis thresholds 50 / 150.
    canny = cv2.Canny(gray, 50, 150)
    p = save_png("24_canny", canny)
    c = save_csv("op24_canny_200x200", canny)
    record(24, "Canny edges", "cv2.Canny",
           "threshold1=50, threshold2=150, apertureSize=3, L2gradient=False",
           p, [c], canny)

    # Side-by-side figure for the discussion
    fig, axes = plt.subplots(1, 4, figsize=(15, 4))
    for ax, (t, im) in zip(axes, (("|Sobel Gx|", to_display(gx)), ("Sobel magnitude", to_display(mag)),
                                  ("|Laplacian|", to_display(lap)), ("Canny", canny))):
        ax.imshow(im, cmap="gray", vmin=0, vmax=255); ax.set_title(t); ax.axis("off")
    fig.tight_layout()
    fig.savefig(OUTPUT_IMAGES_DIR / "24b_edge_comparison.png", dpi=110)
    plt.close(fig)
    return canny


# ---------------------------------------------------------------------------
# Part B 4.5 - morphology on the binary image
# ---------------------------------------------------------------------------
def morphology_ops(binary):
    ops = [
        (25, "Erosion", "cv2.erode", cv2.erode(binary, KERNEL_3X3, iterations=1), "25_erosion"),
        (26, "Dilation", "cv2.dilate", cv2.dilate(binary, KERNEL_3X3, iterations=1), "26_dilation"),
        (27, "Opening (erode then dilate)", "cv2.morphologyEx",
         cv2.morphologyEx(binary, cv2.MORPH_OPEN, KERNEL_3X3), "27_opening"),
        (28, "Closing (dilate then erode)", "cv2.morphologyEx",
         cv2.morphologyEx(binary, cv2.MORPH_CLOSE, KERNEL_3X3), "28_closing"),
    ]
    tiles = [binary]
    for num, name, func, out, fname in ops:
        p = save_png(fname, out)
        c = save_csv(f"op{num:02d}_{fname[3:]}_200x200", out)
        record(num, name, func, "kernel = 3x3 ones, iterations=1", p, [c], out, binary)
        tiles.append(out)
    save_png("28b_morphology_strip", np.hstack(tiles))


# ---------------------------------------------------------------------------
# Part B 4.6 - contours
# ---------------------------------------------------------------------------
def contour_ops(img, binary):
    # 29. External contours of the white regions in the binary threshold image
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        print("  [WARN] no contours found")
        return

    # 30. Contour mask: 255 on every contour outline, 0 elsewhere
    mask = np.zeros(binary.shape, np.uint8)
    cv2.drawContours(mask, contours, -1, 255, thickness=1)
    p = save_png("30_contour_mask", mask)
    c = save_csv("op30_contour_mask_200x200", mask)
    record(29, "Find contours", "cv2.findContours",
           f"RETR_EXTERNAL, CHAIN_APPROX_SIMPLE on binary; {len(contours)} contours",
           None, [], np.array([len(contours)]))
    record(30, "Contour mask", "cv2.drawContours", "all contours, colour 255, thickness 1",
           p, [c], mask)

    # 31. Draw all contours (green) on a copy of the original colour image
    drawn = img.copy()
    cv2.drawContours(drawn, contours, -1, (0, 255, 0), 1)

    # 32. Largest contour by area + its measurements
    largest = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(largest)
    perim = cv2.arcLength(largest, closed=True)
    x, y, w, h = cv2.boundingRect(largest)
    m = cv2.moments(largest)
    if m["m00"] != 0:  # centroid exists only when the area moment is non-zero
        cx, cy = m["m10"] / m["m00"], m["m01"] / m["m00"]
    else:
        cx = cy = float("nan")
    cv2.drawContours(drawn, [largest], -1, (0, 0, 255), 2)
    cv2.rectangle(drawn, (x, y), (x + w - 1, y + h - 1), (255, 0, 0), 1)
    if not np.isnan(cx):
        cv2.circle(drawn, (int(round(cx)), int(round(cy))), 3, (0, 255, 255), -1)
    p = save_png("31_contours_drawn", drawn)
    record(31, "Draw contours on original", "cv2.drawContours",
           "all = green 1px, largest = red 2px, bbox = blue, centroid = yellow", p, [], drawn)

    # filled mask of the largest contour as an extra matrix
    largest_mask = np.zeros(binary.shape, np.uint8)
    cv2.drawContours(largest_mask, [largest], -1, 255, thickness=cv2.FILLED)
    c = save_csv("op32_largest_contour_filled_mask_200x200", largest_mask)

    write_dict_csv(CSV_FULL_DIR / "contour_measurements.csv", [{
        "num_contours": len(contours), "largest_contour_points": len(largest),
        "area": round(area, 3), "perimeter": round(perim, 3),
        "bbox_x": x, "bbox_y": y, "bbox_width": w, "bbox_height": h,
        "centroid_x": round(cx, 3), "centroid_y": round(cy, 3),
    }])
    record(32, "Largest contour measurements",
           "cv2.contourArea, cv2.arcLength, cv2.boundingRect, cv2.moments",
           f"area={area:.1f}, perimeter={perim:.1f}, bbox=({x},{y},{w},{h})",
           None, [CSV_FULL_DIR / "contour_measurements.csv", c], largest_mask)


# ---------------------------------------------------------------------------
def main():
    ensure_dirs(OUTPUT_IMAGES_DIR, CSV_FULL_DIR)
    img = load_working_image()  # validated: loaded, 200x200, uint8, BGR

    gray, channels = part_a(img)
    print("Part B - OpenCV operations")
    binary = color_intensity_ops(img, gray, channels)
    geometric_ops(img, gray)
    filtering_ops(img, gray)
    edge_ops(gray)
    morphology_ops(binary)
    contour_ops(img, binary)

    write_dict_csv(CSV_FULL_DIR / "operations_summary.csv", SUMMARY_ROWS)
    print(f"Done. Images -> {rel(OUTPUT_IMAGES_DIR)}/, matrices -> {rel(CSV_FULL_DIR)}/")


if __name__ == "__main__":
    main()
