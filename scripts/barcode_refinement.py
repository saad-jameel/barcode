"""
barcode_refinement.py — Barcode image refinement using Lanczos & Bicubic interpolation.

This script takes a preprocessed barcode image and refines it for better
decodability. It uses only deterministic, non-hallucinating upscaling methods
(Lanczos and Bicubic) that are safe for barcode reconstruction.

Pipeline Steps:
  1. Load & convert to grayscale
  2. Detect barcode bar region (exclude text below barcode)
  3. Deskew (correct slight rotation)
  4. Super-resolve using Lanczos and/or Bicubic interpolation
  5. Clean binarization using Otsu thresholding
  6. Morphological bar repair (fill gaps in vertical bars)
  7. Scan-line consistency (majority vote across rows for clean output)
  8. Save all intermediate and final results

Usage:
  python scripts/barcode_refinement.py -i <input_image> -o <output_dir> [--scale 4] [--method both]
"""

import cv2
import numpy as np
import os
import argparse
from PIL import Image


# ============================================================
# Step 1: Detect Barcode Bar Region (Exclude Text)
# ============================================================
def crop_barcode_bars(img_gray, padding=5):
    """
    Separate the barcode bars from the text/numbers below using
    horizontal projection analysis. The barcode region is the longest
    continuous band of rows with consistent ink density.
    """
    h, w = img_gray.shape

    # Binarize for analysis (THRESH_BINARY_INV: black pixels become white/foreground)
    _, binary = cv2.threshold(img_gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    # Horizontal projection: count of foreground pixels per row
    h_proj = np.sum(binary, axis=1) / 255.0

    # Normalize
    max_proj = np.max(h_proj) if np.max(h_proj) > 0 else 1
    h_proj_norm = h_proj / max_proj

    # Find rows that have "barcode-like" density (above a low threshold)
    # Barcode rows typically have 20-60% ink coverage
    active_rows = h_proj_norm > 0.15

    # Find continuous runs of active rows
    runs = []
    in_run = False
    start = 0
    for i in range(h):
        if active_rows[i] and not in_run:
            start = i
            in_run = True
        elif not active_rows[i] and in_run:
            runs.append((start, i - 1, i - 1 - start))
            in_run = False
    if in_run:
        runs.append((start, h - 1, h - 1 - start))

    if not runs:
        print("  [!] Could not detect barcode region. Using full image.")
        return img_gray, (0, 0, w, h)

    # Pick the longest continuous run (the barcode bars)
    best_run = max(runs, key=lambda r: r[2])
    y_start, y_end = best_run[0], best_run[1]

    # Apply padding
    y_start = max(0, y_start - padding)
    y_end = min(h - 1, y_end + padding)

    cropped = img_gray[y_start:y_end + 1, :]
    return cropped, (0, y_start, w, y_end + 1)


# ============================================================
# Step 2: Deskewing
# ============================================================
def deskew_barcode(img_gray):
    """
    Detect and correct slight rotation in the barcode image.
    Uses Hough Line Transform to find the dominant vertical bar angle.
    """
    _, binary = cv2.threshold(img_gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    edges = cv2.Canny(binary, 50, 150, apertureSize=3)

    lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=30,
                            minLineLength=img_gray.shape[0] // 4, maxLineGap=10)

    if lines is None or len(lines) == 0:
        return img_gray, 0.0

    # Find dominant angle from near-vertical lines
    angles = []
    for line in lines:
        x1, y1, x2, y2 = line[0]
        dx = x2 - x1
        dy = y2 - y1
        if abs(dy) > abs(dx):  # Near-vertical lines only
            angle = np.degrees(np.arctan2(dx, dy))
            if abs(angle) < 20:
                angles.append(angle)

    if not angles:
        return img_gray, 0.0

    median_angle = np.median(angles)

    if abs(median_angle) < 0.5:
        return img_gray, median_angle

    h, w = img_gray.shape
    center = (w // 2, h // 2)
    rotation_matrix = cv2.getRotationMatrix2D(center, median_angle, 1.0)
    deskewed = cv2.warpAffine(img_gray, rotation_matrix, (w, h),
                               flags=cv2.INTER_NEAREST,
                               borderMode=cv2.BORDER_CONSTANT,
                               borderValue=255)
    return deskewed, median_angle


# ============================================================
# Step 3: Super-Resolution via Lanczos / Bicubic
# ============================================================
def upscale_lanczos(img_gray, scale_factor):
    """
    Upscale using Lanczos interpolation (PIL).
    Lanczos uses a sinc-based kernel that preserves sharp edges — ideal
    for barcode bars where precision matters.
    """
    pil_img = Image.fromarray(img_gray)
    new_size = (pil_img.width * scale_factor, pil_img.height * scale_factor)
    upscaled = pil_img.resize(new_size, Image.LANCZOS)
    return np.array(upscaled)


def upscale_bicubic(img_gray, scale_factor):
    """
    Upscale using Bicubic interpolation (OpenCV).
    Bicubic is smoother than bilinear and preserves bar edges well.
    """
    new_w = img_gray.shape[1] * scale_factor
    new_h = img_gray.shape[0] * scale_factor
    upscaled = cv2.resize(img_gray, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
    return upscaled


# ============================================================
# Step 4: Clean Binarization
# ============================================================
def clean_binarize(img_gray):
    """
    Apply Otsu's thresholding for clean bar/space separation.
    A light Gaussian blur smooths interpolation artifacts first.
    """
    blurred = cv2.GaussianBlur(img_gray, (3, 3), 0)
    _, binary = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return binary


# ============================================================
# Step 5: Morphological Bar Repair
# ============================================================
def repair_bars(binary_img):
    """
    Close small vertical gaps within bars using narrow vertical kernels.
    This reconnects broken bars without merging adjacent bars horizontally.
    """
    h, w = binary_img.shape

    # Vertical closing with a 1px-wide tall kernel
    vert_h = max(3, h // 12)
    kernel_vert = cv2.getStructuringElement(cv2.MORPH_RECT, (1, vert_h))
    repaired = cv2.morphologyEx(binary_img, cv2.MORPH_CLOSE, kernel_vert)

    # Remove isolated speckles
    kernel_denoise = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
    repaired = cv2.morphologyEx(repaired, cv2.MORPH_OPEN, kernel_denoise)

    return repaired


# ============================================================
# Step 6: Scan-Line Consistency (Majority Vote)
# ============================================================
def scanline_consistency(binary_img):
    """
    Use majority voting across the central 60% of rows.
    Each column gets the value that appears most often,
    creating perfectly uniform vertical bars.
    """
    h, w = binary_img.shape
    if h < 5:
        return binary_img

    y_start = int(h * 0.2)
    y_end = int(h * 0.8)
    central = binary_img[y_start:y_end, :]
    num_rows = central.shape[0]

    if num_rows == 0:
        return binary_img

    # Per-column majority vote
    col_sums = np.sum(central == 0, axis=0)  # count of black pixels
    consensus = np.where(col_sums > num_rows // 2, 0, 255).astype(np.uint8)

    cleaned = np.tile(consensus, (h, 1)).astype(np.uint8)
    return cleaned


# ============================================================
# Step 7: Final Cleanup (remove narrow noise artifacts)
# ============================================================
def final_cleanup(binary_img, min_bar_width=2):
    """
    Remove very narrow columns that are likely noise rather than
    real barcode bars.
    """
    h, w = binary_img.shape
    row = binary_img[0, :].copy()

    # Remove too-narrow black runs
    i = 0
    while i < w:
        if row[i] == 0:
            j = i
            while j < w and row[j] == 0:
                j += 1
            if (j - i) < min_bar_width:
                row[i:j] = 255
            i = j
        else:
            i += 1

    result = np.tile(row, (h, 1)).astype(np.uint8)
    return result


# ============================================================
# Main Refinement Pipeline
# ============================================================
def refine_barcode(input_path, output_dir, scale_factor=4, method="both"):
    """
    Full barcode refinement pipeline.

    Args:
        input_path:    Path to the input barcode image.
        output_dir:    Directory to save results.
        scale_factor:  Upscaling factor (default: 4x).
        method:        'lanczos', 'bicubic', or 'both'.
    """
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    basename = os.path.splitext(os.path.basename(input_path))[0]

    # --- Load ---
    img = cv2.imread(input_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        print(f"Error: Could not load image at '{input_path}'.")
        return

    print(f"=== Barcode Refinement Pipeline ===")
    print(f"  Input : {input_path} ({img.shape[1]}x{img.shape[0]})")
    print(f"  Scale : {scale_factor}x")
    print(f"  Method: {method}")
    print()

    # --- Step 1: Crop barcode bars (exclude text) ---
    print("[Step 1] Cropping barcode bar region (excluding text)...")
    cropped, bbox = crop_barcode_bars(img)
    save_step(output_dir, basename, "1_cropped_bars", cropped)
    print(f"  Barcode region: y={bbox[1]} to y={bbox[3]} -> {cropped.shape[1]}x{cropped.shape[0]}")

    # --- Step 2: Deskew ---
    print("[Step 2] Deskewing barcode...")
    deskewed, angle = deskew_barcode(cropped)
    save_step(output_dir, basename, "2_deskewed", deskewed)
    print(f"  Detected angle: {angle:.2f}°")

    # Determine which methods to run
    methods_to_run = []
    if method in ("lanczos", "both"):
        methods_to_run.append(("lanczos", upscale_lanczos))
    if method in ("bicubic", "both"):
        methods_to_run.append(("bicubic", upscale_bicubic))

    for method_name, upscale_fn in methods_to_run:
        print(f"\n{'='*50}")
        print(f"  Processing with: {method_name.upper()}")
        print(f"{'='*50}")

        # --- Step 3: Super-resolution ---
        print(f"[Step 3] Upscaling {scale_factor}x with {method_name}...")
        upscaled = upscale_fn(deskewed, scale_factor)
        save_step(output_dir, basename, f"3_{method_name}_upscaled", upscaled)
        print(f"  Result: {upscaled.shape[1]}x{upscaled.shape[0]}")

        # --- Step 4: Clean binarization ---
        print("[Step 4] Binarizing with Otsu thresholding...")
        binary = clean_binarize(upscaled)
        save_step(output_dir, basename, f"4_{method_name}_binary", binary)
        print("  Done.")

        # --- Step 5: Morphological bar repair ---
        print("[Step 5] Repairing broken bars (morphological closing)...")
        repaired = repair_bars(binary)
        save_step(output_dir, basename, f"5_{method_name}_repaired", repaired)
        print("  Done.")

        # --- Step 6: Scan-line consistency ---
        print("[Step 6] Applying scan-line consistency (majority vote)...")
        consistent = scanline_consistency(repaired)
        save_step(output_dir, basename, f"6_{method_name}_consistent", consistent)
        print("  Done.")

        # --- Step 7: Final cleanup ---
        print("[Step 7] Final cleanup (removing narrow artifacts)...")
        cleaned = final_cleanup(consistent, min_bar_width=max(2, scale_factor // 2))
        save_step(output_dir, basename, f"7_{method_name}_cleaned", cleaned)
        print("  Done.")

        # --- Save final result ---
        final_path = os.path.join(output_dir, f"{basename}_FINAL_{method_name}.png")
        cv2.imwrite(final_path, cleaned)
        print(f"\n  ✓ Final result saved: {final_path}")

    print(f"\n=== Pipeline Complete ===")
    print(f"  All outputs saved to: {output_dir}/")


def save_step(output_dir, basename, step_name, img):
    """Helper to save intermediate pipeline steps."""
    path = os.path.join(output_dir, f"{basename}_{step_name}.png")
    cv2.imwrite(path, img)


# ============================================================
# CLI Entry Point
# ============================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Refine barcode images using Lanczos/Bicubic interpolation for better decodability.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python scripts/barcode_refinement.py -i option1_results_ss/4_morphological_cleanup.png -o refined_results
  python scripts/barcode_refinement.py -i image.png -o output --scale 6 --method lanczos
        """
    )
    parser.add_argument("-i", "--input", required=True,
                        help="Path to the input barcode image.")
    parser.add_argument("-o", "--output", required=True,
                        help="Path to the output directory.")
    parser.add_argument("--scale", type=int, default=4,
                        help="Upscaling factor (default: 4).")
    parser.add_argument("--method", choices=["lanczos", "bicubic", "both"],
                        default="both",
                        help="Interpolation method to use (default: both).")

    args = parser.parse_args()
    refine_barcode(args.input, args.output, args.scale, args.method)
