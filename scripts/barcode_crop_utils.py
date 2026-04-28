"""
barcode_crop_utils.py — Shared barcode region detection utilities.

Provides functions to crop the barcode bar region from an image,
excluding text/numbers below and the arrow artifact on the right side.
"""

import cv2
import numpy as np


def crop_barcode_region(img_gray, padding=5):
    """
    Crop the barcode bar region, excluding text/numbers below
    and the arrow on the right side.
    """
    h, w = img_gray.shape
    _, binary = cv2.threshold(img_gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    # Step 1: Horizontal projection to find barcode bar rows
    h_proj = np.sum(binary, axis=1) / 255.0
    max_h = np.max(h_proj) if np.max(h_proj) > 0 else 1
    h_proj_norm = h_proj / max_h

    active_rows = h_proj_norm > 0.15
    runs_h = _find_runs(active_rows)

    if not runs_h:
        print("  [!] Could not detect barcode rows. Using full image.")
        cropped = img_gray
        bbox = (0, 0, w, h)
    else:
        best_h = max(runs_h, key=lambda r: r[2])
        y_start, y_end = best_h[0], best_h[1]

        # Step 2: Vertical projection to find barcode columns
        bar_region = binary[y_start:y_end + 1, :]
        v_proj = np.sum(bar_region, axis=0) / 255.0

        min_ink = max(3, (y_end - y_start) * 0.02)
        active_cols = v_proj > min_ink

        runs_v = _find_runs(active_cols)

        if not runs_v:
            x_start, x_end = 0, w - 1
        else:
            merged = _merge_close_runs(runs_v, max_gap=20)
            best_v = max(merged, key=lambda r: r[1] - r[0])
            x_start, x_end = best_v[0], best_v[1]

        y_start = max(0, y_start - padding)
        y_end = min(h - 1, y_end + padding)
        x_start = max(0, x_start - padding)
        x_end = min(w - 1, x_end + padding)

        cropped = img_gray[y_start:y_end + 1, x_start:x_end + 1]
        bbox = (x_start, y_start, x_end + 1, y_end + 1)

    return cropped, bbox


def _find_runs(active_mask):
    """
    Find continuous runs of True values in a boolean array.

    Returns:
        List of (start, end, length) tuples.
    """
    runs = []
    in_run = False
    start = 0
    for i in range(len(active_mask)):
        if active_mask[i] and not in_run:
            start = i
            in_run = True
        elif not active_mask[i] and in_run:
            runs.append((start, i - 1, i - 1 - start))
            in_run = False
    if in_run:
        runs.append((start, len(active_mask) - 1, len(active_mask) - 1 - start))
    return runs


def _merge_close_runs(runs, max_gap=20):
    """
    Merge runs that are separated by gaps smaller than max_gap.

    For barcode images, bars are separated by small gaps (a few pixels),
    while non-barcode elements (arrows, text) are separated by large gaps.

    Returns:
        List of (merged_start, merged_end) tuples.
    """
    if not runs:
        return []

    merged = [(runs[0][0], runs[0][1])]

    for i in range(1, len(runs)):
        gap = runs[i][0] - merged[-1][1]
        if gap <= max_gap:
            # Merge: extend the current group
            merged[-1] = (merged[-1][0], runs[i][1])
        else:
            # New group
            merged.append((runs[i][0], runs[i][1]))

    return merged
