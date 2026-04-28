"""
opencv_refinement.py — Barcode image super-resolution using OpenCV DNN models (EDSR / FSRCNN).

These are lightweight CNN-based super-resolution models that preserve sharp lines
very well. EDSR offers better quality while FSRCNN is much faster.

The models are automatically downloaded on first run.

Usage:
  python scripts/opencv_refinement.py -i <input_image> -o <output_dir> [--scale 4] [--model both]
"""

import cv2
import numpy as np
import os
import sys
import argparse
import urllib.request

# Add scripts directory to path for shared utilities
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from barcode_crop_utils import crop_barcode_region


# ============================================================
# Model Download URLs
# ============================================================
MODEL_URLS = {
    "edsr": {
        2: "https://raw.githubusercontent.com/Saafke/EDSR_Tensorflow/master/models/EDSR_x2.pb",
        3: "https://raw.githubusercontent.com/Saafke/EDSR_Tensorflow/master/models/EDSR_x3.pb",
        4: "https://raw.githubusercontent.com/Saafke/EDSR_Tensorflow/master/models/EDSR_x4.pb",
    },
    "fsrcnn": {
        2: "https://raw.githubusercontent.com/Saafke/FSRCNN_Tensorflow/master/models/FSRCNN_x2.pb",
        3: "https://raw.githubusercontent.com/Saafke/FSRCNN_Tensorflow/master/models/FSRCNN_x3.pb",
        4: "https://raw.githubusercontent.com/Saafke/FSRCNN_Tensorflow/master/models/FSRCNN_x4.pb",
    },
}


def download_model(model_name, scale, models_dir="models"):
    """Download the model file if not already present."""
    if not os.path.exists(models_dir):
        os.makedirs(models_dir)

    filename = f"{model_name.upper()}_x{scale}.pb"
    filepath = os.path.join(models_dir, filename)

    if os.path.exists(filepath):
        return filepath

    url = MODEL_URLS.get(model_name, {}).get(scale)
    if url is None:
        raise ValueError(f"No model URL for {model_name} at scale {scale}x")

    print(f"  Downloading {filename}...")
    urllib.request.urlretrieve(url, filepath)
    print(f"  Saved to: {filepath}")
    return filepath

def upscale_dnn(img_bgr, model_name, scale, models_dir="models"):
    """
    Upscale using OpenCV DNN Super Resolution (EDSR or FSRCNN).
    """
    model_path = download_model(model_name, scale, models_dir)

    sr = cv2.dnn_superres.DnnSuperResImpl_create()
    sr.readModel(model_path)
    sr.setModel(model_name, scale)

    # OpenCV DNN super-res expects BGR input
    result = sr.upsample(img_bgr)
    return result


def post_process(img_gray):
    """Post-process: apply mild sharpening to enhance edges for the reader."""
    blurred = cv2.GaussianBlur(img_gray, (0, 0), 2.0)
    sharpened = cv2.addWeighted(img_gray, 1.5, blurred, -0.5, 0)
    return sharpened


def save_step(output_dir, basename, step_name, img):
    """Helper to save intermediate steps."""
    path = os.path.join(output_dir, f"{basename}_{step_name}.png")
    cv2.imwrite(path, img)
    return path


def refine_barcode(input_path, output_dir, scale=4, model="both"):
    """Main OpenCV DNN barcode refinement pipeline."""
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    models_dir = os.path.join(output_dir, "models")
    basename = os.path.splitext(os.path.basename(input_path))[0]

    print(f"=== OpenCV DNN Super-Resolution Barcode Refinement ===")
    print(f"  Input : {input_path}")
    print(f"  Scale : {scale}x")
    print(f"  Model : {model}")
    print()

    # Load
    img_bgr = cv2.imread(input_path, cv2.IMREAD_COLOR)
    if img_bgr is None:
        print(f"Error: Could not load image at '{input_path}'.")
        return
    img_gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    print(f"[Step 1] Loaded image: {img_bgr.shape[1]}x{img_bgr.shape[0]}")

    # Crop barcode region (exclude text & arrow)
    print("[Step 2] Cropping barcode region (excluding text & arrow)...")
    cropped_gray, bbox = crop_barcode_region(img_gray)
    x1, y1, x2, y2 = bbox
    cropped_bgr = img_bgr[y1:y2, x1:x2]
    save_step(output_dir, basename, "1_cropped", cropped_gray)
    print(f"  Cropped: {cropped_bgr.shape[1]}x{cropped_bgr.shape[0]}")

    # Determine which models to run
    models_to_run = []
    if model in ("edsr", "both"):
        models_to_run.append("edsr")
    if model in ("fsrcnn", "both"):
        models_to_run.append("fsrcnn")

    for model_name in models_to_run:
        print(f"\n{'='*50}")
        print(f"  Processing with: {model_name.upper()}")
        print(f"{'='*50}")

        # Upscale
        print(f"[Step 3] Upscaling {scale}x with {model_name.upper()}...")
        try:
            upscaled_bgr = upscale_dnn(cropped_bgr, model_name, scale, models_dir)
            upscaled_gray = cv2.cvtColor(upscaled_bgr, cv2.COLOR_BGR2GRAY)
            save_step(output_dir, basename, f"2_{model_name}_upscaled", upscaled_gray)
            print(f"  Result: {upscaled_bgr.shape[1]}x{upscaled_bgr.shape[0]}")
        except Exception as e:
            print(f"  [!] {model_name.upper()} failed: {e}")
            continue

        # Post-process
        print("[Step 4] Post-processing (binarize & cleanup)...")
        cleaned = post_process(upscaled_gray)
        save_step(output_dir, basename, f"3_{model_name}_cleaned", cleaned)

        # Save final
        final_path = os.path.join(output_dir, f"{basename}_FINAL_{model_name}.png")
        cv2.imwrite(final_path, cleaned)
        print(f"\n  ✓ Final result saved: {final_path}")

    print(f"\n=== Pipeline Complete ===")
    print(f"  All outputs saved to: {output_dir}/\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Refine barcode images using OpenCV EDSR/FSRCNN super-resolution."
    )
    parser.add_argument("-i", "--input", required=True, help="Path to the input barcode image.")
    parser.add_argument("-o", "--output", required=True, help="Path to the output directory.")
    parser.add_argument("--scale", type=int, default=4, choices=[2, 3, 4],
                        help="Upscaling factor (default: 4).")
    parser.add_argument("--model", choices=["edsr", "fsrcnn", "both"], default="both",
                        help="Which model to use (default: both).")

    args = parser.parse_args()
    refine_barcode(args.input, args.output, args.scale, args.model)
