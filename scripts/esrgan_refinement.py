"""
esrgan_refinement.py — Barcode image super-resolution using Real-ESRGAN.

Real-ESRGAN produces cleaner edges than vanilla ESRGAN and works well
for restoring degraded barcode images. It uses a pre-trained deep neural
network to intelligently upscale while preserving sharp bar boundaries.

Usage:
  python scripts/esrgan_refinement.py -i <input_image> -o <output_dir> [--scale 4]
"""

import cv2
import numpy as np
import os
import sys
import argparse

# Add scripts directory to path for shared utilities
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from barcode_crop_utils import crop_barcode_region


def load_image(path):
    """Load image in both color and grayscale."""
    img_bgr = cv2.imread(path, cv2.IMREAD_COLOR)
    if img_bgr is None:
        raise FileNotFoundError(f"Could not load image at '{path}'.")
    img_gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    return img_bgr, img_gray


def upscale_realesrgan(img_bgr, scale=4):
    """
    Upscale using Real-ESRGAN model.
    Uses RealESRGAN_x4plus model for 4x upscaling.
    """
    from basicsr.archs.rrdbnet_arch import RRDBNet
    from realesrgan import RealESRGANer

    # Choose model based on scale
    if scale == 4:
        model = RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64,
                        num_block=23, num_grow_ch=32, scale=4)
        model_name = 'RealESRGAN_x4plus'
        netscale = 4
    elif scale == 2:
        model = RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64,
                        num_block=23, num_grow_ch=32, scale=2)
        model_name = 'RealESRGAN_x2plus'
        netscale = 2
    else:
        print(f"  [!] Real-ESRGAN supports 2x or 4x. Using 4x.")
        model = RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64,
                        num_block=23, num_grow_ch=32, scale=4)
        model_name = 'RealESRGAN_x4plus'
        netscale = 4

    # Model will be auto-downloaded to weights/
    model_path = os.path.join('weights', f'{model_name}.pth')

    upsampler = RealESRGANer(
        scale=netscale,
        model_path=model_path,
        model=model,
        tile=0,  # No tiling for small barcode images
        tile_pad=10,
        pre_pad=0,
        half=False,  # Use FP32 for accuracy
        gpu_id=0
    )

    output, _ = upsampler.enhance(img_bgr, outscale=scale)
    return output


def post_process(img_gray):
    """Post-process: apply mild sharpening to enhance edges for the reader."""
    # Unsharp mask for edge sharpening without destroying subpixel data
    blurred = cv2.GaussianBlur(img_gray, (0, 0), 2.0)
    sharpened = cv2.addWeighted(img_gray, 1.5, blurred, -0.5, 0)
    return sharpened


def save_step(output_dir, basename, step_name, img):
    """Helper to save intermediate steps."""
    path = os.path.join(output_dir, f"{basename}_{step_name}.png")
    cv2.imwrite(path, img)
    return path


def refine_barcode(input_path, output_dir, scale=4):
    """Main Real-ESRGAN barcode refinement pipeline."""
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    basename = os.path.splitext(os.path.basename(input_path))[0]

    print(f"=== Real-ESRGAN Barcode Refinement ===")
    print(f"  Input : {input_path}")
    print(f"  Scale : {scale}x")
    print()

    # Load
    img_bgr, img_gray = load_image(input_path)
    print(f"[Step 1] Loaded image: {img_bgr.shape[1]}x{img_bgr.shape[0]}")

    # Crop barcode region (exclude text & arrow)
    print("[Step 2] Cropping barcode region (excluding text & arrow)...")
    cropped_gray, bbox = crop_barcode_region(img_gray)
    x1, y1, x2, y2 = bbox
    cropped_bgr = img_bgr[y1:y2, x1:x2]
    save_step(output_dir, basename, "1_cropped", cropped_gray)
    print(f"  Cropped: {cropped_bgr.shape[1]}x{cropped_bgr.shape[0]}")

    # Real-ESRGAN upscale
    print(f"[Step 3] Upscaling with Real-ESRGAN ({scale}x)...")
    try:
        upscaled_bgr = upscale_realesrgan(cropped_bgr, scale)
        upscaled_gray = cv2.cvtColor(upscaled_bgr, cv2.COLOR_BGR2GRAY)
        save_step(output_dir, basename, "2_esrgan_upscaled", upscaled_gray)
        print(f"  Result: {upscaled_bgr.shape[1]}x{upscaled_bgr.shape[0]}")
    except Exception as e:
        print(f"  [!] Real-ESRGAN failed: {e}")
        print("  Falling back to Lanczos interpolation...")
        from PIL import Image
        pil_img = Image.fromarray(cropped_gray)
        new_size = (pil_img.width * scale, pil_img.height * scale)
        upscaled_pil = pil_img.resize(new_size, Image.LANCZOS)
        upscaled_gray = np.array(upscaled_pil)
        save_step(output_dir, basename, "2_lanczos_fallback", upscaled_gray)

    # Post-process
    print("[Step 4] Post-processing (binarize & cleanup)...")
    cleaned = post_process(upscaled_gray)
    save_step(output_dir, basename, "3_cleaned", cleaned)

    # Save final
    final_path = os.path.join(output_dir, f"{basename}_FINAL_esrgan.png")
    cv2.imwrite(final_path, cleaned)
    print(f"\n  ✓ Final result saved: {final_path}")
    print(f"=== Pipeline Complete ===\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Refine barcode images using Real-ESRGAN super-resolution."
    )
    parser.add_argument("-i", "--input", required=True, help="Path to the input barcode image.")
    parser.add_argument("-o", "--output", required=True, help="Path to the output directory.")
    parser.add_argument("--scale", type=int, default=4, choices=[2, 4],
                        help="Upscaling factor (default: 4). Real-ESRGAN supports 2x or 4x.")

    args = parser.parse_args()
    refine_barcode(args.input, args.output, args.scale)
