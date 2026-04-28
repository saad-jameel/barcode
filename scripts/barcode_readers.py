import cv2
import numpy as np
import os
import argparse
try:
    from pyzbar import pyzbar
except ImportError:
    pyzbar = None
import zxingcpp

def _prepare_variants(img):
    """
    Prepare multiple image variants for robust detection:
    - Original
    - Inverted (for white-on-black barcodes)
    - Padded (adds quiet zone borders required by barcode specs)
    - Padded + Inverted
    Returns list of (label, image) tuples.
    """
    img_inv = cv2.bitwise_not(img)
    pad = max(50, max(img.shape[:2]) // 4)

    padded = cv2.copyMakeBorder(img, pad, pad, pad, pad,
                                cv2.BORDER_CONSTANT, value=(255, 255, 255))
    padded_inv = cv2.copyMakeBorder(img_inv, pad, pad, pad, pad,
                                    cv2.BORDER_CONSTANT, value=(255, 255, 255))

    return [
        ("original", img),
        ("inverted", img_inv),
        ("padded", padded),
        ("padded+inverted", padded_inv),
    ]


def test_all_readers(img_path, output_dir):
    # 1. Create the output directory if it doesn't exist
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    # 2. Load the image
    img = cv2.imread(img_path)
    if img is None:
        print(f"Error: Could not load image at '{img_path}'. Check the file path.")
        return

    # 2b. Prepare all image variants for robust detection
    variants = _prepare_variants(img)

    # 3. Setup a log file to save the output text
    log_file_path = os.path.join(output_dir, "scan_results.txt")
    
    # Helper function to print to terminal AND write to the text file simultaneously
    def log_result(message):
        print(message)
        with open(log_file_path, "a") as f:
            f.write(message + "\n")

    # Clear previous log file if it exists
    if os.path.exists(log_file_path):
        os.remove(log_file_path)

    log_result(f"--- Barcode Scanning Report for: {os.path.basename(img_path)} ---")

    # --- 1. pyzbar ---
    log_result("\n[Model 1] pyzbar:")
    if pyzbar is not None:
        decoded = None
        source = ""
        for label, variant in variants:
            decoded = pyzbar.decode(variant)
            if decoded:
                source = label
                break
        if decoded:
            if source != "original":
                log_result(f"  (detected on {source} image)")
            for d in decoded:
                log_result(f"  -> Success | Format: {d.type} | Data: {d.data.decode('utf-8')}")
        else:
            log_result("  -> Failed  | pyzbar could not read the barcode.")
    else:
        log_result("  -> Failed  | pyzbar is not available (libzbar missing).")

    # --- 2. ZXing-C++ ---
    log_result("\n[Model 2] ZXing-C++:")
    zx_results = None
    source = ""
    for label, variant in variants:
        zx_results = zxingcpp.read_barcodes(variant)
        if zx_results:
            source = label
            break
    if zx_results:
        if source != "original":
            log_result(f"  (detected on {source} image)")
        for r in zx_results:
            log_result(f"  -> Success | Format: {r.format} | Data: {r.text}")
    else:
        log_result("  -> Failed  | ZXing-C++ could not read the barcode.")

    # --- 3. OpenCV QR Detector (QR codes only) ---
    log_result("\n[Model 3] OpenCV QRCodeDetector (QR codes only):")
    qr_detector = cv2.QRCodeDetector()
    data = ""
    source = ""
    for label, variant in variants:
        data, pts, _ = qr_detector.detectAndDecode(variant)
        if data:
            source = label
            break
    if data:
        if source != "original":
            log_result(f"  (detected on {source} image)")
        log_result(f"  -> Success | Format: QR_CODE | Data: {data}")
    else:
        log_result("  -> Failed  | OpenCV QRCodeDetector could not read the barcode.")

    # --- 4. OpenCV Barcode Detector ---
    log_result("\n[Model 4] OpenCV BarcodeDetector:")
    try:
        bd = cv2.barcode.BarcodeDetector()
        found = False
        source = ""
        decoded_info = ()
        decoded_type = ()

        for label, variant in variants:
            ok, d_info, d_type, _ = bd.detectAndDecodeWithType(variant)
            if ok and any(d_info):
                found = True
                decoded_info = d_info
                decoded_type = d_type
                source = label
                break

        if found:
            if source != "original":
                log_result(f"  (detected on {source} image)")
            for info, dtype in zip(decoded_info, decoded_type):
                if info:
                    log_result(f"  -> Success | Format: {dtype} | Data: {info}")
                else:
                    log_result("  -> Failed  | OpenCV BarcodeDetector found geometry but couldn't decode data.")
        else:
            log_result("  -> Failed  | OpenCV BarcodeDetector could not read the barcode.")
    except AttributeError:
        log_result("  -> Error   | cv2.barcode module is not installed in this environment.")

    log_result("\n--- Scan Complete ---")
    print(f"\nReport saved successfully to: {log_file_path}")

if __name__ == "__main__":
    # Set up the command-line argument parser
    parser = argparse.ArgumentParser(description="Test multiple barcode reading models on an image.")
    parser.add_argument("-i", "--input", required=True, help="Path to the input image file.")
    parser.add_argument("-o", "--output", required=True, help="Path to the output folder.")
    
    args = parser.parse_args()
    
    # Execute the testing pipeline
    test_all_readers(args.input, args.output)