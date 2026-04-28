import cv2
import numpy as np
import os
import sys
import argparse
from pyzbar.pyzbar import decode, ZBarSymbol
try:
    import zxingcpp
except ImportError:
    zxingcpp = None

sys.path.append(os.path.dirname(__file__))
from barcode_crop_utils import crop_barcode_region

def scan_image(img):
    """Scan the image using pyzbar and zxingcpp."""
    results = []
    
    # 1. pyzbar
    decoded_pyzbar = decode(img)
    for obj in decoded_pyzbar:
        results.append(('pyzbar', obj.type, obj.data.decode('utf-8')))
        
    # 2. ZXing-C++
    if zxingcpp:
        try:
            decoded_zxing = zxingcpp.read_barcodes(img)
            for obj in decoded_zxing:
                results.append(('ZXing-C++', obj.format.name, obj.text))
        except Exception as e:
            pass
            
    return results

def exact_deskew(img_gray):
    """Find the exact angle of the barcode bars and rotate to make them perfectly vertical."""
    edges = cv2.Canny(img_gray, 50, 150, apertureSize=3)
    lines = cv2.HoughLinesP(edges, 1, np.pi/180, 100, minLineLength=50, maxLineGap=10)
    if lines is None:
        return img_gray
    angles = []
    for line in lines:
        x1, y1, x2, y2 = line[0]
        angles.append(np.degrees(np.arctan2(y2 - y1, x2 - x1)))
    
    median_angle = np.median(angles)
    
    # We want bars to be vertical (angle 90 or -90)
    # If the angle is near 0, the lines are horizontal, meaning bars are stacked vertically
    # If angle is near 90 or -90, lines are vertical, meaning bars are stacked horizontally
    
    if abs(median_angle) < 45:
        # Bars run horizontally, rotate 90 degrees to make them vertical
        rotation_angle = median_angle - 90
    else:
        # Bars run vertically, rotate to 90
        if median_angle > 0:
            rotation_angle = median_angle - 90
        else:
            rotation_angle = median_angle + 90
            
    if abs(rotation_angle) > 0.1:
        h, w = img_gray.shape
        center = (w // 2, h // 2)
        M = cv2.getRotationMatrix2D(center, rotation_angle, 1.0)
        deskewed = cv2.warpAffine(img_gray, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        return deskewed
    return img_gray

def pipeline_1d_averaging(cropped):
    """
    Since 1D barcodes have vertical bars, averaging the pixels along the Y-axis
    dramatically reduces noise and restores the structural signal.
    """
    h, w = cropped.shape
    
    # 1. Exact deskew
    deskewed = exact_deskew(cropped)
    
    # 2. Average along Y axis
    signal = np.mean(deskewed, axis=0)
    
    # Normalize signal to 0-255
    signal = cv2.normalize(signal, None, 0, 255, cv2.NORM_MINMAX)
    signal = signal.flatten().astype(np.uint8)
    
    # 3. Stretch back to 2D
    stretched = np.tile(signal, (h, 1))
    
    # 4. Adaptive thresholding
    binarized = cv2.adaptiveThreshold(stretched, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                                      cv2.THRESH_BINARY, 21, 5)
    return stretched, binarized

def pipeline_cv_enhancement(cropped):
    """Classic CV enhancement (CLAHE + Unsharp Mask)."""
    # CLAHE
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    cl = clahe.apply(cropped)
    
    # Unsharp Mask
    blurred = cv2.GaussianBlur(cl, (0, 0), 3.0)
    sharpened = cv2.addWeighted(cl, 2.0, blurred, -1.0, 0)
    
    return sharpened

def pipeline_ai_edsr(cropped):
    """AI Upscaling using EDSR from previous steps."""
    model_path = os.path.join(os.path.dirname(__file__), '../ai_results_5/original/opencv/models/EDSR_x4.pb')
    if not os.path.exists(model_path):
        return None
        
    sr = cv2.dnn_superres.DnnSuperResImpl_create()
    sr.readModel(model_path)
    sr.setModel("edsr", 4)
    
    # OpenCV DNN SR needs BGR
    bgr = cv2.cvtColor(cropped, cv2.COLOR_GRAY2BGR)
    upscaled = sr.upsample(bgr)
    gray_up = cv2.cvtColor(upscaled, cv2.COLOR_BGR2GRAY)
    
    # Mild sharpen
    blurred = cv2.GaussianBlur(gray_up, (0, 0), 2.0)
    sharpened = cv2.addWeighted(gray_up, 1.5, blurred, -0.5, 0)
    return sharpened

def run_all_tests(input_path, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    
    img_gray = cv2.imread(input_path, cv2.IMREAD_GRAYSCALE)
    if img_gray is None:
        print(f"Failed to load {input_path}")
        return
        
        
    # Crop
    print("[PREP] Cropping barcode region...")
    cropped, _ = crop_barcode_region(img_gray)
    cv2.imwrite(os.path.join(output_dir, "0_cropped.png"), cropped)
    
    pipelines = {
        "1_CV_Enhancement": pipeline_cv_enhancement(cropped),
        "2_1D_Averaging_Gray": pipeline_1d_averaging(cropped)[0],
        "3_1D_Averaging_Binary": pipeline_1d_averaging(cropped)[1],
    }
    
    ai_result = pipeline_ai_edsr(cropped)
    if ai_result is not None:
        pipelines["4_AI_EDSR_Upscaled"] = ai_result
        
        # Combine AI and 1D Averaging!
        ai_1d_gray, ai_1d_bin = pipeline_1d_averaging(ai_result)
        pipelines["5_AI_EDSR_1D_Gray"] = ai_1d_gray
        pipelines["6_AI_EDSR_1D_Binary"] = ai_1d_bin
        
    success = False
    
    for name, img_variant in pipelines.items():
        if img_variant is None: continue
        
        out_path = os.path.join(output_dir, f"{name}.png")
        cv2.imwrite(out_path, img_variant)
        
        # Pad the image for readers
        padded = cv2.copyMakeBorder(img_variant, 20, 20, 40, 40, cv2.BORDER_CONSTANT, value=255)
        
        # Scan
        results = scan_image(padded)
        if not results:
            # Try inverted
            inverted = cv2.bitwise_not(padded)
            results = scan_image(inverted)
            
        if results:
            print(f"\n[SUCCESS] Pipeline '{name}' successfully decoded!")
            for engine, fmt, data in results:
                print(f"  -> {engine} | {fmt} | {data}")
            success = True
        else:
            print(f"[FAIL] Pipeline '{name}' could not be decoded.")
            
    if not success:
        print("\n[CONCLUSION] All pipelines failed. The barcode is severely degraded beyond 1D recovery.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('-i', '--input', required=True)
    parser.add_argument('-o', '--output', required=True)
    args = parser.parse_args()
    
    run_all_tests(args.input, args.output)
