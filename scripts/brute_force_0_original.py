import cv2
import numpy as np
import os
from pyzbar.pyzbar import decode
import zxingcpp

def scan_image(img):
    decoded_pyzbar = decode(img)
    for obj in decoded_pyzbar:
        return obj.data.decode('utf-8')
    try:
        decoded_zxing = zxingcpp.read_barcodes(img)
        for obj in decoded_zxing:
            return obj.text
    except Exception:
        pass
    return None

def brute_force_decode():
    img_path = "option1_results_ss/0_original.png"
    img_gray = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
    if img_gray is None:
        print("Failed to load image.")
        return
        
    print("Starting brute force on 0_original.png...")
    
    # Optional hardcoded crop to isolate barcode perfectly
    # 0_original.png is 535x317. The barcode is roughly from x=50 to 450, y=30 to 220.
    # We will try both the whole image and a centered crop.
    h, w = img_gray.shape
    crop_gray = img_gray[30:230, 20:480]
    
    images_to_try = [
        ("Full", img_gray),
        ("Crop", crop_gray)
    ]
    
    scales = [(1, 1), (2, 1), (4, 1), (2, 2), (4, 4)]
    
    # 1D averaging signals
    signals = []
    signals.append(np.mean(crop_gray, axis=0)) # Average all rows
    signals.append(crop_gray[crop_gray.shape[0]//2, :].astype(np.float32)) # Just center row
    
    success = False
    
    # 1. Bruteforce 1D Thresholding exactly
    print("-> Trying 1D signal peak analysis...")
    for sig_idx, signal in enumerate(signals):
        # normalize
        signal = cv2.normalize(signal, None, 0, 255, cv2.NORM_MINMAX).flatten()
        for block_size in range(3, 51, 2):
            for C in range(-20, 20, 2):
                stretched = np.tile(signal, (100, 1)).astype(np.uint8)
                binarized = cv2.adaptiveThreshold(stretched, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                                                  cv2.THRESH_BINARY, block_size, C)
                # scan
                padded = cv2.copyMakeBorder(binarized, 20, 20, 40, 40, cv2.BORDER_CONSTANT, value=255)
                res = scan_image(padded)
                if res:
                    print(f"[SUCCESS] 1D Signal {sig_idx} adaptive_thresh(block={block_size}, C={C}) -> {res}")
                    cv2.imwrite("0_original_SUCCESS.png", padded)
                    return
                # inverted
                inv = cv2.bitwise_not(padded)
                res = scan_image(inv)
                if res:
                    print(f"[SUCCESS] 1D Signal {sig_idx} INVERTED adaptive_thresh(block={block_size}, C={C}) -> {res}")
                    cv2.imwrite("0_original_SUCCESS.png", inv)
                    return

    # 2. Bruteforce Morphology on 2D image
    print("-> Trying 2D Morphology bruteforce...")
    for name, base_img in images_to_try:
        for sx, sy in scales:
            resized = cv2.resize(base_img, (0,0), fx=sx, fy=sy, interpolation=cv2.INTER_CUBIC)
            
            # Try different thresholds
            for thresh_val in range(60, 200, 20):
                _, binary = cv2.threshold(resized, thresh_val, 255, cv2.THRESH_BINARY)
                _, binary_inv = cv2.threshold(resized, thresh_val, 255, cv2.THRESH_BINARY_INV)
                
                binaries = [binary, binary_inv]
                
                for b_img in binaries:
                    # kernels
                    for kw in range(1, 7, 2):
                        for kh in range(1, 7, 2):
                            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kw, kh))
                            
                            # Erode
                            eroded = cv2.erode(b_img, kernel, iterations=1)
                            res = scan_image(cv2.copyMakeBorder(eroded, 20, 20, 40, 40, cv2.BORDER_CONSTANT, value=255))
                            if res:
                                print(f"[SUCCESS] {name} Scale({sx},{sy}) Thresh({thresh_val}) Erode({kw},{kh}) -> {res}")
                                return
                            
                            # Dilate
                            dilated = cv2.dilate(b_img, kernel, iterations=1)
                            res = scan_image(cv2.copyMakeBorder(dilated, 20, 20, 40, 40, cv2.BORDER_CONSTANT, value=255))
                            if res:
                                print(f"[SUCCESS] {name} Scale({sx},{sy}) Thresh({thresh_val}) Dilate({kw},{kh}) -> {res}")
                                return
                                
                            # Open
                            opened = cv2.morphologyEx(b_img, cv2.MORPH_OPEN, kernel)
                            res = scan_image(cv2.copyMakeBorder(opened, 20, 20, 40, 40, cv2.BORDER_CONSTANT, value=255))
                            if res:
                                print(f"[SUCCESS] {name} Scale({sx},{sy}) Thresh({thresh_val}) Open({kw},{kh}) -> {res}")
                                return
                                
                            # Close
                            closed = cv2.morphologyEx(b_img, cv2.MORPH_CLOSE, kernel)
                            res = scan_image(cv2.copyMakeBorder(closed, 20, 20, 40, 40, cv2.BORDER_CONSTANT, value=255))
                            if res:
                                print(f"[SUCCESS] {name} Scale({sx},{sy}) Thresh({thresh_val}) Close({kw},{kh}) -> {res}")
                                return

    print("[FAILED] Brute force exhausted. 0_original.png could not be decoded.")

if __name__ == "__main__":
    brute_force_decode()
