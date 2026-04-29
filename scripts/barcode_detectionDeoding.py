## This scripts crops the barcode and apply AI-based techniques to enhance the image


import cv2
import os
import sys
import numpy as np
from huggingface_hub import hf_hub_download
from ultralytics import YOLO

sys.path.append(os.path.dirname(__file__))
from overall_testing import (
    scan_image,
    pipeline_cv_enhancement,
    pipeline_1d_averaging,
    pipeline_ai_edsr
)

def try_decode_pipeline(img, name):
    """Pad and scan, then inverted scan."""
    padded = cv2.copyMakeBorder(img, 20, 20, 40, 40, cv2.BORDER_CONSTANT, value=255)
    results = scan_image(padded)
    if not results:
        inverted = cv2.bitwise_not(padded)
        results = scan_image(inverted)
    if results:
        return results[0][2] # return the decoded data
    return None

def process_single_crop(crop_img, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    cv2.imwrite(os.path.join(out_dir, "0_original_crop.png"), crop_img)
    
    # 1. Try raw crop
    gray = cv2.cvtColor(crop_img, cv2.COLOR_BGR2GRAY)
    res = try_decode_pipeline(gray, "Raw")
    if res: return res
    
    # 2. Try CV Enhancement
    cv_enh = pipeline_cv_enhancement(gray)
    cv2.imwrite(os.path.join(out_dir, "1_cv_enhancement.png"), cv_enh)
    res = try_decode_pipeline(cv_enh, "CV_Enhancement")
    if res: return res
    
    # 3. Try 1D Averaging (Gray and Binary)
    avg_gray, avg_bin = pipeline_1d_averaging(gray)
    cv2.imwrite(os.path.join(out_dir, "2_1d_averaging_gray.png"), avg_gray)
    cv2.imwrite(os.path.join(out_dir, "3_1d_averaging_bin.png"), avg_bin)
    
    res = try_decode_pipeline(avg_gray, "1D_Avg_Gray")
    if res: return res
    res = try_decode_pipeline(avg_bin, "1D_Avg_Bin")
    if res: return res
    
    # 4. Try AI EDSR
    ai_gray = pipeline_ai_edsr(gray)
    if ai_gray is not None:
        cv2.imwrite(os.path.join(out_dir, "4_ai_edsr.png"), ai_gray)
        res = try_decode_pipeline(ai_gray, "AI_EDSR")
        if res: return res
        
        # 5. AI + 1D Averaging
        ai_avg_gray, ai_avg_bin = pipeline_1d_averaging(ai_gray)
        cv2.imwrite(os.path.join(out_dir, "5_ai_edsr_1d_gray.png"), ai_avg_gray)
        cv2.imwrite(os.path.join(out_dir, "6_ai_edsr_1d_bin.png"), ai_avg_bin)
        
        res = try_decode_pipeline(ai_avg_gray, "AI_EDSR_1D_Gray")
        if res: return res
        res = try_decode_pipeline(ai_avg_bin, "AI_EDSR_1D_Bin")
        if res: return res

    return None

def main():
    input_path = "rawData/testing2.jpg"
    output_folder = "complete_image_decode"
    os.makedirs(output_folder, exist_ok=True)
    
    print("[1] Downloading/Loading YOLO Barcode Model...")
    model_path = hf_hub_download('Piero2411/YOLOV8s-Barcode-Detection', 'YOLOV8s_Barcode_Detection.pt')
    model = YOLO(model_path)
    
    print(f"[2] Loading Image {input_path}...")
    img = cv2.imread(input_path)
    if img is None:
        print("Failed to load image.")
        return
        
    print("[3] Running YOLO Inference...")
    results = model(img, imgsz=1280, conf=0.1)
    
    boxes = results[0].boxes
    print(f"Found {len(boxes)} barcodes.")
    
    output_img = img.copy()
    txt_report = []
    
    for i, box in enumerate(boxes):
        x1, y1, x2, y2 = map(int, box.xyxy.cpu().numpy()[0])
        conf = float(box.conf.cpu().numpy()[0])
        
        # Add a tiny padding to the crop
        pad = 5
        cx1 = max(0, x1 - pad)
        cy1 = max(0, y1 - pad)
        cx2 = min(img.shape[1], x2 + pad)
        cy2 = min(img.shape[0], y2 + pad)
        
        crop_img = img[cy1:cy2, cx1:cx2]
        
        print(f"\n--- Processing Barcode {i+1}/{len(boxes)} (Conf: {conf:.2f}) ---")
        crop_dir = os.path.join(output_folder, f"crop_{i+1}")
        
        decoded_data = process_single_crop(crop_img, crop_dir)
        
        # Draw on image
        color = (0, 255, 0) if decoded_data else (0, 0, 255)
        thickness = 3
        cv2.rectangle(output_img, (x1, y1), (x2, y2), color, thickness)
        
        if decoded_data:
            print(f"  -> SUCCESS: {decoded_data}")
            txt_report.append(f"Barcode {i+1} (Conf {conf:.2f}): SUCCESS -> {decoded_data}")
            
            # Put text above the box
            font = cv2.FONT_HERSHEY_SIMPLEX
            text_size = cv2.getTextSize(decoded_data, font, 1.0, 2)[0]
            text_x = x1
            text_y = max(0, y1 - 10)
            cv2.rectangle(output_img, (text_x, text_y - text_size[1] - 5), 
                          (text_x + text_size[0], text_y + 5), color, -1)
            cv2.putText(output_img, decoded_data, (text_x, text_y), 
                        font, 1.0, (0, 0, 0), 2, cv2.LINE_AA)
        else:
            print(f"  -> FAILED to decode")
            txt_report.append(f"Barcode {i+1} (Conf {conf:.2f}): FAILED")
            cv2.putText(output_img, "FAILED", (x1, max(0, y1 - 10)), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
                        
    # Save final results
    final_img_path = os.path.join(output_folder, "final_output.jpeg")
    cv2.imwrite(final_img_path, output_img)
    print(f"\n[4] Saved final annotated image to {final_img_path}")
    
    txt_path = os.path.join(output_folder, "report.txt")
    with open(txt_path, "w") as f:
        f.write("\n".join(txt_report))
    print(f"[5] Saved text report to {txt_path}")

if __name__ == "__main__":
    main()
