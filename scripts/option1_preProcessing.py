import cv2
import numpy as np
import os
import argparse

def test_barcode_filters(img_path, output_dir):
    # 1. Create the output directory if it doesn't exist
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    # 2. Read the image in grayscale
    img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)

    if img is None:
        print(f"Error: Could not load image at '{img_path}'. Check the file path.")
        return

    print(f"Successfully loaded '{img_path}'. Processing filters...")

    # Save original
    cv2.imwrite(os.path.join(output_dir, "0_original.png"), img)

    # Denoising
    denoised = cv2.fastNlMeansDenoising(img, h=10)
    cv2.imwrite(os.path.join(output_dir, "1_denoised.png"), denoised)
    print(" -> Saved: 1_denoised.png")

    # CLAHE ENHANCING
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(denoised)  # img
    cv2.imwrite(os.path.join(output_dir, "2_clahe_enhanced.png"), enhanced)
    print(" -> Saved: 2_clahe_enhanced.png")

    
    # Adaptive Thresholding
    thresh = cv2.adaptiveThreshold(enhanced, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2)
    cv2.imwrite(os.path.join(output_dir, "3_adaptive_threshold.png"), thresh)
    print(" -> Saved: 3_adaptive_threshold.png")

    # Filter 2: Morphological cleanup
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 1)) 
    cleaned = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)
    cv2.imwrite(os.path.join(output_dir, "4_morphological_cleanup.png"), cleaned)
    print(" -> Saved: 4_morphological_cleanup.png")

    # # Filter 3: Sharpening via Unsharp Mask
    # blurred = cv2.GaussianBlur(img, (0, 0), 3)
    # sharp = cv2.addWeighted(img, 1.5, blurred, -0.5, 0)
    # cv2.imwrite(os.path.join(output_dir, "3_sharpened.png"), sharp)
    # print(" -> Saved: 3_sharpened.png")

    
    

    print(f"\nSuccess! All filtered images saved to the '{output_dir}' directory.")

if __name__ == "__main__":
    # Set up the command-line argument parser
    parser = argparse.ArgumentParser(description="Apply CV preprocessing filters to a barcode image.")
    
    # Define the flags (-i for input, -o for output)
    parser.add_argument("-i", "--input", required=True, help="Path to the input image file.")
    parser.add_argument("-o", "--output", required=True, help="Path to the output folder.")
    
    # Parse the arguments from the command line
    args = parser.parse_args()
    
    # Run the main function with the provided arguments
    test_barcode_filters(args.input, args.output)