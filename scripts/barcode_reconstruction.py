## Tried to construct a deblurring algorithm based on the paper entropic blind deblurring
## by Saad Jameel


import numpy as np
from scipy.optimize import minimize
from scipy.signal import fftconvolve
from pyzbar.pyzbar import decode
import cv2

# ==========================================
# Helper Functions for Convolution
# ==========================================
def conv2d(image, kernel):
    """Standard discrete convolution using fftconvolve."""
    return fftconvolve(image, kernel, mode='same')

def adjoint_conv2d(image, kernel):
    """
    The Hermitian adjoint of the discrete convolution operator is obtained 
    by convolving with the kernel reversed about its axes[cite: 319].
    """
    reversed_kernel = np.flip(kernel)
    return fftconvolve(image, reversed_kernel, mode='same')

# ==========================================
# 1. Image Estimation (Non-Blind Deblurring)
# ==========================================
def image_dual_objective(lam_flat, b, c, rho, alpha, shape):
    """
    Computes the negative of the dual objective (9) for minimization[cite: 168].
    """
    lam = lam_flat.reshape(shape)
    
    # C^T * lambda -> Adjoint convolution of lambda with kernel c
    CT_lam = adjoint_conv2d(lam, c)
    
    # Calculate objective: - <b, lambda> + (1/2*alpha)*||lambda||^2 + sum(log(1 - rho + rho * exp(C^T * lambda)))
    term1 = -np.sum(b * lam)
    term2 = (1.0 / (2.0 * alpha)) * np.sum(lam**2)
    
    # Stabilize the exp to prevent overflow
    exp_CT_lam = np.exp(np.clip(CT_lam, -50, 50)) 
    term3 = np.sum(np.log(1 - rho + rho * exp_CT_lam + 1e-12))
    
    return term1 + term2 + term3

def image_gradient_recovery(lam, c, rho):
    """
    Recovers the image x directly from the optimal lambda using equation (15)[cite: 224].
    """
    CT_lam = adjoint_conv2d(lam, c)
    exp_CT_lam = np.exp(np.clip(CT_lam, -50, 50))
    
    # Gradient of the log-sum-exp term yields the image expectation
    x_bar = (rho * exp_CT_lam) / (1 - rho + rho * exp_CT_lam + 1e-12)
    return x_bar

# ==========================================
# 2. Kernel Estimation
# ==========================================
def kernel_dual_objective(lam_flat, b, x, nu, beta, shape):
    """
    Computes the negative of the dual objective (16) for minimization[cite: 246].
    """
    lam = lam_flat.reshape(shape)
    
    # X^T * lambda -> Adjoint convolution of lambda with image x
    XT_lam = adjoint_conv2d(lam, x)
    
    term1 = -np.sum(b * lam)
    term2 = (1.0 / (2.0 * beta)) * np.sum(lam**2)
    
    # Log-sum-exp for the kernel prior
    exp_XT_lam = np.exp(np.clip(XT_lam, -50, 50))
    term3 = np.log(np.sum(nu * exp_XT_lam) + 1e-12)
    
    return term1 + term2 + term3

def kernel_gradient_recovery(lam, x, nu):
    """
    Recovers the kernel c directly from the optimal lambda using equation (17)[cite: 250].
    """
    XT_lam = adjoint_conv2d(lam, x)
    exp_XT_lam = np.exp(np.clip(XT_lam, -50, 50))
    
    # Gradient of the log-sum-exp yields the normalized kernel
    numerator = nu * exp_XT_lam
    c_bar = numerator / (np.sum(numerator) + 1e-12)
    return c_bar

# ==========================================
# 3. Main Algorithm: Entropic Blind Deblurring
# ==========================================
def entropic_blind_deblurring(b, rho, alpha=100000, beta=100000, max_inner_iters=5):
    """
    Implementation of Algorithm 1: Entropic Blind Deblurring.
    
    Parameters:
    - b: The observed blurred and upscaled image (2D numpy array).
    - rho: The prior probability matrix mu matching image dimensions.
    - alpha: Penalty parameter for image constraint[cite: 373].
    - beta: Penalty parameter for kernel constraint.
    - max_inner_iters: Number of alternating steps (default 5)[cite: 284].
    """
    shape = b.shape
    max_kernel_width = min(shape) // 2
    
    # Outer Loop: Iterate through fixed widths for the kernel estimate [cite: 273]
    for i in range(1, max_kernel_width):
        kernel_width = 2 * i + 1
        print(f"Testing kernel width: {kernel_width}")
        
        # Initialize image guess based on prior (rho) [cite: 275]
        x_bar = np.copy(rho)
        
        # Initialize kernel prior (nu) [cite: 254]
        nu = np.zeros(shape)
        center_y, center_x = shape[0]//2, shape[1]//2
        half_w = kernel_width // 2
        nu[center_y-half_w : center_y+half_w+1, center_x-half_w : center_x+half_w+1] = 1.0 / (kernel_width**2)
        
        # Inner Loop: Alternating minimization [cite: 274]
        for j in range(max_inner_iters):
            
            # --- Step A: Kernel Estimation ---
            # Solve (16) to find optimal lambda for kernel [cite: 276]
            lam_k_init = np.zeros(shape).flatten()
            res_k = minimize(kernel_dual_objective, lam_k_init, 
                             args=(b, x_bar, nu, beta, shape), 
                             method='L-BFGS-B') # 
            lam_k_opt = res_k.x.reshape(shape)
            
            # Recover kernel c via (17) [cite: 276]
            c_bar = kernel_gradient_recovery(lam_k_opt, x_bar, nu)
            
            # --- Step B: Image Estimation ---
            # Solve (9) to find optimal lambda for image [cite: 277]
            lam_x_init = np.zeros(shape).flatten()
            res_x = minimize(image_dual_objective, lam_x_init, 
                             args=(b, c_bar, rho, alpha, shape), 
                             method='L-BFGS-B') # 
            lam_x_opt = res_x.x.reshape(shape)
            
            # Recover image x via (15) [cite: 277]
            x_bar = image_gradient_recovery(lam_x_opt, c_bar, rho)
            
            # --- Step C: Thresholding and Reading ---
            # Thresholding step to guarantee segments are 0 or 1 [cite: 238]
            x_thresholded = np.round(x_bar).astype(np.uint8) * 255
            
            # Verify readability via Zbar [cite: 279, 328]
            decoded = decode(x_thresholded)
            if decoded:
                print(f"Barcode successfully read! Data: {decoded[0].data.decode('utf-8')}")
                return x_thresholded, c_bar
                
    print("Algorithm terminated unsuccessfully. Barcode could not be read.")
    return None, None

# ==========================================
# 4. Example Usage Setup
# ==========================================
if __name__ == "__main__":
    # 1. Load your image in grayscale mode (0)
    # CHANGE THIS to the actual file name/path of your image!
    image_path = "rawData/testing2.jpg" 
    
    img = cv2.imread(image_path, 0)
    
    if img is None:
        print(f"Error: Could not load image at {image_path}. Check the spelling/path!")
    else:
        # 2. Normalize the image so pixel values are between 0.0 and 1.0
        img_normalized = img.astype(np.float64) / 255.0
        
        # 3. Invert the image (so the white background becomes 0) 
        blurred_image = 1.0 - img_normalized
        
        # Get the dimensions of your loaded image
        h, w = blurred_image.shape
        
        # 4. Create the symbolic prior (rho)
        # WARNING: The paper's success relies heavily on setting the known 
        # patterns (like the 3 big squares on a QR code) to 1 (white) or 0 (black). 
        # For testing, we are setting it all to 0.5 (unknown), but you will need 
        # to build a proper mask for perfect results.
        rho_prior = np.full((h, w), 0.5)
        
        # 5. Run the deblurring algorithm
        print(f"Processing image of size {h}x{w}...")
        
        # We use alpha=1000000 as suggested by the authors for QR codes [cite: 404]
        final_image, final_kernel = entropic_blind_deblurring(blurred_image, rho_prior, alpha=1000000)
        
        # 6. Save the result so you can look at it
        if final_image is not None:
            # We invert it back to normal colors for saving
            display_image = 255 - final_image 
            cv2.imwrite("deblurred_result.png", display_image)
            print("Successfully saved the cleaned image to 'deblurred_result.png'!")