
from pathlib import Path
import cv2
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

# Ground Truth image
gt_path = Path("data/gt/2009_H01.png")

# Gamma correction results
gamma_dir = Path("outputs/gamma_correction")

gamma_values = [0.8, 1.0, 1.2, 1.5]

# Load Ground Truth
ground_truth = cv2.imread(str(gt_path), cv2.IMREAD_GRAYSCALE)

if ground_truth is None:
    raise FileNotFoundError(f"Cannot read: {gt_path}")

print("\nGamma Correction Evaluation")
print("-" * 55)

for gamma in gamma_values:

    image_path = gamma_dir / f"2009_H01_gamma_{gamma}.png"

    restored = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)

    if restored is not None:
        # Binarize first: the ground truth is black and white
        restored = cv2.threshold(
            restored, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU
        )[1]

    if restored is None:
        raise FileNotFoundError(f"Cannot read: {image_path}")

    if restored.shape != ground_truth.shape:
        raise ValueError(f"Image size mismatch for Gamma {gamma}")

    # Calculate PSNR and SSIM
    psnr = peak_signal_noise_ratio(
        ground_truth, restored, data_range=255
    )

    ssim = structural_similarity(
        ground_truth, restored, data_range=255
    )

    print(f"Gamma: {gamma}")
    print(f"PSNR: {psnr:.4f} dB")
    print(f"SSIM: {ssim:.4f}")
    print("-" * 55)
