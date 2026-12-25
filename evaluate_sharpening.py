import cv2
from pathlib import Path
from skimage.metrics import (
    peak_signal_noise_ratio,
    structural_similarity
)

# Load Ground Truth
gt_path = Path("data/gt/2009_H01.png")
ground_truth = cv2.imread(str(gt_path), cv2.IMREAD_GRAYSCALE)

if ground_truth is None:
    raise FileNotFoundError(gt_path)

# Results to evaluate
results = {
    "Gamma 0.8": "outputs/gamma_correction/2009_H01_gamma_0.8.png",
    "Sharpen 0.5": "outputs/sharpening/2009_H01_sharpen_0.5.png",
    "Sharpen 1.0": "outputs/sharpening/2009_H01_sharpen_1.0.png",
    "Sharpen 1.5": "outputs/sharpening/2009_H01_sharpen_1.5.png"
}

print("\nSharpening Evaluation")
print("-" * 45)

for name, path in results.items():

    restored = cv2.imread(path, cv2.IMREAD_GRAYSCALE)

    if restored is not None:
        # Binarize first: the ground truth is black and white
        restored = cv2.threshold(
            restored, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU
        )[1]

    if restored is None:
        raise FileNotFoundError(path)

    if restored.shape != ground_truth.shape:
        raise ValueError(f"Image size mismatch: {name}")

    psnr = peak_signal_noise_ratio(
        ground_truth,
        restored,
        data_range=255
    )

    ssim = structural_similarity(
        ground_truth,
        restored,
        data_range=255
    )

    print(f"\n{name}")
    print(f"PSNR: {psnr:.4f} dB")
    print(f"SSIM: {ssim:.4f}")
    print("-" * 45)