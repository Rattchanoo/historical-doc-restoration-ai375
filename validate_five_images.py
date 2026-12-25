
from pathlib import Path
import cv2
from data_loader import load_pairs
from part2_restoration import (
    estimate_background,
    correct_illumination,
    gamma_correction,
    sharpen_image
)

# Load dataset
pairs = load_pairs()

# Select 5 images from different positions in the dataset
selected_indices = [0, 25, 50, 75, 100]

output_dir = Path("outputs/validation_five_images")
output_dir.mkdir(parents=True, exist_ok=True)

for index in selected_indices:

    name, image, ground_truth = pairs[index]

    # 1. Background Estimation
    background = estimate_background(image, kernel_size=101)

    # 2. Illumination Correction
    corrected = correct_illumination(image, background)

    # 3. Gamma Correction
    gamma = gamma_correction(corrected, 0.8)

    # 4. Sharpening
    sharpened = sharpen_image(gamma, amount=0.5, sigma=1.0)

    # 5. Adaptive Thresholding
    final_result = cv2.adaptiveThreshold(
        sharpened,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        31,
        15
    )

    # Save original and final result
    cv2.imwrite(
        str(output_dir / f"{name}_original.png"),
        image
    )

    cv2.imwrite(
        str(output_dir / f"{name}_restored.png"),
        final_result
    )

    print(f"Processed successfully: {name}")

print("Five-image validation completed!")
