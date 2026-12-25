
import cv2
from pathlib import Path

from data_loader import load_pairs
from part2_restoration import (
    estimate_background,
    correct_illumination
)

# Output folder
OUT = Path(__file__).resolve().parent / "outputs" / "illumination_correction"
OUT.mkdir(parents=True, exist_ok=True)

# Load dataset
pairs = load_pairs()

# Select five representative images
indices = [0, 25, 50, 75, 100]

for i in indices:
    name, image, gt = pairs[i]

    # Estimate background
    background = estimate_background(image, kernel_size=101)

    # Correct illumination
    corrected = correct_illumination(image, background)

    # Save results
    cv2.imwrite(str(OUT / f"{name}_original.png"), image)
    cv2.imwrite(str(OUT / f"{name}_background.png"), background)
    cv2.imwrite(str(OUT / f"{name}_corrected.png"), corrected)

    print(f"Processed: {name}")

print("\nIllumination Correction completed!")
print("Results saved in:", OUT)
