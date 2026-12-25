
import cv2
from pathlib import Path
from data_loader import load_pairs

# Output folder
OUT = Path(__file__).resolve().parent / "outputs" / "global_threshold"
OUT.mkdir(parents=True, exist_ok=True)

# Load dataset
pairs = load_pairs()

# Select the same five images
indices = [0, 25, 50, 75, 100]

for i in indices:
    name, image, gt = pairs[i]

    # Apply Global Threshold using Otsu
    _, result = cv2.threshold(
        image,
        0,
        255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    # Save original and thresholded images
    cv2.imwrite(str(OUT / f"{name}_original.png"), image)
    cv2.imwrite(str(OUT / f"{name}_otsu.png"), result)

    print(f"Saved: {name}")

print("\nGlobal Threshold results saved successfully!")
print("Output folder:", OUT)
