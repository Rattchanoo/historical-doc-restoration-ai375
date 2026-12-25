
import cv2
import numpy as np
import csv
from pathlib import Path
from data_loader import load_pairs

# Load dataset
pairs = load_pairs()
indices = [0, 25, 50, 75, 100]

output_dir = Path("outputs/global_threshold")
csv_path = output_dir / "baseline_metrics.csv"

rows = []

for i in indices:
    name, image, gt = pairs[i]

    # Global Threshold using Otsu
    _, result = cv2.threshold(
        image, 0, 255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    # PSNR
    mse = np.mean(
        (result.astype(float) - gt.astype(float)) ** 2
    )

    psnr = (
        10 * np.log10(255**2 / mse)
        if mse > 0 else float("inf")
    )

    # F-measure
    pred = result < 128
    true = gt < 128

    f1 = (
        200 * np.sum(pred & true) /
        max(pred.sum() + true.sum(), 1)
    )

    rows.append({
        "Image": name,
        "PSNR": round(psnr, 2),
        "F-measure": round(f1, 2)
    })

# Save CSV
with open(csv_path, "w", newline="") as file:
    writer = csv.DictWriter(
        file,
        fieldnames=["Image", "PSNR", "F-measure"]
    )
    writer.writeheader()
    writer.writerows(rows)

print("\nGlobal Threshold Baseline Results")
for row in rows:
    print(row)

print("\nAverage PSNR:",
      round(np.mean([r["PSNR"] for r in rows]), 2))

print("Average F-measure:",
      round(np.mean([r["F-measure"] for r in rows]), 2))

print("\nResults saved to:", csv_path)
