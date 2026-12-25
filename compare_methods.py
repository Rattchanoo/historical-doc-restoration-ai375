
import cv2
from pathlib import Path

ROOT = Path(__file__).resolve().parent

otsu_folder = ROOT / "outputs" / "global_threshold"
adaptive_folder = ROOT / "outputs" / "adaptive_restoration"
output_folder = ROOT / "outputs" / "method_comparison"

output_folder.mkdir(parents=True, exist_ok=True)

names = [
    "2009_H01",
    "2011_H06",
    "2013_H01",
    "2014_H10",
    "2017_H15"
]

for name in names:
    otsu = cv2.imread(str(otsu_folder / f"{name}_otsu.png"))
    adaptive = cv2.imread(
        str(adaptive_folder / f"{name}_restored.png")
    )

    if otsu is None or adaptive is None:
        print(f"Missing image: {name}")
        continue

    otsu = cv2.putText(
        otsu.copy(), "Global Threshold - Otsu",
        (20, 35), cv2.FONT_HERSHEY_SIMPLEX,
        0.8, (0, 0, 255), 2
    )

    adaptive = cv2.putText(
        adaptive.copy(), "Adaptive Restoration",
        (20, 35), cv2.FONT_HERSHEY_SIMPLEX,
        0.8, (0, 0, 255), 2
    )

    comparison = cv2.hconcat([otsu, adaptive])

    cv2.imwrite(
        str(output_folder / f"{name}_comparison.png"),
        comparison
    )

    print(f"Compared: {name}")

print("Comparison images saved successfully!")
