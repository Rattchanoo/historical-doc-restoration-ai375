"""Create the gamma correction and sharpening images used by the evaluation scripts."""
from pathlib import Path
import cv2
from data_loader import load_pairs
from part2_restoration import (
    estimate_background, correct_illumination, gamma_correction, sharpen_image)

OUT = Path(__file__).resolve().parent / "outputs"


def main():
    image = {n: i for n, i, _ in load_pairs()}["2009_H01"]
    corrected = correct_illumination(image, estimate_background(image, 101))
    (OUT / "gamma_correction").mkdir(parents=True, exist_ok=True)
    (OUT / "sharpening").mkdir(parents=True, exist_ok=True)
    for g in (0.8, 1.0, 1.2, 1.5):
        cv2.imwrite(str(OUT / "gamma_correction" / f"2009_H01_gamma_{g}.png"),
                    gamma_correction(corrected, g))
    base = gamma_correction(corrected, 0.8)
    for a in (0.5, 1.0, 1.5):
        cv2.imwrite(str(OUT / "sharpening" / f"2009_H01_sharpen_{a}.png"),
                    sharpen_image(base, amount=a))
    print("Saved gamma and sharpening images in", OUT)


if __name__ == "__main__":
    main()
