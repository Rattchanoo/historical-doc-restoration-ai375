"""Phase 1 demo:  python demo.py  [path/to/image]"""
import sys
from pathlib import Path
import cv2
import matplotlib.pyplot as plt
from data_loader import read_gray
from preprocessing import denoise
from part2_restoration import estimate_background, correct_illumination

ROOT = Path(__file__).resolve().parent


def otsu(img):
    return cv2.threshold(img, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)[1]


def main():
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data/images/2011_H06.png"
    gray = read_gray(path)
    filtered = denoise(gray, "median", 3)
    background = estimate_background(filtered, 101)
    corrected = correct_illumination(filtered, background)
    stages = [("Grayscale", gray), ("Median 3x3", filtered),
              ("Estimated background", background), ("Corrected", corrected),
              ("Otsu without correction", otsu(gray)), ("Median + correction + Otsu", otsu(corrected))]
    fig, axes = plt.subplots(3, 2, figsize=(12, 8))
    for ax, (title, img) in zip(axes.flat, stages):
        ax.imshow(img, cmap="gray", vmin=0, vmax=255)
        ax.set_title(title)
        ax.axis("off")
    fig.tight_layout()
    out = ROOT / "outputs" / "demo"
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{path.stem}_demo.png", dpi=120)
    plt.show()


if __name__ == "__main__":
    main()
