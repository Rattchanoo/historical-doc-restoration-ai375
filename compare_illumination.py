"""Otsu thresholding before and after illumination correction (PSNR, F-measure)."""
import csv
from pathlib import Path
import cv2
import numpy as np
from data_loader import load_pairs
from part2_restoration import estimate_background, correct_illumination

OUT = Path(__file__).resolve().parent / "outputs" / "global_threshold"
IMAGES = ["2009_H01", "2011_H06", "2013_H01", "2014_H10", "2017_H15"]
METHODS = {"Otsu only": None, "Correction 101 + Otsu": 101, "Correction 151 + Otsu": 151}


def otsu(img):
    return cv2.threshold(img, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)[1]


def scores(binary, gt):
    pred, true = binary < 128, gt < 128
    f = 200 * np.sum(pred & true) / max(pred.sum() + true.sum(), 1)
    psnr = 10 * np.log10(1 / max(np.mean(pred != true), 1e-12))
    return float(psnr), float(f)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    pairs = {name: (img, gt) for name, img, gt in load_pairs()}
    rows = []
    for name in IMAGES:
        img, gt = pairs[name]
        row = {"image": name}
        for method, size in METHODS.items():
            x = img if size is None else correct_illumination(img, estimate_background(img, size))
            row[f"{method} PSNR"], row[f"{method} F"] = scores(otsu(x), gt)
        rows.append(row)
    average = {"image": "Average"}
    for key in list(rows[0])[1:]:
        average[key] = float(np.mean([r[key] for r in rows]))
    rows.append(average)
    for r in rows:
        for key in list(r)[1:]:
            r[key] = f"{r[key]:.2f}"
        print(r)
    with open(OUT / "illumination_comparison.csv", "w", newline="") as fh:
        writer = csv.DictWriter(fh, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
