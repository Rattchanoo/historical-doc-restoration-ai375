"""Mean, median, Gaussian and adaptive noise filtering, comparison, and saving results.
Run:  python preprocessing.py"""
import csv
from pathlib import Path
import cv2
import numpy as np
from data_loader import load_pairs, load_arabic
import matplotlib.pyplot as plt
OUT = Path(__file__).resolve().parent / "results_preprocessing"


def adaptive_filter(img, size=5):
    """Adaptive local noise-reduction filter (Chapter 5)."""
    g = img.astype(np.float64)
    mean = cv2.blur(g, (size, size))
    var = np.maximum(cv2.blur(g * g, (size, size)) - mean ** 2, 0)
    ratio = np.minimum(np.median(var) / np.maximum(var, 1e-6), 1.0)
    return np.clip(g - ratio * (g - mean), 0, 255).astype(np.uint8)


def denoise(img, method="median", size=3):
    if method == "none":
        return img
    if method == "median":
        return cv2.medianBlur(img, size)
    if method == "gaussian":
        return cv2.GaussianBlur(img, (size, size), 0)
    if method == "mean":
        return cv2.blur(img, (size, size))
    if method == "adaptive":
        return adaptive_filter(img, size)
    raise ValueError(f"Unknown filter: {method}")


def add_noise(img, kind, rng):
    if kind == "original":
        return img
    if kind == "gaussian_noise":
        noisy = img + rng.normal(0, 20, img.shape)
        return np.clip(noisy, 0, 255).astype(np.uint8)
    if kind == "salt_pepper":
        r = rng.random(img.shape)
        noisy = img.copy()
        noisy[r < 0.025] = 0
        noisy[r > 0.975] = 255
        return noisy
    raise ValueError(f"Unknown noise: {kind}")


def psnr(a, b):
    mse = np.mean((a.astype(float) - b.astype(float)) ** 2)
    return float(10 * np.log10(255 ** 2 / mse)) if mse else float("inf")


def stroke_score(img, gt):
    """How well the letters are preserved: F-measure (%) of the text pixels
    after a simple Otsu threshold (used for evaluation only)."""
    binary = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)[1]
    pred, true = binary < 128, gt < 128
    return float(200 * np.sum(pred & true) / max(pred.sum() + true.sum(), 1))

def save_histogram(images, output_path):
    plt.figure(figsize=(10, 6))

    for label, img in images.items():
        plt.hist(
            img.ravel(),
            bins=256,
            range=(0, 256),
            density=True,
            histtype="step",
            linewidth=1.5,
            label=label
        )

    plt.title("Grayscale Histogram Comparison")
    plt.xlabel("Pixel Intensity")
    plt.ylabel("Normalized Frequency")
    plt.legend()
    plt.grid(alpha=0.2)
    plt.tight_layout()

    plt.savefig(output_path, dpi=300)
    plt.close()
FILTERS = [("none", 0), ("median", 3), ("median", 5), ("gaussian", 3), ("gaussian", 5),
           ("mean", 3), ("mean", 5), ("adaptive", 3), ("adaptive", 5)]
METHODS = ("median", "gaussian", "mean", "adaptive")


def main():
    for folder in ("before", "comparison", *[f"after_{m}" for m in METHODS]):
        (OUT / folder).mkdir(parents=True, exist_ok=True)
    pairs = load_pairs()
    rows = []
        # Save histogram comparison for one representative image
    histogram_dir = OUT / "histograms"
    histogram_dir.mkdir(parents=True, exist_ok=True)

    name, gray, _ = pairs[0]

    histogram_images = {
        "Original": gray,
        "Median": denoise(gray, "median", 3),
        "Gaussian": denoise(gray, "gaussian", 3),
        "Mean": denoise(gray, "mean", 3),
        "Adaptive": denoise(gray, "adaptive", 3)
    }

    save_histogram(
        histogram_images,
        histogram_dir / f"{name}_histogram.png"
    )
    for kind in ("original", "gaussian_noise", "salt_pepper"):
        rng = np.random.default_rng(0)
        noisy = [(n, g, add_noise(g, kind, rng), gt) for n, g, gt in pairs]
        for method, size in FILTERS:
            scores = []
            for _, clean, img, gt in noisy:
                out = denoise(img, method, size)
                scores.append((psnr(out, clean), stroke_score(out, gt)))
            p, f = np.mean(scores, axis=0)
            rows.append({"input": kind, "filter": method, "size": size,
                         # PSNR against the clean image has no meaning for "original"
                         "PSNR": "" if kind == "original" else round(float(p), 2),
                         "letters_F": round(float(f), 2)})
            print(rows[-1])

    with open(OUT / "comparison.csv", "w", newline="") as fh:
        writer = csv.DictWriter(fh, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    # Before / after images
    for name, gray, _ in pairs:
        cv2.imwrite(str(OUT / "before" / f"{name}.png"), gray)
        for method in METHODS:
            cv2.imwrite(str(OUT / f"after_{method}" / f"{name}.png"), denoise(gray, method, 3))

    # Enlarged crop with the most text, to judge the letters visually
    name, gray, gt = pairs[0]
    ys, xs = np.nonzero(gt < 128)
    y, x = max(int(np.median(ys)) - 60, 0), max(int(np.median(xs)) - 100, 0)
    for kind in ("gaussian_noise", "salt_pepper"):
        img = add_noise(gray, kind, np.random.default_rng(0))
        panels = []
        for title, image in [("clean", gray), ("noisy", img),
                             ("median 3x3", denoise(img, "median")),
                             *[(f"{m} 3x3", denoise(img, m))
                               for m in METHODS[1:]]]:
            crop = cv2.resize(image[y:y + 120, x:x + 200], None, fx=3, fy=3,
                              interpolation=cv2.INTER_NEAREST)
            crop = cv2.copyMakeBorder(crop, 40, 5, 5, 5, cv2.BORDER_CONSTANT, value=255)
            cv2.putText(crop, title, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.9, 0, 2)
            panels.append(crop)
        cv2.imwrite(str(OUT / "comparison" / f"{name}_{kind}.png"), np.hstack(panels))
    # Arabic scans: before / after images only
    scans = load_arabic()
    for name, gray in scans:
        folder = OUT / "arabic" / name
        folder.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(folder / "before.png"), gray)
        for method in METHODS:
            cv2.imwrite(str(folder / f"after_{method}.png"), denoise(gray, method, 3))
    print("Arabic scans processed:", len(scans))
    print("Saved in", OUT)


if __name__ == "__main__":
    main()
