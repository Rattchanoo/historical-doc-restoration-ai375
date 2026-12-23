"""Dataset preparation, loading and grayscale conversion."""
from pathlib import Path
import cv2

ROOT = Path(__file__).resolve().parent / "data"


def read_gray(path):
    """Read an image in colour and convert it to grayscale."""
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Cannot read image: {path}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def load_pairs(years=None):
    """Return a list of (name, gray_image, ground_truth).
    years: for example ["2018"], or None for all images."""
    pairs = []
    for path in sorted((ROOT / "images").glob("*.png")):
        if years and path.stem.split("_")[0] not in years:
            continue
        gray = read_gray(path)
        gt = read_gray(ROOT / "gt" / path.name)
        if gray.shape != gt.shape:
            raise ValueError(f"Size mismatch: {path.name}")
        pairs.append((path.stem, gray, gt))
    if not pairs:
        raise RuntimeError("No images found in data/images")
    return pairs


def load_arabic():
    """Return (name, gray_image) for the group's Arabic scans.
    They have no ground truth, so they are compared visually only."""
    types = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp")
    return [(p.stem, read_gray(p)) for p in sorted((ROOT / "arabic").glob("*"))
            if p.suffix.lower() in types]


if __name__ == "__main__":
    pairs = load_pairs()
    print(f"Loaded {len(pairs)} image / ground-truth pairs")
    for name, gray, _ in pairs:
        print(name, gray.shape)
    print("Arabic scans:", len(load_arabic()))
