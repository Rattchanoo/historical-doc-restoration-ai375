import cv2
import matplotlib.pyplot as plt
from pathlib import Path

base = Path("outputs")

images = {
    "Gamma 0.8 (Before Sharpening)": base / "gamma_correction/2009_H01_gamma_0.8.png",
    "Sharpen 0.5": base / "sharpening/2009_H01_sharpen_0.5.png",
    "Sharpen 1.0": base / "sharpening/2009_H01_sharpen_1.0.png",
    "Sharpen 1.5": base / "sharpening/2009_H01_sharpen_1.5.png"
}

fig, axes = plt.subplots(2, 2, figsize=(15, 9))

for ax, (title, path) in zip(axes.flat, images.items()):
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)

    if image is None:
        raise FileNotFoundError(path)

    ax.imshow(image, cmap="gray")
    ax.set_title(title)
    ax.axis("off")

plt.tight_layout()
plt.show()