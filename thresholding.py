from pathlib import Path
import cv2


# ==========================================
# 1. Load Sharpened Image
# ==========================================

image_path = Path(
    "outputs/sharpening/2009_H01_sharpen_0.5.png"
)

image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)

if image is None:
    raise FileNotFoundError(image_path)


# ==========================================
# 2. Create Output Folder
# ==========================================

output_dir = Path("outputs/thresholding")
output_dir.mkdir(parents=True, exist_ok=True)


# ==========================================
# 3. Global Thresholding
# ==========================================

threshold_values = [100, 127, 150]

for value in threshold_values:

    _, result = cv2.threshold(
        image,
        value,
        255,
        cv2.THRESH_BINARY
    )

    output_path = output_dir / f"global_threshold_{value}.png"

    cv2.imwrite(str(output_path), result)

    print(f"Saved: {output_path}")


# ==========================================
# 4. Adaptive Thresholding Experiments
# ==========================================

block_sizes = [21, 31, 41]
c_values = [5, 10, 15]

for block_size in block_sizes:

    for c in c_values:

        result = cv2.adaptiveThreshold(
            image,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            block_size,
            c
        )

        output_path = (
            output_dir /
            f"adaptive_block_{block_size}_C_{c}.png"
        )

        cv2.imwrite(str(output_path), result)

        print(f"Saved: {output_path}")