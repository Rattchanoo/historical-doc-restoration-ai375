
import cv2
import numpy as np
from data_loader import load_pairs

pairs = load_pairs()
indices = [0, 25, 50, 75, 100]

for i in indices:
    name, image, gt = pairs[i]

    background = cv2.GaussianBlur(image, (51, 51), 0)
    corrected_background = cv2.GaussianBlur(
        cv2.imread(
            f"outputs/illumination_correction/{name}_corrected.png",
            cv2.IMREAD_GRAYSCALE
        ),
        (51, 51), 0
    )

    before_std = np.std(background)
    after_std = np.std(corrected_background)

    print(
        name,
        "Before:", round(before_std, 2),
        "After:", round(after_std, 2)
    )
