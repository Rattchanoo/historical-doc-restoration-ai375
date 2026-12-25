
import cv2
import numpy as np


# 1. Background Estimation
def estimate_background(image, kernel_size=101):
    background = cv2.GaussianBlur(
        image,
        (kernel_size, kernel_size),
        0
    )
    return background


# 2. Illumination Correction
def correct_illumination(image, background):
    image_float = image.astype(np.float32)
    background_float = background.astype(np.float32)

    background_float = np.maximum(background_float, 1)

    reference = np.mean(background_float)

    corrected = (image_float / background_float) * reference

    corrected = np.clip(corrected, 0, 255)

    return corrected.astype(np.uint8)


# 3. Gamma Correction
def gamma_correction(image, gamma):
    normalized = image.astype(np.float32) / 255.0

    corrected = (normalized ** gamma) * 255

    return np.clip(corrected, 0, 255).astype(np.uint8)


# 4. Image Sharpening
def sharpen_image(image, amount=1.0, sigma=1.0):
    blurred = cv2.GaussianBlur(
        image,
        (0, 0),
        sigma
    )

    sharpened = cv2.addWeighted(
        image,
        1.0 + amount,
        blurred,
        -amount,
        0
    )

    return np.clip(sharpened, 0, 255).astype(np.uint8)
