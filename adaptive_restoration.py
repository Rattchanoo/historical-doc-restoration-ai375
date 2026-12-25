
import cv2
import numpy as np
from pathlib import Path

from data_loader import load_pairs

from part2_restoration import (
    estimate_background,
    correct_illumination,
    gamma_correction,
    sharpen_image
)


# 1. Image Analysis
def analyze_image(image):

    brightness = np.mean(image)
    contrast = np.std(image)

    smooth = cv2.GaussianBlur(image, (3, 3), 0)

    residual = (
        image.astype(np.float32) -
        smooth.astype(np.float32)
    )

    gradient_x = cv2.Sobel(
        image, cv2.CV_32F, 1, 0, ksize=3
    )

    gradient_y = cv2.Sobel(
        image, cv2.CV_32F, 0, 1, ksize=3
    )

    gradient = cv2.magnitude(gradient_x, gradient_y)

    flat_mask = gradient < np.percentile(gradient, 40)

    flat_residual = np.abs(residual[flat_mask])

    if flat_residual.size > 0:
        noise_level = np.percentile(flat_residual, 75)
    else:
        noise_level = 0.0

    background = cv2.GaussianBlur(image, (51, 51), 0)

    background_variation = np.std(
        background.astype(np.float32)
    )

    return {
        "brightness": round(float(brightness), 2),
        "contrast": round(float(contrast), 2),
        "noise_level": round(float(noise_level), 2),
        "background_variation": round(
            float(background_variation), 2
        )
    }


# 2. Adaptive Parameter Selection
def select_parameters(features):

    brightness = features["brightness"]
    contrast = features["contrast"]
    noise = features["noise_level"]
    background_variation = features["background_variation"]

    if background_variation >= 20:
        kernel_size = 151
    elif background_variation >= 12:
        kernel_size = 101
    else:
        kernel_size = 51

    if brightness < 150:
        gamma = 0.7
    elif brightness < 175:
        gamma = 0.8
    elif brightness > 200:
        gamma = 1.1
    else:
        gamma = 0.9

    if noise >= 4:
        sharpening_amount = 0.5
    elif contrast < 20:
        sharpening_amount = 1.0
    else:
        sharpening_amount = 0.5

    block_size = 31

    if noise >= 4:
        c_value = 15
    elif background_variation >= 20:
        c_value = 10
    else:
        c_value = 15

    return {
        "kernel_size": kernel_size,
        "gamma": gamma,
        "sharpening_amount": sharpening_amount,
        "block_size": block_size,
        "c_value": c_value
    }


# 3. Complete Restoration Pipeline
def restore_image(image):

    features = analyze_image(image)
    parameters = select_parameters(features)

    background = estimate_background(
        image,
        kernel_size=parameters["kernel_size"]
    )

    corrected = correct_illumination(image, background)

    gamma_result = gamma_correction(
        corrected,
        parameters["gamma"]
    )

    sharpened = sharpen_image(
        gamma_result,
        amount=parameters["sharpening_amount"],
        sigma=1.0
    )

    final_result = cv2.adaptiveThreshold(
        sharpened,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        parameters["block_size"],
        parameters["c_value"]
    )

    return final_result, features, parameters


# 4. Main Program
if __name__ == "__main__":

    pairs = load_pairs()

    selected_indices = [0, 25, 50, 75, 100]

    output_dir = Path("outputs/adaptive_restoration")
    output_dir.mkdir(parents=True, exist_ok=True)

    for index in selected_indices:

        name, image, ground_truth = pairs[index]

        print("\nProcessing:", name)

        result, features, parameters = restore_image(image)

        cv2.imwrite(
            str(output_dir / f"{name}_original.png"),
            image
        )

        cv2.imwrite(
            str(output_dir / f"{name}_restored.png"),
            result
        )

        print("Features:", features)
        print("Parameters:", parameters)

    print("\nAdaptive restoration completed successfully!")
