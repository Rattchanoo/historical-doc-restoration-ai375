# Historical Document Restoration

An AI-based project focused on improving the visual quality and readability of historical document images using image processing techniques.

## 1. Project Overview

Historical documents often suffer from image degradation, including uneven illumination, noise, low contrast, and unclear text. These issues make document reading, preservation, and digital analysis more difficult.

This project explores image processing techniques to improve the quality of historical document images while preserving important textual details.

The project is developed as part of the **AI375 course – Project 3: Historical Document Restoration**.

## 2. Project Objectives

- Improve uneven illumination in historical document images.
- Reduce image noise using different filtering techniques.
- Apply thresholding methods to produce clearer document images.
- Evaluate restoration results using quantitative metrics.
- Compare original and processed images visually.

## 3. Dataset

The project dataset contains:

- **116 original document images**
- **116 corresponding ground-truth images**
- **16 Arabic-script images** (some from an old notebook at home, others collected from Pinterest)

The dataset is organized into three main directories:

- `data/images/` – Original document images.
- `data/gt/` – Corresponding ground-truth images.
- `data/arabic/` – Arabic-script images (visual testing only).

The dataset files are managed using **Git LFS**.

**Source:** DIBCO 2009-2014 and 2016-2018, downloaded from https://github.com/Leedeng/SauvolaNet

## 4. Methods Implemented

### 4.1 Noise Filtering

Several spatial filtering techniques were implemented and evaluated:

- Mean Filter
- Median Filter
- Gaussian Filter
- Adaptive Filter

The filters were tested using different kernel sizes, including 3×3 and 5×5.

Two types of synthetic noise were introduced:

- Gaussian Noise
- Salt-and-Pepper Noise

### 4.2 Illumination Correction

A background estimation approach based on Gaussian smoothing was implemented to estimate uneven illumination.

The estimated background is used to correct intensity variations and improve background uniformity.

### 4.3 Thresholding

A global thresholding baseline using Otsu's method was implemented.

Additional experiments were conducted using fixed global thresholds and adaptive thresholding.

## 5. Evaluation Metrics

The project uses the following evaluation metrics:

- **PSNR (Peak Signal-to-Noise Ratio):** Measures pixel-level similarity between processed images and their corresponding reference images.
- **F-measure:** Used to evaluate text/letter preservation based on binary text masks.

These metrics provide quantitative indicators and are considered alongside visual comparisons.

## 6. Preliminary Results

### Noise Filtering

| Noise Type | Best Filter | Kernel Size | PSNR |
|---|---|---:|---:|
| Gaussian Noise | Gaussian Filter | 5×5 | 30.26 dB |
| Salt-and-Pepper Noise | Median Filter | 3×3 | 36.68 dB |

### Illumination Correction

Illumination correction was evaluated on five selected images.

The average background variation decreased from **16.56** to **8.34**, indicating an improvement in background uniformity.

### Global Threshold Baseline

The Otsu global thresholding baseline was evaluated on five selected images:

- Average PSNR: **16.68 dB**
- Average F-measure: **83.97%**

These are preliminary results from the evaluated subsets, not final results for the complete dataset.

## 7. Project Structure

```text
historical-doc-restoration-ai375-lfs/
│
├── data/
│   ├── images/
│   ├── gt/
│   └── arabic/
│
├── outputs/
│   ├── illumination_correction/
│   ├── global_threshold/
│   ├── adaptive_restoration/
│   ├── validation_five_images/
│   └── method_comparison/
│
├── results_preprocessing/
│   ├── arabic/
│   ├── comparison/
│   ├── histograms/
│   └── comparison.csv
│
├── data_loader.py
├── preprocessing.py
├── part2_restoration.py
├── illumination_correction_demo.py
├── global_threshold_baseline.py
├── baseline_evaluation.py
├── adaptive_restoration.py
├── thresholding.py
├── validate_five_images.py
│
├── requirements.txt
└── README.md
```

## 8. Installation and Setup

### Requirements

- Python 3
- Git
- Git LFS

### Clone the Repository

```bash
git clone https://github.com/Rattchanoo/historical-doc-restoration-ai375.git
cd historical-doc-restoration-ai375
```

### Download Dataset Files

```bash
git lfs install
git lfs pull
```

### Create a Virtual Environment

```bash
python -m venv .venv
```

Activate it:

**macOS / Linux**
```bash
source .venv/bin/activate
```

**Windows**
```bash
.venv\Scripts\activate
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

## 9. Running the Project

To verify dataset loading:

```bash
python data_loader.py
```

To run the implemented experiments, execute the corresponding Python scripts from the project root directory.

Generated visual results and evaluation files are saved in the `outputs/` and `results_preprocessing/` directories.

Demo of the Phase 1 stages (add an image path to use another image):

```bash
python demo.py
```

Otsu before and after illumination correction:

```bash
python compare_illumination.py
```

## 10. Current Project Status

**Phase 1 – Implementation and Preliminary Evaluation**

The current phase includes:

- Initial dataset loading and inspection.
- Noise filtering experiments.
- Illumination correction.
- Global thresholding baseline.
- Preliminary PSNR and F-measure evaluation.
- Visual comparisons of original and processed images.

Further development and evaluation will be carried out in subsequent project phases.

## 11. Team

**Course:** AI375 – Digital Image Processing

**Project:** Project 3 – Historical Document Restoration

**Team Members:**
- Rawan Mohammad Altheeb 
- Jana medhat awawdeh
- Shahed majed Al hasani

**Instructor:** Ahmad ALzoubi
