# Melanoma Detection Using CNN

> **Medical Disclaimer:** This project is an **educational prototype only** and is **not intended for medical diagnosis or clinical decision-making**. Always consult a qualified dermatologist for skin lesion evaluation.

## Project Overview

**Melanoma Detection Using CNN** is an end-to-end deep learning prototype built with Python, TensorFlow/Keras, and Flask to classify dermoscopic skin lesion images across the seven diagnostic categories of the **HAM10000** dataset. The repository combines:

- **Exploratory Data Analysis & Model Training Notebook** (`01_HAM10000_Data_Exploration.ipynb`): Dataset inspection, lesion-grouped data splitting, preprocessing pipeline, iterative CNN experiments, evaluation metrics, and model export.
- **Standalone Inference Module & CLI** (`src/predict.py`): Reusable preprocessing and prediction script for single-image classification.
- **Flask Web Application** (`app.py`, `templates/index.html`): Local browser interface where users can upload a `.jpg`, `.jpeg`, or `.png` skin lesion image (up to 10 MB) and inspect the predicted HAM10000 category alongside all 7 class probability scores.

---

## Problem Statement

Melanoma is one of the deadliest forms of skin cancer, and early visual screening significantly improves clinical outcomes. However, automated dermoscopic image classification faces three core challenges:

1. **Visual Overlap Across Lesion Types:** Benign lesions (such as melanocytic nevi and benign keratoses) can closely resemble malignant melanoma and carcinomas.
2. **Severe Class Imbalance:** Public dermoscopic datasets like HAM10000 are heavily skewed toward benign melanocytic nevi (`nv`, ~67% of all images), causing naive classifiers to bias toward the majority class.
3. **Lesion-Level Data Leakage Risk:** Because HAM10000 contains multiple images captured from the same physical lesion (`lesion_id`), random image-level splitting can place images of the same lesion in both training and validation/test sets, inflating evaluation metrics.

This project investigates a lightweight CNN pipeline with lesion-grouped dataset splitting and documents both the working inference stack and the observed empirical limitations of training a small CNN from scratch under class imbalance.

---

## HAM10000 Dataset Information

The project uses the **HAM10000 ("Human Against Machine with 10000 training images")** dataset, which is stored locally under `dataset/HAM10000/` and excluded from version control via `.gitignore`.

- **Total Images:** `10,015` RGB dermoscopic images (`600 × 450` pixels), split across two folders:
  - `HAM10000_images_part_1/` (`5,000` images)
  - `HAM10000_images_part_2/` (`5,015` images)
- **Metadata (`HAM10000_metadata.csv`):** `10,015` rows × `7` columns (`lesion_id`, `image_id`, `dx`, `dx_type`, `age`, `sex`, `localization`)
- **Unique Physical Lesions:** `7,470` unique `lesion_id` entries

### Diagnostic Classes (`dx`)

| Index | Code | Diagnostic Category | Image Count | Share |
| :---: | :--- | :--- | ---: | ---: |
| `0` | `akiec` | Actinic Keratoses / Intraepithelial Carcinoma | 327 | 3.27% |
| `1` | `bcc` | Basal Cell Carcinoma | 514 | 5.13% |
| `2` | `bkl` | Benign Keratosis-like Lesions | 1,099 | 10.97% |
| `3` | `df` | Dermatofibroma | 115 | 1.15% |
| `4` | `mel` | Melanoma | 1,113 | 11.11% |
| `5` | `nv` | Melanocytic Nevi | 6,705 | 66.95% |
| `6` | `vasc` | Vascular Lesions | 142 | 1.42% |
| **Total** | | | **10,015** | **100.00%** |

> **Dataset Setup:** Download HAM10000 separately (for example from Kaggle or the ISIC Archive) and place the extracted files in `dataset/HAM10000/` so `HAM10000_metadata.csv`, `HAM10000_images_part_1/`, and `HAM10000_images_part_2/` sit directly inside that directory.

---

## Methodology

1. **Metadata Alignment & Label Encoding:**
   - Matched all `10,015` `.jpg` image paths to `HAM10000_metadata.csv` using `image_id`.
   - Encoded `dx` alphabetically (`0`–`6`) via `sklearn.preprocessing.LabelEncoder`.
2. **Leakage-Free Lesion-Grouped Splitting:**
   - Initial exploration split used `GroupShuffleSplit(test_size=0.2, random_state=42)` (`7,991` train / `2,024` test) with verified zero `lesion_id` overlap (`set(train_df["lesion_id"]) & set(test_df["lesion_id"]) == set()`).
   - Final 3-way split used a **two-stage** `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)` grouped by `lesion_id` and stratified by `label`:
     - **Stage 1** (`10,015` images): First fold held out as **`test_df` (`2,004` images, ~20%)**; remaining `8,011` images (~80%) passed to Stage 2.
     - **Stage 2** (`8,011` remaining images): First fold held out as **`val_df` (`1,603` images, ~16% of total)**; remaining four folds formed **`train_df` (`6,408` images, ~64% of total)**.
   - To keep CPU execution fast during final notebook completion, the saved model (`fast_model`) was trained on an image-level **25% stratified subset** of `train_df` (`1,602` images via `train_test_split(..., train_size=0.25, stratify=train_df["label"], random_state=42)`)—which remains lesion-disjoint from `val_df` and `test_df`—and evaluated against the full `1,603`-image `val_df` split.
3. **Preprocessing & Input Pipeline (`tf.data`):**
   - Decoded images as 3-channel RGB, resized from `600 × 450` to **`128 × 128`**, and normalized pixel intensities to `[0.0, 1.0]` (`float32 / 255.0`).
   - Built batched (`batch_size=32`), shuffled (for training), and prefetched (`tf.data.AUTOTUNE`) datasets.
4. **Iterative Experiments in the Notebook:**
   - *Experiment 1 (Baseline CNN + Class Weights, 5 epochs):* `Conv2D(32→64→128)` + `Flatten` + `Dense(128)` + `Dropout(0.5)` reached `47.69%` training accuracy and `35.87%` validation accuracy.
   - *Experiment 2 (BatchNorm + GlobalAveragePooling2D + Class Weights, 10 epochs):* Exhibited validation instability (`val_accuracy: 0.1004`, `val_loss: 4.1597` at epoch 10; over-predicted minority classes and predicted `0` `nv` samples). A 15-epoch `EarlyStopping` + `ModelCheckpoint` run was interrupted during Epoch 1.
   - *Experiment 3 (Final Saved Lightweight CNN — `fast_model`, 3 epochs):* Trained without `class_weight` using `adam` and `sparse_categorical_crossentropy`, then exported to `models/melanoma_cnn_model.keras`.

---

## Model Architecture

The saved model (`models/melanoma_cnn_model.keras`, `sequential_2` in `01_HAM10000_Data_Exploration.ipynb`) is a compact 3-block Convolutional Neural Network built with `tf.keras.Sequential`:

| Layer | Type | Output Shape | Parameters |
| :--- | :--- | :--- | ---: |
| Input | `Input(shape=(128, 128, 3))` | `(None, 128, 128, 3)` | 0 |
| Block 1 | `Conv2D(16, 3, activation="relu")` | `(None, 126, 126, 16)` | 448 |
| | `MaxPooling2D()` | `(None, 63, 63, 16)` | 0 |
| Block 2 | `Conv2D(32, 3, activation="relu")` | `(None, 61, 61, 32)` | 4,640 |
| | `MaxPooling2D()` | `(None, 30, 30, 32)` | 0 |
| Block 3 | `Conv2D(64, 3, activation="relu")` | `(None, 28, 28, 64)` | 18,496 |
| Pooling | `GlobalAveragePooling2D()` | `(None, 64)` | 0 |
| Classifier | `Dense(64, activation="relu")` | `(None, 64)` | 4,160 |
| Regularization | `Dropout(0.4)` | `(None, 64)` | 0 |
| Output | `Dense(7, activation="softmax")` | `(None, 7)` | 455 |

- **Total Parameters:** `28,199` (`110.15 KB`)
- **Trainable Parameters:** `28,199`
- **Non-trainable Parameters:** `0`
- **Training Configuration:** `optimizer="adam"`, `loss="sparse_categorical_crossentropy"`, `metrics=["accuracy"]`, `epochs=3`, `batch_size=32`

---

## Actual Validation Results and Limitations

### Training & Validation History (Saved `fast_model`)

Trained on `1,602` images (`fast_train_ds`) and validated on `1,603` images (`val_ds`) using TensorFlow `2.22.0`:

| Epoch | Train Accuracy | Train Loss | Validation Accuracy | Validation Loss |
| :---: | :---: | :---: | :---: | :---: |
| 1 | 0.6461 | 1.3124 | 0.6694 | 1.1195 |
| 2 | 0.6685 | 1.1696 | 0.6694 | 1.0861 |
| 3 | 0.6704 | 1.1159 | 0.6694 | 1.0794 |

### Validation Classification Report (`val_ds`, `n = 1,603`)

| Class | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | ---: |
| `akiec` | 0.00 | 0.00 | 0.00 | 52 |
| `bcc` | 0.00 | 0.00 | 0.00 | 82 |
| `bkl` | 0.00 | 0.00 | 0.00 | 176 |
| `df` | 0.00 | 0.00 | 0.00 | 19 |
| `mel` | 0.00 | 0.00 | 0.00 | 178 |
| `nv` | 0.67 | 1.00 | 0.80 | 1,073 |
| `vasc` | 0.00 | 0.00 | 0.00 | 23 |
| **Accuracy** | | | **0.67** | **1,603** |
| **Macro Avg** | **0.10** | **0.14** | **0.11** | **1,603** |
| **Weighted Avg** | **0.45** | **0.67** | **0.54** | **1,603** |

- **Confusion Matrix Observation:** All `1,603` validation samples were predicted as `nv` (`1,073 / 1,603 = 66.94%`).

### Key Limitations

1. **Majority-Class Collapse:** Because `nv` accounts for ~67% of HAM10000 and the final `fast_model` was trained for only 3 epochs on 1,602 images without class weighting, focal loss, or data augmentation, it collapsed to predicting `nv` for all validation images (`0.00` recall on `mel` and all other minority classes). The `66.94%` validation accuracy reflects the `nv` base rate rather than clinical discrimination.
2. **Hold-Out Test Split Not Evaluated:** The `2,004`-image `test_ds` was partitioned via `StratifiedGroupKFold` but not evaluated in the final notebook cells.
3. **Low Resolution & Scratch Architecture:** Input images were downsampled to `128 × 128` and fed to a 28K-parameter scratch CNN without pretrained transfer learning backbones (such as EfficientNet, MobileNet, or ResNet) or dermoscopic augmentation.
4. **Excluded Artifacts:** Both the HAM10000 dataset (`dataset/`) and trained `.keras` weights (`models/`) are excluded from Git by `.gitignore` and must be available locally before running inference.
5. **Educational Scope Only:** The model and web UI must not be used for medical screening or diagnosis.

---

## Setup & Running the Flask Web Application

### 1. Clone the Repository

```bash
git clone <your-repository-url>
cd "Melanoma Detection CNN"
```

### 2. Create & Activate a Python Environment

Using Conda (recommended, matching the project environment):

```powershell
conda create -n melanoma python=3.11 -y
conda activate melanoma
```

Or using Python `venv`:

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

### 3. Install Dependencies

```powershell
pip install -r requirements.txt
```

### 4. Ensure Dataset & Trained Model Are Present Locally

Because `dataset/` and `models/` are excluded from Git:

1. Place the HAM10000 files inside `dataset/HAM10000/` if you intend to run or re-execute `01_HAM10000_Data_Exploration.ipynb`.
2. Ensure `models/melanoma_cnn_model.keras` exists locally (generated by running the notebook).

### 5. Start the Flask Server

```powershell
python app.py
```

1. Open your browser to `http://127.0.0.1:5000`.
2. Drag and drop or browse for a `.jpg`, `.jpeg`, or `.png` skin lesion image (max `10 MB`).
3. Click **Run Prediction** to view the predicted HAM10000 category, confidence percentage, and ranked probability bars across all 7 classes.

### Optional: Command-Line Inference (`src/predict.py`)

You can also run single-image inference directly from the terminal:

```powershell
python src/predict.py --image path/to/lesion.jpg
```

Optional flags: `--model`, `--img-size WIDTH HEIGHT`, `--class-names ...`, `--threshold`.

---

## Screenshots

The Flask web interface (`templates/index.html`) provides two main views:

1. **Upload & Preview View:** Displays the educational medical disclaimer banner, drag-and-drop / file picker upload zone (`.jpg`, `.jpeg`, `.png`, max 10 MB), client-side image preview strip, and **Run Prediction** button.
2. **Prediction & Probability Breakdown View:** Displays the uploaded lesion image alongside the highlighted top predicted HAM10000 category, confidence percentage, and sorted probability bars for all 7 diagnostic classes (`akiec`, `bcc`, `bkl`, `df`, `mel`, `nv`, `vasc`).

> **Note:** Screenshot image files are not yet committed to the repository. After running `python app.py` locally, save captures into a `screenshots/` folder and embed them here:
>
> ```markdown
> ![Flask Upload Interface](screenshots/upload-view.png)
> ![Prediction Results Breakdown](screenshots/prediction-results.png)
> ```

---

## Project Structure

```text
Melanoma Detection CNN/
├── 01_HAM10000_Data_Exploration.ipynb   # EDA, preprocessing, CNN experiments & validation report
├── app.py                               # Flask web server for image upload & inference
├── requirements.txt                     # Python dependencies
├── README.md                            # Project documentation
├── .gitignore                           # Excludes dataset, models, temp files & Python cache
├── src/
│   └── predict.py                       # Reusable image preprocessing & CLI/module inference
└── templates/
    └── index.html                       # Responsive Flask UI template
```

## Technologies Used

- **Python**
- **TensorFlow / Keras** (`2.22.0` used in notebook)
- **NumPy** & **Pandas**
- **Scikit-learn** (`LabelEncoder`, `GroupShuffleSplit`, `StratifiedGroupKFold`, `classification_report`, `confusion_matrix`)
- **Matplotlib** & **Pillow**
- **Flask** & **Werkzeug**
- **Jupyter Notebook**
