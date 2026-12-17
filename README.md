# Kuzushiji-MNIST (KMNIST) Classification with Convolutional Neural Networks

A Computer Vision course project that explores how Convolutional Neural Networks (CNNs) work from the ground up—starting with a manual NumPy forward-pass implementation and progressing to two custom PyTorch CNN architectures trained and compared on the **Kuzushiji-MNIST (KMNIST)** dataset of classical Japanese cursive characters.

---

## Student Information

- **Name:** Bhuiyan Tanvir Hasan
- **Student ID:** 2024691196
- **Course:** Computer Vision
- **Section:** 2026-2 CV 001

---

## Project Overview

This project has two complementary parts:

1. **Understanding CNN Mechanics from Scratch (NumPy):**  
   Core CNN building blocks—2D convolution, ReLU activation, max pooling, flattening, fully connected layer, softmax, and cross-entropy loss—are implemented manually using only NumPy in `src/cnn_components.py` and demonstrated step by step in `notebooks/cnn_mechanisms.ipynb`. This part is an **untrained forward-pass demonstration** designed to make every tensor shape and mathematical step transparent.

2. **Controlled CNN Architecture Comparison (PyTorch):**  
   Two custom CNN architectures (`BaselineCNN` and `ModifiedCNN`) are built from scratch in PyTorch (no pretrained models, no high-level `fit()` wrappers) and trained under identical conditions on KMNIST to measure how adding a second convolutional and pooling block affects parameter count, generalization, and classification accuracy.

---

## Repository Structure

```text
kuzushiji-mnist-classification/
├── data/
│   ├── KMNIST/                     # Downloaded automatically by torchvision (raw files git-ignored)
│   └── dataset_info.md             # Dataset specifications and split documentation
├── docs/
│   └── final_report.pdf            # Final project report (11 pages)
├── models/
│   ├── baseline_model.pth          # Best BaselineCNN checkpoint (by validation loss)
│   └── modified_model.pth          # Best ModifiedCNN checkpoint (by validation loss)
├── notebooks/
│   └── cnn_mechanisms.ipynb        # Interactive walkthrough of the manual NumPy CNN forward pass
├── results/
│   ├── dataset_samples.png         # Sample KMNIST training images with hiragana labels
│   ├── class_distribution.png      # Training set class balance chart
│   ├── feature_maps.png            # Untrained manual NumPy CNN intermediate feature maps
│   ├── learning_curves.png         # Train/validation loss and accuracy curves (5 epochs)
│   ├── confusion_matrices.png      # Side-by-side test confusion matrices for both models
│   ├── classification_reports.txt  # Per-class precision, recall, and F1-score on the test set
│   ├── learned_filters.png         # Learned 3x3 conv1 filters from both trained models
│   ├── trained_feature_maps.png    # conv1 and conv2 activations from trained ModifiedCNN
│   ├── prediction_examples.png     # ModifiedCNN predictions on 10 KMNIST test samples
│   ├── misclassified_examples.png  # Top 10 highest-confidence misclassified test characters
│   ├── misclassification_analysis.txt # Per-class error rates and top 15 confusion pairs
│   └── experiments.csv             # Structured comparison table of both controlled experiments
├── src/
│   ├── dataset.py                  # KMNIST download and 54,000 / 6,000 / 10,000 DataLoaders
│   ├── preprocess.py               # Dataset sample and class distribution visualizations
│   ├── cnn_components.py           # Manual NumPy CNN forward-pass operations
│   ├── model_baseline.py           # BaselineCNN (1 convolutional block, 15,770 parameters)
│   ├── model_modified.py           # ModifiedCNN (2 convolutional blocks, 9,098 parameters)
│   ├── train.py                    # Custom PyTorch training and validation loop
│   ├── evaluate.py                 # Test-set evaluation, confusion matrices, and reports
│   ├── predict.py                  # Single-image, test-index, and multi-sample inference
│   └── analyze.py                  # Learning curves, filters, feature maps, error analysis, CSV
├── .gitignore
├── requirements.txt
└── README.md
```

---

## Dataset Preparation

This project uses the **Kuzushiji-MNIST (KMNIST)** dataset (`torchvision.datasets.KMNIST`), which contains 28×28 grayscale images of 10 classical Japanese hiragana classes:

| Label | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Character** | お | き | す | つ | な | は | ま | や | れ | を |

### Split and Preprocessing

- **Download:** Handled automatically by `src/dataset.py` using `torchvision.datasets.KMNIST(..., download=True)` into `data/`. Raw dataset files are excluded from Git via `.gitignore`.
- **Preprocessing:** Images are converted to PyTorch tensors using `transforms.ToTensor()`, scaling pixel intensities to `[0, 1]` while preserving the original `1 × 28 × 28` dimensions.
- **Dataset Split (Seed = `42`):**
  - **Training set:** `54,000` images (90% of the official 60,000 training set)
  - **Validation set:** `6,000` images (10% of the official 60,000 training set)
  - **Test set:** `10,000` official test images (kept completely untouched during training and model selection)

For more details, see [`data/dataset_info.md`](data/dataset_info.md).

---

## Manual NumPy CNN vs. Custom PyTorch CNNs

It is important to distinguish the two implementations in this repository:

### 1. Manual NumPy CNN (`src/cnn_components.py` & `notebooks/cnn_mechanisms.ipynb`)

- **Purpose:** Educational demonstration of how a CNN transforms an image step by step without any deep learning framework.
- **Implemented Operations:** `convolution()`, `relu()`, `max_pooling()`, `flatten()`, `dense_layer()`, `softmax()`, `cross_entropy_loss()`, and `manual_cnn_forward()`.
- **Training Status:** **Untrained.** Parameters are randomly initialized in the notebook (`8` filters of size `3×3`, padding `1`, stride `1`, followed by `2×2` max pooling and a `1568 → 10` dense layer) to illustrate intermediate tensor shapes and produce [`results/feature_maps.png`](results/feature_maps.png).

### 2. Custom PyTorch CNN Architectures (`src/model_baseline.py` & `src/model_modified.py`)

Both PyTorch models are trained from scratch with a custom training loop (`src/train.py`) using identical hyperparameters so the comparison is fair and controlled:

#### `BaselineCNN` (`src/model_baseline.py`) — `15,770` parameters
- `Conv2d(1 → 8, kernel_size=3, padding=1)` → `ReLU` → `MaxPool2d(2, 2)` → Output: `8 × 14 × 14`
- `Flatten` → `1,568` features
- `Linear(1568 → 10)` (raw logits for `CrossEntropyLoss`)

#### `ModifiedCNN` (`src/model_modified.py`) — `9,098` parameters
- **Block 1:** `Conv2d(1 → 8, kernel_size=3, padding=1)` → `ReLU` → `MaxPool2d(2, 2)` → Output: `8 × 14 × 14`
- **Block 2:** `Conv2d(8 → 16, kernel_size=3, padding=1)` → `ReLU` → `MaxPool2d(2, 2)` → Output: `16 × 7 × 7`
- `Flatten` → `784` features
- `Linear(784 → 10)` (raw logits for `CrossEntropyLoss`)

**Why does `ModifiedCNN` have fewer parameters than `BaselineCNN`?**  
Adding a second `2×2` max-pooling layer shrinks the spatial feature map from `14×14` down to `7×7`, cutting the flattened vector before the linear layer in half (`1,568 → 784`). As a result, the fully connected layer shrinks from `15,690` parameters to `7,850` parameters—reducing total model parameters by **42.3%** while allowing the network to learn deeper, hierarchical stroke features.

---

## Installation & Setup

### Prerequisites
- Python **3.13** (tested with Python `3.13.2` on Windows)
- `pip` and `venv`
- Windows Japanese font `C:\Windows\Fonts\msgothic.ttc` (used by visualization scripts to render hiragana labels cleanly on Windows)

### Setup Steps (Windows PowerShell)

```powershell
# 1. Clone the repository and enter the project directory
git clone https://github.com/TanvirHasan1015/kuzushiji-mnist-classification.git
cd kuzushiji-mnist-classification

# 2. Create and activate a virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 3. Install dependencies
pip install -r requirements.txt
```

Core libraries pinned in `requirements.txt` include `torch==2.15.0`, `torchvision==0.29.2`, `numpy==2.5.5`, `matplotlib==3.11.2`, `scikit-learn==1.9.1`, and `pillow==13.0.0`. All experiments were run on **CPU**.

---

## How to Run the Project

Run all commands from the repository root with the virtual environment activated:

```powershell
# 1. Verify dataset download, split sizes, and tensor shapes
python src/dataset.py

# 2. Generate dataset sample grid and class distribution chart
python src/preprocess.py

# 3. Verify manual NumPy CNN components
python src/cnn_components.py

# 4. Verify PyTorch model architectures and parameter counts
python src/model_baseline.py
python src/model_modified.py

# 5. Train both models (5 epochs, Adam lr=0.001, batch_size=64, seed=42, CPU)
#    Saves best checkpoints by validation loss to models/baseline_model.pth and models/modified_model.pth
python src/train.py

# 6. Evaluate both saved checkpoints on the untouched 10,000-image KMNIST test set
#    Generates results/confusion_matrices.png and results/classification_reports.txt
python src/evaluate.py

# 7. Run inference with the trained ModifiedCNN
python src/predict.py                              # Predict 10 test samples & save results/prediction_examples.png
python src/predict.py --index 42                   # Predict a specific KMNIST test image (0-9999)
python src/predict.py --image path/to/image.png    # Predict an external grayscale/RGB image file

# 8. Generate learning curves, learned filters, trained feature maps, error analysis, and experiments.csv
python src/analyze.py
```

To explore the interactive NumPy walkthrough, open `notebooks/cnn_mechanisms.ipynb` in Jupyter or VS Code using the `.venv` Python kernel.

---

## Experimental Setup & Actual Results

Both PyTorch models were trained under identical conditions:
- **Optimizer:** Adam (`lr = 0.001`)
- **Loss Function:** `nn.CrossEntropyLoss()`
- **Batch Size:** `64`
- **Epochs:** `5` per model
- **Random Seed:** `42` (reset before each model for fair initialization and shuffling)
- **Device:** CPU
- **Model Selection:** Best checkpoint saved by lowest validation loss

### Controlled Model Comparison (Untouched 10,000-Image Test Set)

| Metric | BaselineCNN | ModifiedCNN | Difference (Modified − Baseline) |
| --- | :---: | :---: | :---: |
| **Trainable Parameters** | 15,770 | **9,098** | −6,672 (−42.3%) |
| **Best Validation Loss (Epoch 5)** | 0.2719 | **0.1698** | −0.1021 |
| **Best Validation Accuracy (Epoch 5)** | 92.17% | **94.77%** | +2.60% |
| **Test Loss** | 0.5715 | **0.4101** | −0.1614 |
| **Test Accuracy** | 83.36% | **88.25%** | **+4.89%** |
| **Test Precision (Macro)** | 84.08% | **88.78%** | +4.70% |
| **Test Recall (Macro)** | 83.36% | **88.25%** | +4.89% |
| **Test F1-Score (Macro)** | 83.43% | **88.29%** | +4.86% |
| **Training Time (5 Epochs, CPU)** | 105.11 s | 112.16 s | +7.05 s |

*(Because all 10 KMNIST test classes have exactly 1,000 samples each, macro-averaged and weighted-averaged metrics are identical. Full metrics are recorded in [`results/experiments.csv`](results/experiments.csv) and [`results/classification_reports.txt`](results/classification_reports.txt).)*

### Key Findings & Error Analysis

- **Better generalization with fewer parameters:** `ModifiedCNN` outperforms `BaselineCNN` by **+4.89%** in test accuracy (`88.25%` vs. `83.36%`) and reduces test loss from `0.5715` to `0.4101` while using **42.3% fewer parameters**.
- **Misclassification analysis (`ModifiedCNN`):** Out of `10,000` test images, `1,175` were misclassified (`11.75%` error rate). The most challenging classes were `1 (き)` (`19.50%` error), `2 (す)` (`18.50%` error), and `5 (は)` (`15.70%` error). The top five confusion pairs (`True → Predicted`) were:
  1. `5 (は) → 2 (す)`: 81 errors
  2. `1 (き) → 6 (ま)`: 76 errors
  3. `7 (や) → 9 (を)`: 57 errors
  4. `0 (お) → 4 (な)`: 52 errors
  5. `2 (す) → 3 (つ)`: 51 errors
- **Validation-to-test gap:** Both models scored higher on the 6,000-image validation split (`92.17%` / `94.77%`) than on the 10,000-image official test set (`83.36%` / `88.25%`).

---

## Generated Visualizations

All visual outputs are stored in `results/`:

- **Dataset Exploration:** `results/dataset_samples.png`, `results/class_distribution.png`
- **Manual NumPy CNN (Untrained):** `results/feature_maps.png`
- **Training & Evaluation:** `results/learning_curves.png`, `results/confusion_matrices.png`
- **Trained Model Interpretability:** `results/learned_filters.png`, `results/trained_feature_maps.png`
- **Inference & Error Analysis:** `results/prediction_examples.png`, `results/misclassified_examples.png`

---

## References

1. T. Clanuwat, M. Bober-Irizar, A. Kitamoto, A. Lamb, K. Yamamoto, and D. Ha, *"Deep Learning for Classical Japanese Literature,"* arXiv preprint arXiv:1812.01718, 2018. (Kuzushiji-MNIST / KMNIST dataset)
2. A. Paszke et al., *"PyTorch: An Imperative Style, High-Performance Deep Learning Library,"* Advances in Neural Information Processing Systems (NeurIPS), 2019.
3. D. P. Kingma and J. Ba, *"Adam: A Method for Stochastic Optimization,"* International Conference on Learning Representations (ICLR), 2015.
4. C. R. Harris et al., *"Array programming with NumPy,"* Nature, vol. 585, pp. 357–362, 2020.
5. F. Pedregosa et al., *"Scikit-learn: Machine Learning in Python,"* Journal of Machine Learning Research, vol. 12, pp. 2825–2830, 2011.
6. J. D. Hunter, *"Matplotlib: A 2D Graphics Environment,"* Computing in Science & Engineering, vol. 9, no. 3, pp. 90–95, 2007.

---

## AI-Use Disclosure

An AI coding assistant was used during this project to assist with repository inspection, debugging (such as fixing an indentation import bug in `src/model_baseline.py`), structuring and implementing training, evaluation, inference, and analysis scripts (`src/train.py`, `src/evaluate.py`, `src/predict.py`, `src/analyze.py`), and drafting documentation (`README.md` and `docs/final_report.pdf`).

All code was executed locally in the project environment on the real KMNIST dataset. No training logs, evaluation metrics, predictions, or visualizations were fabricated—every number reported in this repository comes directly from actual script executions and saved model checkpoints.
