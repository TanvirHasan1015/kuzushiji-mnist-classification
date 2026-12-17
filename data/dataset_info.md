# KMNIST Dataset Information

## Dataset
- Name: Kuzushiji-MNIST (KMNIST)
- Image dimensions: 28 × 28 pixels
- Image channels: 1 (grayscale)
- Number of classes: 10
- Official training samples: 60,000
- Official test samples: 10,000
- Pixel value range: [0, 1] after `ToTensor()` conversion

## Dataset Split

The official training dataset is divided into:

- Training: 54,000 samples (90%)
- Validation: 6,000 samples (10%)
- Test: 10,000 official test samples

A fixed random seed of 42 is used for reproducibility.

The official test set remains untouched during training and model selection.

## Download

The dataset is downloaded automatically using torchvision's `datasets.KMNIST` with `download=True`.

Raw dataset files are excluded from Git version control.

## Preprocessing

- Convert images into PyTorch tensors.
- Normalize pixel values to the [0, 1] range using `transforms.ToTensor()`.
- Preserve the original 28 × 28 image dimensions.
