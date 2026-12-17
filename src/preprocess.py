
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager

from dataset import create_dataloaders


# --------------------------------------------------
# Project configuration
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_ROOT / "results"

# Japanese font available in Windows.
JAPANESE_FONT = r"C:\Windows\Fonts\msgothic.ttc"

font_manager.fontManager.addfont(JAPANESE_FONT)

plt.rcParams["font.family"] = font_manager.FontProperties(
    fname=JAPANESE_FONT
).get_name()


# KMNIST class names in label order.
CLASS_NAMES = [
    "お", "き", "す", "つ", "な",
    "は", "ま", "や", "れ", "を",
]


# --------------------------------------------------
# Visualization 1: Dataset samples
# --------------------------------------------------

def plot_dataset_samples(data_loader, output_path):
    """
    Display ten sample images from the training dataset.
    """

    images, labels = next(iter(data_loader))

    fig, axes = plt.subplots(
        2, 5,
        figsize=(12, 6),
    )

    for index, ax in enumerate(axes.flat):

        image = images[index].squeeze(0).numpy()
        label = labels[index].item()

        ax.imshow(image, cmap="gray")

        ax.set_title(
            f"Label: {label} ({CLASS_NAMES[label]})",
            fontsize=12,
        )

        ax.axis("off")

    fig.suptitle(
        "KMNIST Dataset Samples",
        fontsize=16,
    )

    plt.tight_layout()

    fig.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

    print("Dataset samples saved:", output_path)


# --------------------------------------------------
# Visualization 2: Class distribution
# --------------------------------------------------

def plot_class_distribution(data_loader, output_path):
    """
    Count the number of training images in each class
    and display their distribution.
    """

    class_counts = np.zeros(10, dtype=int)

    for _, labels in data_loader:

        counts = np.bincount(
            labels.numpy(),
            minlength=10,
        )

        class_counts += counts

    fig, ax = plt.subplots(figsize=(11, 6))

    ax.bar(
        range(10),
        class_counts,
    )

    ax.set_xticks(range(10))
    ax.set_xticklabels(CLASS_NAMES)

    ax.set_xlabel("Character Class")
    ax.set_ylabel("Number of Images")

    ax.set_title(
        "KMNIST Training Set Class Distribution"
    )

    ax.grid(
        axis="y",
        alpha=0.3,
    )

    plt.tight_layout()

    fig.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

    # Print class statistics.
    print("\nClass distribution:")

    for label, count in enumerate(class_counts):

        print(
            f"Class {label} "
            f"({CLASS_NAMES[label]}): {count}"
        )

    print("\nTotal training samples:", class_counts.sum())


# --------------------------------------------------
# Main execution
# --------------------------------------------------

if __name__ == "__main__":

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("Loading KMNIST dataset...")

    train_loader, validation_loader, test_loader = (
        create_dataloaders()
    )

    print("\nDataset information:")
    print("Training samples:", len(train_loader.dataset))
    print("Validation samples:", len(validation_loader.dataset))
    print("Test samples:", len(test_loader.dataset))

    # Generate dataset sample visualization.
    plot_dataset_samples(
        train_loader,
        RESULTS_DIR / "dataset_samples.png",
    )

    # Generate class distribution visualization.
    plot_class_distribution(
        train_loader,
        RESULTS_DIR / "class_distribution.png",
    )

    print("\nAll dataset visualizations generated successfully.")
