import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from matplotlib import font_manager
from PIL import Image
from torchvision import transforms

try:
    from src.dataset import create_dataloaders
    from src.model_modified import ModifiedCNN
except ModuleNotFoundError:
    from dataset import create_dataloaders
    from model_modified import ModifiedCNN


# --------------------------------------------------
# Project and inference configuration
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"

CHECKPOINT_PATH = MODELS_DIR / "modified_model.pth"
RANDOM_SEED = 42
BATCH_SIZE = 64
DEVICE = torch.device("cpu")

CLASS_NAMES = [
    "お", "き", "す", "つ", "な",
    "は", "ま", "や", "れ", "を",
]

# Register Windows Japanese font if available.
JAPANESE_FONT = Path(r"C:\Windows\Fonts\msgothic.ttc")
if JAPANESE_FONT.exists():
    font_manager.fontManager.addfont(str(JAPANESE_FONT))
    plt.rcParams["font.family"] = font_manager.FontProperties(
        fname=str(JAPANESE_FONT)
    ).get_name()


# --------------------------------------------------
# Model loading and preprocessing
# --------------------------------------------------

def load_trained_model(checkpoint_path=CHECKPOINT_PATH, device=DEVICE):
    """Load the trained ModifiedCNN checkpoint for inference."""
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    model = ModifiedCNN(num_classes=10)
    state_dict = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=True,
    )
    model.load_state_dict(state_dict)
    model = model.to(device)
    model.eval()
    return model


def preprocess_image_file(image_path):
    """
    Load an image file and apply the same preprocessing used during training:
    grayscale conversion, 28x28 sizing, and ToTensor() scaling to [0, 1].
    """
    path = Path(image_path)
    if not path.exists():
        raise FileNotFoundError(f"Image file not found: {path}")

    image = Image.open(path).convert("L")
    if image.size != (28, 28):
        image = image.resize((28, 28), Image.Resampling.BILINEAR)

    transform = transforms.ToTensor()
    tensor = transform(image)  # Shape: (1, 28, 28), values in [0, 1]
    return tensor


# --------------------------------------------------
# Prediction helpers
# --------------------------------------------------

def predict_tensor(model, image_tensor, device=DEVICE):
    """
    Run inference on a single (1, 28, 28) tensor and return
    (predicted_label, confidence, probabilities).
    """
    input_batch = image_tensor.unsqueeze(0).to(device)

    with torch.no_grad():
        logits = model(input_batch)
        probabilities = torch.softmax(logits, dim=1).squeeze(0)

    confidence, predicted_idx = torch.max(probabilities, dim=0)
    return predicted_idx.item(), confidence.item(), probabilities.cpu().numpy()


def format_class(label):
    """Format a numeric class label with its Kuzushiji hiragana character."""
    return f"{label} ({CLASS_NAMES[label]})"


def predict_test_index(model, test_dataset, index, device=DEVICE):
    """Predict a single sample from the KMNIST test dataset by index."""
    if index < 0 or index >= len(test_dataset):
        raise IndexError(
            f"Test index {index} out of range (valid: 0 to {len(test_dataset) - 1})."
        )

    image_tensor, actual_label = test_dataset[index]
    pred_label, confidence, _ = predict_tensor(model, image_tensor, device=device)

    status = "Correct" if pred_label == actual_label else "Incorrect"
    print(f"Test Image Index: {index}")
    print(f"Predicted Class:  {format_class(pred_label)}")
    print(f"Actual Class:     {format_class(actual_label)}")
    print(f"Confidence:       {confidence * 100:.2f}%")
    print(f"Result:           {status}")

    return {
        "index": index,
        "image": image_tensor.squeeze(0).numpy(),
        "predicted": pred_label,
        "actual": actual_label,
        "confidence": confidence,
    }


def predict_image_path(model, image_path, device=DEVICE):
    """Predict a single image from a file path."""
    image_tensor = preprocess_image_file(image_path)
    pred_label, confidence, _ = predict_tensor(model, image_tensor, device=device)

    print(f"Image Path:      {image_path}")
    print(f"Predicted Class: {format_class(pred_label)}")
    print("Actual Class:    N/A (external image)")
    print(f"Confidence:      {confidence * 100:.2f}%")

    return {
        "path": str(image_path),
        "image": image_tensor.squeeze(0).numpy(),
        "predicted": pred_label,
        "actual": None,
        "confidence": confidence,
    }


# --------------------------------------------------
# Multi-sample demonstration and visualization
# --------------------------------------------------

def save_prediction_grid(samples, output_path):
    """Save a 2x5 grid of test predictions with confidence and labels."""
    num_samples = len(samples)
    cols = 5
    rows = (num_samples + cols - 1) // cols

    fig, axes = plt.subplots(rows, cols, figsize=(15, 4.1 * rows))
    axes_flat = axes.flat if num_samples > 1 else [axes]

    for ax, sample in zip(axes_flat, samples):
        ax.imshow(sample["image"], cmap="gray")

        pred = sample["predicted"]
        actual = sample["actual"]
        conf = sample["confidence"] * 100

        if actual is not None:
            is_correct = pred == actual
            title_color = "green" if is_correct else "red"
            title = (
                f"Idx #{sample['index']}\n"
                f"Pred: {format_class(pred)} ({conf:.1f}%)\n"
                f"Actual: {format_class(actual)}"
            )
        else:
            title_color = "black"
            title = f"Pred: {format_class(pred)}\nConf: {conf:.1f}%"

        ax.set_title(title, fontsize=10, color=title_color, pad=8)
        ax.axis("off")

    for ax in list(axes_flat)[num_samples:]:
        ax.axis("off")

    fig.suptitle(
        "ModifiedCNN Predictions on KMNIST Test Samples",
        fontsize=15,
        y=0.98,
    )
    fig.subplots_adjust(top=0.83, hspace=0.46, wspace=0.14)

    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"\nPrediction visualization saved: {output_path}")


def demonstrate_multiple_samples(
    model,
    test_dataset,
    indices,
    output_path,
    device=DEVICE,
):
    """Run predictions on multiple test samples and save a visual grid."""
    print("=" * 72)
    print(f"ModifiedCNN Predictions on {len(indices)} KMNIST Test Samples")
    print("=" * 72)
    print(
        f"{'Index':>6} | {'Predicted':<12} | {'Actual':<12} | "
        f"{'Confidence':>10} | {'Status'}"
    )
    print("-" * 72)

    samples = []
    correct_count = 0

    for idx in indices:
        image_tensor, actual_label = test_dataset[idx]
        pred_label, confidence, _ = predict_tensor(
            model,
            image_tensor,
            device=device,
        )

        is_correct = pred_label == actual_label
        if is_correct:
            correct_count += 1
        status = "Correct" if is_correct else "Incorrect"

        print(
            f"{idx:>6} | {format_class(pred_label):<12} | "
            f"{format_class(actual_label):<12} | "
            f"{confidence * 100:>9.2f}% | {status}"
        )

        samples.append(
            {
                "index": idx,
                "image": image_tensor.squeeze(0).numpy(),
                "predicted": pred_label,
                "actual": actual_label,
                "confidence": confidence,
            }
        )

    print("=" * 72)
    print(
        f"Sample Accuracy: {correct_count}/{len(indices)} "
        f"({correct_count / len(indices) * 100:.2f}%)"
    )

    save_prediction_grid(samples, output_path)
    return samples


# --------------------------------------------------
# CLI entry point
# --------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(
        description="Predict KMNIST character classes using the trained ModifiedCNN."
    )
    parser.add_argument(
        "--index",
        type=int,
        default=None,
        help="Index of a single KMNIST test image (0 to 9999).",
    )
    parser.add_argument(
        "--image",
        type=str,
        default=None,
        help="Path to an external image file to classify.",
    )
    parser.add_argument(
        "--num-samples",
        type=int,
        default=10,
        help="Number of test samples to display in multi-sample mode (default: 10).",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    model = load_trained_model(CHECKPOINT_PATH, device=DEVICE)

    if args.image is not None:
        predict_image_path(model, args.image, device=DEVICE)
        return

    _, _, test_loader = create_dataloaders(
        data_dir=DATA_DIR,
        batch_size=BATCH_SIZE,
        random_seed=RANDOM_SEED,
    )
    test_dataset = test_loader.dataset

    if args.index is not None:
        predict_test_index(model, test_dataset, args.index, device=DEVICE)
        return

    # Default mode: demonstrate predictions on multiple test samples
    # and save results/prediction_examples.png.
    sample_indices = list(range(args.num_samples))
    demonstrate_multiple_samples(
        model=model,
        test_dataset=test_dataset,
        indices=sample_indices,
        output_path=RESULTS_DIR / "prediction_examples.png",
        device=DEVICE,
    )


if __name__ == "__main__":
    main()
