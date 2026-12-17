from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from matplotlib import font_manager
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)

try:
    from src.dataset import create_dataloaders
    from src.model_baseline import BaselineCNN
    from src.model_modified import ModifiedCNN
except ModuleNotFoundError:
    from dataset import create_dataloaders
    from model_baseline import BaselineCNN
    from model_modified import ModifiedCNN


# --------------------------------------------------
# Project and evaluation configuration
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"

RANDOM_SEED = 42
BATCH_SIZE = 64
DEVICE = torch.device("cpu")

CLASS_NAMES = [
    "お", "き", "す", "つ", "な",
    "は", "ま", "や", "れ", "を",
]

CLASS_LABELS = [
    f"{idx} ({char})" for idx, char in enumerate(CLASS_NAMES)
]

# Register Windows Japanese font if available.
JAPANESE_FONT = Path(r"C:\Windows\Fonts\msgothic.ttc")
if JAPANESE_FONT.exists():
    font_manager.fontManager.addfont(str(JAPANESE_FONT))
    plt.rcParams["font.family"] = font_manager.FontProperties(
        fname=str(JAPANESE_FONT)
    ).get_name()


# --------------------------------------------------
# Model evaluation helper
# --------------------------------------------------

def evaluate_model(model, checkpoint_path, test_loader, device=DEVICE):
    """
    Load a saved checkpoint and evaluate the model on the untouched
    KMNIST test dataset without gradient tracking.
    """
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    state_dict = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=True,
    )
    model.load_state_dict(state_dict)
    model = model.to(device)
    model.eval()

    criterion = nn.CrossEntropyLoss()

    running_loss = 0.0
    total_samples = 0
    all_labels = []
    all_predictions = []

    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)

            batch_size = images.size(0)
            running_loss += loss.item() * batch_size
            total_samples += batch_size

            predictions = outputs.argmax(dim=1)

            all_labels.extend(labels.cpu().numpy())
            all_predictions.extend(predictions.cpu().numpy())

    y_true = np.array(all_labels)
    y_pred = np.array(all_predictions)

    test_loss = running_loss / total_samples
    accuracy = accuracy_score(y_true, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        average="macro",
        zero_division=0,
    )

    cm = confusion_matrix(y_true, y_pred)
    report = classification_report(
        y_true,
        y_pred,
        target_names=CLASS_LABELS,
        digits=4,
        zero_division=0,
    )

    return {
        "test_loss": test_loss,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "confusion_matrix": cm,
        "classification_report": report,
        "num_samples": total_samples,
    }


# --------------------------------------------------
# Visualization: Confusion matrices
# --------------------------------------------------

def plot_confusion_matrices(results_dict, output_path):
    """
    Plot separate confusion matrices for BaselineCNN and ModifiedCNN
    side by side and save the figure.
    """
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))

    for ax, (model_name, metrics) in zip(axes, results_dict.items()):
        cm = metrics["confusion_matrix"]
        im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

        ax.set_title(
            f"{model_name}\n(Test Acc: {metrics['accuracy'] * 100:.2f}%)",
            fontsize=13,
        )
        ax.set_xlabel("Predicted Label", fontsize=11)
        ax.set_ylabel("True Label", fontsize=11)

        tick_positions = np.arange(len(CLASS_NAMES))
        ax.set_xticks(tick_positions)
        ax.set_yticks(tick_positions)
        ax.set_xticklabels(CLASS_NAMES, fontsize=10)
        ax.set_yticklabels(CLASS_NAMES, fontsize=10)

        threshold = cm.max() / 2.0
        for row in range(cm.shape[0]):
            for col in range(cm.shape[1]):
                value = cm[row, col]
                text_color = "white" if value > threshold else "black"
                ax.text(
                    col,
                    row,
                    f"{value}",
                    ha="center",
                    va="center",
                    color=text_color,
                    fontsize=8,
                )

    fig.suptitle(
        "KMNIST Test Set Confusion Matrices (10,000 Images)",
        fontsize=15,
    )
    plt.tight_layout()

    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print("Confusion matrices saved:", output_path)


# --------------------------------------------------
# Save classification reports
# --------------------------------------------------

def save_classification_reports(results_dict, output_path):
    """Write detailed classification reports and summary comparison to disk."""
    lines = [
        "KMNIST Test Set Evaluation Reports",
        "=" * 72,
        "",
    ]

    for model_name, metrics in results_dict.items():
        lines.append(f"Model: {model_name}")
        lines.append("-" * 72)
        lines.append(f"Test Samples: {metrics['num_samples']}")
        lines.append(f"Test Loss:    {metrics['test_loss']:.4f}")
        lines.append(f"Accuracy:     {metrics['accuracy'] * 100:.2f}%")
        lines.append(f"Precision:    {metrics['precision'] * 100:.2f}% (macro)")
        lines.append(f"Recall:       {metrics['recall'] * 100:.2f}% (macro)")
        lines.append(f"F1-Score:     {metrics['f1_score'] * 100:.2f}% (macro)")
        lines.append("")
        lines.append(metrics["classification_report"])
        lines.append("=" * 72)
        lines.append("")

    output_path.write_text("\n".join(lines), encoding="utf-8")
    print("Classification reports saved:", output_path)


# --------------------------------------------------
# Comparison summary table
# --------------------------------------------------

def print_comparison(results_dict):
    """Print a side-by-side comparison of evaluation metrics."""
    print("\n" + "=" * 78)
    print("Model Evaluation Comparison (Untouched KMNIST Test Set: 10,000 images)")
    print("=" * 78)
    print(
        f"{'Model':<16} | {'Test Loss':>10} | {'Accuracy':>10} | "
        f"{'Precision':>10} | {'Recall':>10} | {'F1-Score':>10}"
    )
    print("-" * 78)

    for model_name, metrics in results_dict.items():
        print(
            f"{model_name:<16} | "
            f"{metrics['test_loss']:>10.4f} | "
            f"{metrics['accuracy'] * 100:>9.2f}% | "
            f"{metrics['precision'] * 100:>9.2f}% | "
            f"{metrics['recall'] * 100:>9.2f}% | "
            f"{metrics['f1_score'] * 100:>9.2f}%"
        )

    print("=" * 78)

    baseline = results_dict["BaselineCNN"]
    modified = results_dict["ModifiedCNN"]

    loss_diff = modified["test_loss"] - baseline["test_loss"]
    acc_diff = (modified["accuracy"] - baseline["accuracy"]) * 100
    f1_diff = (modified["f1_score"] - baseline["f1_score"]) * 100

    print(
        f"Difference (ModifiedCNN - BaselineCNN): "
        f"Loss {loss_diff:+.4f} | Accuracy {acc_diff:+.2f}% | F1 {f1_diff:+.2f}%"
    )
    print("=" * 78 + "\n")


# --------------------------------------------------
# Main execution
# --------------------------------------------------

def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading KMNIST test dataset...")
    _, _, test_loader = create_dataloaders(
        data_dir=DATA_DIR,
        batch_size=BATCH_SIZE,
        random_seed=RANDOM_SEED,
    )
    print(f"Test samples: {len(test_loader.dataset)}")
    print(f"Device:       {DEVICE}\n")

    models_to_evaluate = [
        ("BaselineCNN", BaselineCNN(num_classes=10), MODELS_DIR / "baseline_model.pth"),
        ("ModifiedCNN", ModifiedCNN(num_classes=10), MODELS_DIR / "modified_model.pth"),
    ]

    results = {}

    for model_name, model, checkpoint_path in models_to_evaluate:
        print(f"Evaluating {model_name} from {checkpoint_path.name}...")
        results[model_name] = evaluate_model(
            model=model,
            checkpoint_path=checkpoint_path,
            test_loader=test_loader,
            device=DEVICE,
        )

    print_comparison(results)

    plot_confusion_matrices(
        results,
        RESULTS_DIR / "confusion_matrices.png",
    )

    save_classification_reports(
        results,
        RESULTS_DIR / "classification_reports.txt",
    )


if __name__ == "__main__":
    main()
