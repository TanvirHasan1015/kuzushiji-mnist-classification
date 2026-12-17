import csv
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from matplotlib import font_manager
from sklearn.metrics import (
    accuracy_score,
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
# Project configuration
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"

BASELINE_CHECKPOINT = MODELS_DIR / "baseline_model.pth"
MODIFIED_CHECKPOINT = MODELS_DIR / "modified_model.pth"

RANDOM_SEED = 42
BATCH_SIZE = 64
LEARNING_RATE = 0.001
NUM_EPOCHS = 5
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
# Exact recorded training history from completed src/train.py run
# (Seed 42, Adam lr=0.001, batch_size=64, 5 epochs, CPU)
# Note: src/train.py printed these epoch metrics to stdout without
# writing a separate history file; values below are transcribed verbatim.
# --------------------------------------------------

RECORDED_TRAINING_HISTORY = {
    "BaselineCNN": {
        "epochs": [1, 2, 3, 4, 5],
        "train_loss": [0.6844, 0.4187, 0.3231, 0.2779, 0.2479],
        "train_acc": [79.69, 87.77, 90.59, 91.92, 92.77],
        "val_loss": [0.5114, 0.3745, 0.3078, 0.2805, 0.2719],
        "val_acc": [85.02, 89.13, 90.97, 91.78, 92.17],
        "best_epoch": 5,
        "training_time_sec": 105.11,
    },
    "ModifiedCNN": {
        "epochs": [1, 2, 3, 4, 5],
        "train_loss": [0.5832, 0.2566, 0.2007, 0.1701, 0.1498],
        "train_acc": [82.38, 92.37, 94.09, 94.92, 95.47],
        "val_loss": [0.3234, 0.2492, 0.1987, 0.1739, 0.1698],
        "val_acc": [90.08, 92.22, 94.10, 94.68, 94.77],
        "best_epoch": 5,
        "training_time_sec": 112.16,
    },
}


# --------------------------------------------------
# Model loading and evaluation helpers
# --------------------------------------------------

def format_class(label):
    """Format a numeric class label with its Kuzushiji hiragana character."""
    return f"{label} ({CLASS_NAMES[label]})"


def count_parameters(model):
    """Count total trainable parameters programmatically."""
    return sum(param.numel() for param in model.parameters())


def load_checkpoint(model, checkpoint_path, device=DEVICE):
    """Load saved weights into model without retraining."""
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
    return model


def evaluate_loader(model, data_loader, device=DEVICE):
    """Evaluate a loaded model on a DataLoader and collect predictions."""
    criterion = nn.CrossEntropyLoss()
    running_loss = 0.0
    total_samples = 0

    all_labels = []
    all_preds = []
    all_confs = []

    with torch.no_grad():
        for images, labels in data_loader:
            images = images.to(device)
            labels = labels.to(device)

            logits = model(images)
            loss = criterion(logits, labels)

            probs = torch.softmax(logits, dim=1)
            confs, preds = torch.max(probs, dim=1)

            batch_size = images.size(0)
            running_loss += loss.item() * batch_size
            total_samples += batch_size

            all_labels.extend(labels.cpu().numpy())
            all_preds.extend(preds.cpu().numpy())
            all_confs.extend(confs.cpu().numpy())

    y_true = np.array(all_labels)
    y_pred = np.array(all_preds)
    confidences = np.array(all_confs)

    avg_loss = running_loss / total_samples
    accuracy = accuracy_score(y_true, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        average="macro",
        zero_division=0,
    )

    return {
        "loss": avg_loss,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "y_true": y_true,
        "y_pred": y_pred,
        "confidences": confidences,
        "num_samples": total_samples,
    }


# --------------------------------------------------
# 1. Learning curves (from exact recorded training log)
# --------------------------------------------------

def plot_learning_curves(history, output_path):
    """Plot training and validation loss and accuracy curves for both models."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

    styles = {
        "BaselineCNN": {"color": "#1f77b4", "marker": "o"},
        "ModifiedCNN": {"color": "#d62728", "marker": "s"},
    }

    # Loss subplot
    ax_loss = axes[0]
    for model_name, data in history.items():
        st = styles[model_name]
        ax_loss.plot(
            data["epochs"],
            data["train_loss"],
            linestyle="--",
            color=st["color"],
            marker=st["marker"],
            label=f"{model_name} Train",
        )
        ax_loss.plot(
            data["epochs"],
            data["val_loss"],
            linestyle="-",
            linewidth=2.2,
            color=st["color"],
            marker=st["marker"],
            label=f"{model_name} Val",
        )

    ax_loss.set_title("Training & Validation Loss", fontsize=13)
    ax_loss.set_xlabel("Epoch", fontsize=11)
    ax_loss.set_ylabel("Cross-Entropy Loss", fontsize=11)
    ax_loss.set_xticks([1, 2, 3, 4, 5])
    ax_loss.grid(True, alpha=0.3)
    ax_loss.legend()

    # Accuracy subplot
    ax_acc = axes[1]
    for model_name, data in history.items():
        st = styles[model_name]
        ax_acc.plot(
            data["epochs"],
            data["train_acc"],
            linestyle="--",
            color=st["color"],
            marker=st["marker"],
            label=f"{model_name} Train",
        )
        ax_acc.plot(
            data["epochs"],
            data["val_acc"],
            linestyle="-",
            linewidth=2.2,
            color=st["color"],
            marker=st["marker"],
            label=f"{model_name} Val",
        )

    ax_acc.set_title("Training & Validation Accuracy", fontsize=13)
    ax_acc.set_xlabel("Epoch", fontsize=11)
    ax_acc.set_ylabel("Accuracy (%)", fontsize=11)
    ax_acc.set_xticks([1, 2, 3, 4, 5])
    ax_acc.grid(True, alpha=0.3)
    ax_acc.legend()

    fig.suptitle(
        "KMNIST Learning Curves: BaselineCNN vs ModifiedCNN (5 Epochs, Adam lr=0.001)",
        fontsize=14,
    )
    plt.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print("Learning curves saved:", output_path)


# --------------------------------------------------
# 2. Learned convolution filter visualization
# --------------------------------------------------

def plot_learned_filters(baseline_model, modified_model, output_path):
    """Visualize actual learned 3x3 conv1 filters from both trained models."""
    base_weights = baseline_model.conv1.weight.detach().cpu().numpy()  # (8, 1, 3, 3)
    mod_weights = modified_model.conv1.weight.detach().cpu().numpy()   # (8, 1, 3, 3)

    vmax = max(np.abs(base_weights).max(), np.abs(mod_weights).max())
    vmin = -vmax

    fig, axes = plt.subplots(2, 8, figsize=(16, 4.8))

    rows = [
        ("BaselineCNN conv1", base_weights),
        ("ModifiedCNN conv1", mod_weights),
    ]

    for row_idx, (row_label, weights) in enumerate(rows):
        for col_idx in range(8):
            ax = axes[row_idx, col_idx]
            kernel = weights[col_idx, 0]
            im = ax.imshow(kernel, cmap="RdBu_r", vmin=vmin, vmax=vmax)
            ax.set_title(f"Filter {col_idx + 1}", fontsize=10)
            ax.set_xticks([])
            ax.set_yticks([])

            if col_idx == 0:
                ax.set_ylabel(row_label, fontsize=11, fontweight="bold")

    fig.subplots_adjust(right=0.92, top=0.84, hspace=0.35, wspace=0.15)
    cbar_ax = fig.add_axes([0.935, 0.15, 0.015, 0.68])
    cbar = fig.colorbar(im, cax=cbar_ax)
    cbar.set_label("Filter Weight Value", fontsize=10)

    fig.suptitle(
        "Learned First-Layer 3×3 Convolution Filters (Saved Checkpoints)",
        fontsize=14,
    )
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print("Learned filters saved:", output_path)


# --------------------------------------------------
# 3. Trained ModifiedCNN feature maps
# --------------------------------------------------

def plot_trained_feature_maps(modified_model, test_dataset, output_path, sample_index=1):
    """
    Visualize actual intermediate activations (conv1+ReLU and conv2+ReLU)
    of the trained ModifiedCNN on a real KMNIST test image.
    """
    image_tensor, actual_label = test_dataset[sample_index]
    input_batch = image_tensor.unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        conv1_act = modified_model.relu(modified_model.conv1(input_batch))
        pool1_act = modified_model.pool(conv1_act)
        conv2_act = modified_model.relu(modified_model.conv2(pool1_act))
        pool2_act = modified_model.pool(conv2_act)
        logits = modified_model.fc(torch.flatten(pool2_act, start_dim=1))
        probs = torch.softmax(logits, dim=1).squeeze(0)
        conf, pred_idx = torch.max(probs, dim=0)

    conv1_maps = conv1_act.squeeze(0).cpu().numpy()  # (8, 28, 28)
    conv2_maps = conv2_act.squeeze(0).cpu().numpy()  # (16, 14, 14)

    fig = plt.figure(figsize=(16, 8.5))
    gs = fig.add_gridspec(3, 9, wspace=0.2, hspace=0.35)

    # Input image in top-left cell
    ax_in = fig.add_subplot(gs[0, 0])
    ax_in.imshow(image_tensor.squeeze(0).numpy(), cmap="gray")
    ax_in.set_title(
        f"Input #{sample_index}\nTrue: {format_class(actual_label)}\n"
        f"Pred: {format_class(pred_idx.item())} ({conf.item() * 100:.1f}%)",
        fontsize=9,
    )
    ax_in.axis("off")

    # Row 0, cols 1..8: 8 conv1 feature maps (28x28)
    for i in range(8):
        ax = fig.add_subplot(gs[0, i + 1])
        ax.imshow(conv1_maps[i], cmap="viridis")
        ax.set_title(f"Conv1 F{i + 1}", fontsize=9)
        ax.axis("off")

    # Row 1 & Row 2, cols 1..8: 16 conv2 feature maps (14x14)
    for i in range(16):
        row = 1 + (i // 8)
        col = 1 + (i % 8)
        ax = fig.add_subplot(gs[row, col])
        ax.imshow(conv2_maps[i], cmap="viridis")
        ax.set_title(f"Conv2 F{i + 1}", fontsize=9)
        ax.axis("off")

    # Row labels in col 0 for rows 1 and 2
    for row_idx, text in [
        (1, "Conv2 + ReLU\nFilters 1–8\n(14×14)"),
        (2, "Conv2 + ReLU\nFilters 9–16\n(14×14)"),
    ]:
        ax_lbl = fig.add_subplot(gs[row_idx, 0])
        ax_lbl.text(
            0.5,
            0.5,
            text,
            ha="center",
            va="center",
            fontsize=10,
            fontweight="bold",
        )
        ax_lbl.axis("off")

    fig.suptitle(
        "Trained ModifiedCNN Feature Maps on Real KMNIST Test Image",
        fontsize=15,
    )
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print("Trained feature maps saved:", output_path)


# --------------------------------------------------
# 4 & 5. Misclassified character analysis
# --------------------------------------------------

def analyze_misclassifications(
    test_dataset,
    eval_results,
    image_output_path,
    report_output_path,
    num_display=10,
):
    """
    Identify actual misclassified test images from ModifiedCNN, save a visual
    grid of the highest-confidence misclassifications, and write a full
    misclassification and confusion-pair analysis report.
    """
    y_true = eval_results["y_true"]
    y_pred = eval_results["y_pred"]
    confs = eval_results["confidences"]

    mis_indices = np.where(y_true != y_pred)[0]
    total_samples = len(y_true)
    total_errors = len(mis_indices)
    error_rate = total_errors / total_samples

    # Sort misclassifications by descending model confidence to surface
    # the strongest actual ambiguities.
    sorted_mis = sorted(
        mis_indices,
        key=lambda idx: confs[idx],
        reverse=True,
    )

    # Visualize top num_display misclassified samples.
    selected = sorted_mis[:num_display]
    fig, axes = plt.subplots(2, 5, figsize=(15, 8.2))

    for ax, idx in zip(axes.flat, selected):
        image_tensor, actual_label = test_dataset[int(idx)]
        pred_label = int(y_pred[idx])
        conf_pct = float(confs[idx]) * 100.0

        ax.imshow(image_tensor.squeeze(0).numpy(), cmap="gray")
        ax.set_title(
            f"Test #{int(idx)}\n"
            f"True: {format_class(actual_label)}\n"
            f"Pred: {format_class(pred_label)} ({conf_pct:.1f}%)",
            fontsize=10,
            color="#b22222",
            pad=8,
        )
        ax.axis("off")

    fig.suptitle(
        "ModifiedCNN: Highest-Confidence Misclassified KMNIST Test Characters",
        fontsize=14,
        y=0.98,
    )
    fig.subplots_adjust(top=0.83, hspace=0.46, wspace=0.14)
    fig.savefig(image_output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Misclassified examples saved:", image_output_path)

    # Per-class error breakdown
    cm = confusion_matrix(y_true, y_pred)
    confusion_pairs = Counter()
    for idx in mis_indices:
        confusion_pairs[(int(y_true[idx]), int(y_pred[idx]))] += 1

    lines = [
        "ModifiedCNN Misclassification Analysis (Untouched KMNIST Test Set)",
        "=" * 74,
        f"Total Test Samples:      {total_samples}",
        f"Correct Predictions:     {total_samples - total_errors} ({(1.0 - error_rate) * 100:.2f}%)",
        f"Misclassified Samples:   {total_errors} ({error_rate * 100:.2f}%)",
        "",
        "Per-Class Error Summary",
        "-" * 74,
        f"{'Class':<12} | {'Total':>6} | {'Errors':>6} | {'Error Rate':>10} | Most Frequent Wrong Prediction",
        "-" * 74,
    ]

    for cls_idx in range(len(CLASS_NAMES)):
        row = cm[cls_idx].copy()
        cls_total = int(row.sum())
        cls_correct = int(row[cls_idx])
        cls_errors = cls_total - cls_correct
        row[cls_idx] = -1
        top_wrong_cls = int(np.argmax(row))
        top_wrong_cnt = int(row[top_wrong_cls])
        lines.append(
            f"{format_class(cls_idx):<12} | {cls_total:>6} | {cls_errors:>6} | "
            f"{(cls_errors / cls_total) * 100:>9.2f}% | "
            f"{format_class(top_wrong_cls)} ({top_wrong_cnt})"
        )

    lines.extend(
        [
            "",
            "Top 15 Most Frequent Confusion Pairs (True -> Predicted)",
            "-" * 74,
            f"{'Rank':>4} | {'True Class':<12} | {'Predicted':<12} | {'Count':>6} | {'% of Errors':>11}",
            "-" * 74,
        ]
    )

    for rank, ((true_c, pred_c), cnt) in enumerate(
        confusion_pairs.most_common(15), start=1
    ):
        lines.append(
            f"{rank:>4} | {format_class(true_c):<12} | {format_class(pred_c):<12} | "
            f"{cnt:>6} | {(cnt / total_errors) * 100:>10.2f}%"
        )

    lines.extend(
        [
            "",
            f"Top {num_display} Highest-Confidence Misclassified Test Samples",
            "-" * 74,
            f"{'Test Idx':>8} | {'True Class':<12} | {'Predicted':<12} | {'Confidence':>10}",
            "-" * 74,
        ]
    )

    for idx in selected:
        lines.append(
            f"{int(idx):>8} | {format_class(int(y_true[idx])):<12} | "
            f"{format_class(int(y_pred[idx])):<12} | "
            f"{float(confs[idx]) * 100:>9.2f}%"
        )

    lines.append("=" * 74)

    report_output_path.write_text("\n".join(lines), encoding="utf-8")
    print("Misclassification analysis saved:", report_output_path)

    return total_errors, confusion_pairs.most_common(5)


# --------------------------------------------------
# 6. Structured experiments.csv
# --------------------------------------------------

def save_experiments_csv(rows, output_path):
    """Write controlled architecture comparison experiments to CSV."""
    fieldnames = [
        "experiment_id",
        "model_name",
        "architecture",
        "parameters",
        "optimizer",
        "learning_rate",
        "batch_size",
        "epochs",
        "random_seed",
        "device",
        "train_samples",
        "val_samples",
        "test_samples",
        "best_epoch",
        "best_val_loss",
        "best_val_accuracy",
        "test_loss",
        "test_accuracy",
        "test_precision_macro",
        "test_recall_macro",
        "test_f1_macro",
        "training_time_sec",
        "checkpoint_path",
    ]

    with output_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print("Experiments CSV saved:", output_path)


# --------------------------------------------------
# Main execution
# --------------------------------------------------

def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading KMNIST splits (seed=42)...")
    train_loader, val_loader, test_loader = create_dataloaders(
        data_dir=DATA_DIR,
        batch_size=BATCH_SIZE,
        random_seed=RANDOM_SEED,
    )

    # Load existing trained checkpoints without retraining.
    baseline_model = load_checkpoint(
        BaselineCNN(num_classes=10),
        BASELINE_CHECKPOINT,
        device=DEVICE,
    )
    modified_model = load_checkpoint(
        ModifiedCNN(num_classes=10),
        MODIFIED_CHECKPOINT,
        device=DEVICE,
    )

    # Verify parameter counts programmatically.
    baseline_params = count_parameters(baseline_model)
    modified_params = count_parameters(modified_model)
    print(f"BaselineCNN parameters: {baseline_params}")
    print(f"ModifiedCNN parameters: {modified_params}")

    assert baseline_params == 15770, (
        f"Expected BaselineCNN to have 15770 parameters, got {baseline_params}"
    )
    assert modified_params == 9098, (
        f"Expected ModifiedCNN to have 9098 parameters, got {modified_params}"
    )

    # Evaluate both saved checkpoints on validation and test sets to verify metrics.
    print("\nEvaluating saved checkpoints on validation and test splits...")
    baseline_val = evaluate_loader(baseline_model, val_loader, device=DEVICE)
    modified_val = evaluate_loader(modified_model, val_loader, device=DEVICE)

    baseline_test = evaluate_loader(baseline_model, test_loader, device=DEVICE)
    modified_test = evaluate_loader(modified_model, test_loader, device=DEVICE)

    # 1. Learning curves
    plot_learning_curves(
        RECORDED_TRAINING_HISTORY,
        RESULTS_DIR / "learning_curves.png",
    )

    # 2. Learned filter visualizations
    plot_learned_filters(
        baseline_model,
        modified_model,
        RESULTS_DIR / "learned_filters.png",
    )

    # 3. Trained feature maps (preserving existing results/feature_maps.png)
    plot_trained_feature_maps(
        modified_model,
        test_loader.dataset,
        RESULTS_DIR / "trained_feature_maps.png",
        sample_index=1,
    )

    # 4 & 5. Misclassification visualization and report
    total_errors, top5_pairs = analyze_misclassifications(
        test_dataset=test_loader.dataset,
        eval_results=modified_test,
        image_output_path=RESULTS_DIR / "misclassified_examples.png",
        report_output_path=RESULTS_DIR / "misclassification_analysis.txt",
        num_display=10,
    )

    # 6. Controlled experiments CSV
    experiment_rows = [
        {
            "experiment_id": "exp_01_baseline",
            "model_name": "BaselineCNN",
            "architecture": "Conv(1->8,3x3,p=1)-ReLU-MaxPool(2x2)-FC(1568->10)",
            "parameters": baseline_params,
            "optimizer": "Adam",
            "learning_rate": LEARNING_RATE,
            "batch_size": BATCH_SIZE,
            "epochs": NUM_EPOCHS,
            "random_seed": RANDOM_SEED,
            "device": str(DEVICE),
            "train_samples": len(train_loader.dataset),
            "val_samples": len(val_loader.dataset),
            "test_samples": len(test_loader.dataset),
            "best_epoch": RECORDED_TRAINING_HISTORY["BaselineCNN"]["best_epoch"],
            "best_val_loss": f"{baseline_val['loss']:.4f}",
            "best_val_accuracy": f"{baseline_val['accuracy']:.4f}",
            "test_loss": f"{baseline_test['loss']:.4f}",
            "test_accuracy": f"{baseline_test['accuracy']:.4f}",
            "test_precision_macro": f"{baseline_test['precision']:.4f}",
            "test_recall_macro": f"{baseline_test['recall']:.4f}",
            "test_f1_macro": f"{baseline_test['f1_score']:.4f}",
            "training_time_sec": f"{RECORDED_TRAINING_HISTORY['BaselineCNN']['training_time_sec']:.2f}",
            "checkpoint_path": "models/baseline_model.pth",
        },
        {
            "experiment_id": "exp_02_modified",
            "model_name": "ModifiedCNN",
            "architecture": "Conv(1->8,3x3,p=1)-ReLU-MaxPool(2x2)-Conv(8->16,3x3,p=1)-ReLU-MaxPool(2x2)-FC(784->10)",
            "parameters": modified_params,
            "optimizer": "Adam",
            "learning_rate": LEARNING_RATE,
            "batch_size": BATCH_SIZE,
            "epochs": NUM_EPOCHS,
            "random_seed": RANDOM_SEED,
            "device": str(DEVICE),
            "train_samples": len(train_loader.dataset),
            "val_samples": len(val_loader.dataset),
            "test_samples": len(test_loader.dataset),
            "best_epoch": RECORDED_TRAINING_HISTORY["ModifiedCNN"]["best_epoch"],
            "best_val_loss": f"{modified_val['loss']:.4f}",
            "best_val_accuracy": f"{modified_val['accuracy']:.4f}",
            "test_loss": f"{modified_test['loss']:.4f}",
            "test_accuracy": f"{modified_test['accuracy']:.4f}",
            "test_precision_macro": f"{modified_test['precision']:.4f}",
            "test_recall_macro": f"{modified_test['recall']:.4f}",
            "test_f1_macro": f"{modified_test['f1_score']:.4f}",
            "training_time_sec": f"{RECORDED_TRAINING_HISTORY['ModifiedCNN']['training_time_sec']:.2f}",
            "checkpoint_path": "models/modified_model.pth",
        },
    ]

    save_experiments_csv(
        experiment_rows,
        RESULTS_DIR / "experiments.csv",
    )

    print("\nSummary:")
    print(
        f"  BaselineCNN -> Params: {baseline_params} | "
        f"Val Loss: {baseline_val['loss']:.4f} | Val Acc: {baseline_val['accuracy'] * 100:.2f}% | "
        f"Test Acc: {baseline_test['accuracy'] * 100:.2f}%"
    )
    print(
        f"  ModifiedCNN -> Params: {modified_params} | "
        f"Val Loss: {modified_val['loss']:.4f} | Val Acc: {modified_val['accuracy'] * 100:.2f}% | "
        f"Test Acc: {modified_test['accuracy'] * 100:.2f}%"
    )
    print(f"  ModifiedCNN total test misclassifications: {total_errors}/10000")
    print("  Top 5 confusion pairs (True -> Predicted):")
    for (t_cls, p_cls), cnt in top5_pairs:
        print(f"    {format_class(t_cls)} -> {format_class(p_cls)}: {cnt}")


if __name__ == "__main__":
    main()
