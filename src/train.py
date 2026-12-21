import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

try:
    from src.dataset import create_dataloaders
    from src.model_baseline import BaselineCNN
    from src.model_modified import ModifiedCNN
except ModuleNotFoundError:
    from dataset import create_dataloaders
    from model_baseline import BaselineCNN
    from model_modified import ModifiedCNN


# --------------------------------------------------
# Project and training configuration
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"

RANDOM_SEED = 42
BATCH_SIZE = 64  #model receives a batch of 64 images.
LEARNING_RATE = 0.001
NUM_EPOCHS = 5
DEVICE = torch.device("cpu")


# --------------------------------------------------
# Reproducibility helper
# --------------------------------------------------

def set_seed(seed=42):
    """Set random seeds for reproducible training."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# --------------------------------------------------
# Single-epoch training and validation loops
# --------------------------------------------------

def train_one_epoch(model, train_loader, criterion, optimizer, device):
    """Run one custom training epoch and return average loss and accuracy."""
    model.train()

    running_loss = 0.0
    correct_predictions = 0
    total_samples = 0

    for images, labels in train_loader:
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        outputs = model(images)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        batch_size = images.size(0)
        running_loss += loss.item() * batch_size

        predictions = outputs.argmax(dim=1)
        correct_predictions += (predictions == labels).sum().item()
        total_samples += batch_size
#The loss function measures the difference between predictions and actual labels.

    epoch_loss = running_loss / total_samples
    epoch_accuracy = correct_predictions / total_samples

    return epoch_loss, epoch_accuracy


def validate_one_epoch(model, validation_loader, criterion, device):
    """Run one validation epoch without gradient tracking."""
    model.eval()

    running_loss = 0.0
    correct_predictions = 0
    total_samples = 0

    with torch.no_grad():
        for images, labels in validation_loader:
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)

            batch_size = images.size(0)
            running_loss += loss.item() * batch_size

            predictions = outputs.argmax(dim=1)
            correct_predictions += (predictions == labels).sum().item()
            total_samples += batch_size

    epoch_loss = running_loss / total_samples
    epoch_accuracy = correct_predictions / total_samples

    return epoch_loss, epoch_accuracy


# --------------------------------------------------
# Full model training routine
# --------------------------------------------------

def train_model(
    model_name,
    model,
    train_loader,
    validation_loader,
    checkpoint_path,
    num_epochs=NUM_EPOCHS,
    learning_rate=LEARNING_RATE,
    device=DEVICE,
):
    """
    Train a model using a custom PyTorch loop, validate after every epoch,
    and save the checkpoint with the lowest validation loss.
    """
    model = model.to(device)
    criterion = nn.CrossEntropyLoss() #Loss function
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    best_val_loss = float("inf")
    best_epoch = 0

    history = {
        "train_loss": [],
        "train_accuracy": [],
        "val_loss": [],
        "val_accuracy": [],
    }

    print("=" * 68)
    print(f"Training {model_name} on {device}")
    print("=" * 68)

    start_time = time.perf_counter()

    for epoch in range(1, num_epochs + 1):
        epoch_start = time.perf_counter()

        train_loss, train_acc = train_one_epoch(
            model=model,
            train_loader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
        )

        val_loss, val_acc = validate_one_epoch(
            model=model,
            validation_loader=validation_loader,
            criterion=criterion,
            device=device,
        )

        epoch_duration = time.perf_counter() - epoch_start

        history["train_loss"].append(train_loss)
        history["train_accuracy"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_accuracy"].append(val_acc)

        checkpoint_note = ""
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            torch.save(model.state_dict(), checkpoint_path)
            checkpoint_note = " [Best checkpoint saved]"

        print(
            f"Epoch [{epoch}/{num_epochs}] "
            f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc * 100:.2f}% | "
            f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc * 100:.2f}% | "
            f"Time: {epoch_duration:.2f}s{checkpoint_note}"
        )

    total_duration = time.perf_counter() - start_time

    print(
        f"\n{model_name} finished in {total_duration:.2f}s | "
        f"Best Val Loss: {best_val_loss:.4f} (Epoch {best_epoch})"
    )
    print(f"Best checkpoint path: {checkpoint_path}\n")

    return history, best_val_loss, total_duration


# --------------------------------------------------
# Main execution
# --------------------------------------------------

def main():
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading KMNIST dataset...")
    train_loader, validation_loader, _ = create_dataloaders(
        data_dir=DATA_DIR,
        batch_size=BATCH_SIZE,
        random_seed=RANDOM_SEED,
    )

    print(f"Training samples:   {len(train_loader.dataset)}")
    print(f"Validation samples: {len(validation_loader.dataset)}")
    print(f"Batch size:         {BATCH_SIZE}")
    print(f"Learning rate:      {LEARNING_RATE}")
    print(f"Epochs per model:   {NUM_EPOCHS}")
    print(f"Random seed:        {RANDOM_SEED}")
    print(f"Device:             {DEVICE}\n")

    overall_start = time.perf_counter()

    # Train BaselineCNN under identical seeded conditions.
    set_seed(RANDOM_SEED)
    baseline_model = BaselineCNN(num_classes=10)
    train_model(
        model_name="BaselineCNN",
        model=baseline_model,
        train_loader=train_loader,
        validation_loader=validation_loader,
        checkpoint_path=MODELS_DIR / "baseline_model.pth",
        num_epochs=NUM_EPOCHS,
        learning_rate=LEARNING_RATE,
        device=DEVICE,
    )

    # Train ModifiedCNN under identical seeded conditions.
    set_seed(RANDOM_SEED)
    modified_model = ModifiedCNN(num_classes=10)
    train_model(
        model_name="ModifiedCNN",
        model=modified_model,
        train_loader=train_loader,
        validation_loader=validation_loader,
        checkpoint_path=MODELS_DIR / "modified_model.pth",
        num_epochs=NUM_EPOCHS,
        learning_rate=LEARNING_RATE,
        device=DEVICE,
    )

    overall_duration = time.perf_counter() - overall_start
    print("=" * 68)
    print(f"All training completed in {overall_duration:.2f}s")
    print("=" * 68)


if __name__ == "__main__":
    main()
