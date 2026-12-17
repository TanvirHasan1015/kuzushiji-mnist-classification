
from pathlib import Path

import torch
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms


def create_dataloaders(
    data_dir="data",
    batch_size=64,
    validation_ratio=0.1,
    random_seed=42,
):
    """
    Download KMNIST and create training, validation,
    and test DataLoaders.

    Dataset split:
        Training:   54,000 images
        Validation:  6,000 images
        Test:       10,000 images
    """

    # Convert images into tensors with pixel values in [0, 1].
    transform = transforms.ToTensor()

    # Load the official training dataset.
    full_train_dataset = datasets.KMNIST(
        root=str(Path(data_dir)),
        train=True,
        download=True,
        transform=transform,
    )

    # Load the official test dataset.
    test_dataset = datasets.KMNIST(
        root=str(Path(data_dir)),
        train=False,
        download=True,
        transform=transform,
    )

    # Calculate training and validation sizes.
    validation_size = int(
        len(full_train_dataset) * validation_ratio
    )

    training_size = (
        len(full_train_dataset) - validation_size
    )

    # Create a reproducible random split.
    generator = torch.Generator().manual_seed(random_seed)

    train_dataset, validation_dataset = random_split(
        full_train_dataset,
        [training_size, validation_size],
        generator=generator,
    )

    # Create DataLoaders.
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
    )

    validation_loader = DataLoader(
        validation_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    )

    return train_loader, validation_loader, test_loader


if __name__ == "__main__":

    train_loader, validation_loader, test_loader = (
        create_dataloaders()
    )

    print("Training samples:", len(train_loader.dataset))
    print("Validation samples:", len(validation_loader.dataset))
    print("Test samples:", len(test_loader.dataset))

    # Inspect one batch.
    images, labels = next(iter(train_loader))

    print("Batch image shape:", images.shape)
    print("Batch label shape:", labels.shape)

    print(
        "Pixel range:",
        images.min().item(),
        "to",
        images.max().item(),
    )
