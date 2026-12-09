
import torch
import matplotlib.pyplot as plt


def validate_images(images):
    """
    Check that image batches have the expected shape
    and pixel values.
    """

    if images.ndim != 4:
        raise ValueError(
            "Expected image shape [batch, channels, height, width]"
        )

    if images.shape[1:] != (1, 28, 28):
        raise ValueError(
            f"Unexpected image dimensions: {images.shape[1:]}"
        )

    if images.min() < 0 or images.max() > 1:
        raise ValueError(
            "Pixel values must be between 0 and 1."
        )

    return True


def display_image(image, label=None):
    """
    Display one KMNIST image.
    """

    if image.ndim == 3:
        image = image.squeeze(0)

    plt.imshow(image, cmap="gray")
    plt.axis("off")

    if label is not None:
        plt.title(f"Class: {label}")

    plt.show()


if __name__ == "__main__":
    sample_images = torch.rand(4, 1, 28, 28)

    print("Validation result:", validate_images(sample_images))
    print("Image batch shape:", sample_images.shape)
