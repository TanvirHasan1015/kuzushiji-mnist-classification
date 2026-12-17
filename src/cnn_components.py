
import numpy as np


# --------------------------------------------------
# 1. CONVOLUTION
# --------------------------------------------------

def convolution(image, filters, bias, stride=1, padding=0):
    """
    Perform a 2D convolution operation.

    image:   (channels, height, width)
    filters: (number_of_filters, channels, kernel_height, kernel_width)
    bias:    (number_of_filters,)
    """

    channels, height, width = image.shape
    num_filters, _, kernel_h, kernel_w = filters.shape

    padded_image = np.pad(
        image,
        ((0, 0), (padding, padding), (padding, padding)),
        mode="constant"
    )

    output_h = (height + 2 * padding - kernel_h) // stride + 1
    output_w = (width + 2 * padding - kernel_w) // stride + 1

    output = np.zeros((num_filters, output_h, output_w))

    for f in range(num_filters):
        for i in range(output_h):
            for j in range(output_w):

                h_start = i * stride
                w_start = j * stride

                region = padded_image[
                    :,
                    h_start:h_start + kernel_h,
                    w_start:w_start + kernel_w
                ]

                output[f, i, j] = (
                    np.sum(region * filters[f]) + bias[f]
                )

    return output


# --------------------------------------------------
# 2. RELU ACTIVATION
# --------------------------------------------------

def relu(x):
    """Replace negative values with zero."""
    return np.maximum(0, x)


# --------------------------------------------------
# 3. MAX POOLING
# --------------------------------------------------

def max_pooling(x, pool_size=2, stride=2):
    """Keep the maximum value from each pooling region."""

    channels, height, width = x.shape

    output_h = (height - pool_size) // stride + 1
    output_w = (width - pool_size) // stride + 1

    output = np.zeros((channels, output_h, output_w))

    for c in range(channels):
        for i in range(output_h):
            for j in range(output_w):

                h_start = i * stride
                w_start = j * stride

                region = x[
                    c,
                    h_start:h_start + pool_size,
                    w_start:w_start + pool_size
                ]

                output[c, i, j] = np.max(region)

    return output


# --------------------------------------------------
# 4. FLATTEN
# --------------------------------------------------

def flatten(x):
    """Convert feature maps into a one-dimensional vector."""
    return x.reshape(-1)


# --------------------------------------------------
# 5. FULLY CONNECTED LAYER
# --------------------------------------------------

def dense_layer(x, weights, bias):
    """Calculate weighted sums plus bias."""
    return np.dot(weights, x) + bias


# --------------------------------------------------
# 6. SOFTMAX
# --------------------------------------------------

def softmax(x):
    """Convert logits into probabilities."""

    shifted = x - np.max(x)
    exp_values = np.exp(shifted)

    return exp_values / np.sum(exp_values)


# --------------------------------------------------
# 7. CROSS-ENTROPY LOSS
# --------------------------------------------------

def cross_entropy_loss(probabilities, true_label):
    """Calculate loss for one classification example."""

    epsilon = 1e-12

    probability = np.clip(
        probabilities[true_label],
        epsilon,
        1.0
    )

    return -np.log(probability)


# --------------------------------------------------
# 8. COMPLETE MANUAL CNN FORWARD PASS
# --------------------------------------------------

def manual_cnn_forward(image, filters, conv_bias,
                       dense_weights, dense_bias,
                       true_label):

    # Convolution
    conv_output = convolution(
        image, filters, conv_bias, padding=1
    )

    # ReLU
    relu_output = relu(conv_output)

    # Max pooling
    pooled_output = max_pooling(relu_output)

    # Flatten
    flattened_output = flatten(pooled_output)

    # Fully connected layer
    logits = dense_layer(
        flattened_output, dense_weights, dense_bias
    )

    # Softmax
    probabilities = softmax(logits)

    # Loss
    loss = cross_entropy_loss(probabilities, true_label)

    return {
        "convolution": conv_output,
        "relu": relu_output,
        "pooling": pooled_output,
        "flatten": flattened_output,
        "logits": logits,
        "probabilities": probabilities,
        "loss": loss
    }
if __name__ == "__main__":

    print("Testing CNN components...")

    image = np.ones((1, 3, 3))
    filters = np.ones((1, 1, 2, 2))
    bias = np.zeros(1)

    conv = convolution(image, filters, bias)
    print("Convolution output shape:", conv.shape)
    print("Convolution output:\n", conv)

    relu_result = relu(np.array([-2, -1, 0, 2]))
    print("ReLU output:", relu_result)

    pool_result = max_pooling(
        np.array([[[1, 2], [3, 4]]])
    )
    print("Max pooling output:\n", pool_result)

    print("Flatten output shape:",
          flatten(np.ones((2, 2, 2))).shape)

    probabilities = softmax(np.array([2.0, 1.0, 0.1]))
    print("Softmax probabilities:", probabilities)
    print("Probability sum:", np.sum(probabilities))

    loss = cross_entropy_loss(probabilities, 0)
    print("Cross-entropy loss:", loss)

    print("\nAll basic CNN component checks completed!")