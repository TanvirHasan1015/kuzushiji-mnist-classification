
import torch
import torch.nn as nn


class BaselineCNN(nn.Module):
    def __init__(self, num_classes=10):
        super(BaselineCNN, self).__init__()

        # Convolution layer
        self.conv1 = nn.Conv2d(
            in_channels=1,
            out_channels=8,
            kernel_size=3,
            padding=1
        )

        # Activation and pooling
        self.relu = nn.ReLU() #Replaces negative values with zero.
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2) 
        #Reduces image dimensions while keeping important features.

        # Fully connected classification layer
        self.fc = nn.Linear(
            in_features=8 * 14 * 14, #Flatten: 1,568 features
            #Converts the feature maps into a one-dimensional vector.
            out_features=num_classes
        )

    def forward(self, x):
        x = self.conv1(x)
        x = self.relu(x)
        x = self.pool(x)

        x = torch.flatten(x, start_dim=1)

        x = self.fc(x)

        return x


if __name__ == "__main__":
    model = BaselineCNN()

    dummy_input = torch.randn(1, 1, 28, 28)
    output = model(dummy_input)

    total_parameters = sum(
        parameter.numel() for parameter in model.parameters()
    )

    print("Baseline CNN test successful!")
    print("Input shape:", dummy_input.shape)
    print("Output shape:", output.shape)
    print("Total parameters:", total_parameters)
    print("\nModel Architecture:")
    print(model)

    print("\nTrainable parameters:") #15,770 trainable parameters
    for name, parameter in model.named_parameters():
        print(f"{name}: {parameter.numel()} parameters")
