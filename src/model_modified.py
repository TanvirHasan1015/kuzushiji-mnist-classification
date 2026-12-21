
import torch
import torch.nn as nn


class ModifiedCNN(nn.Module):
    def __init__(self, num_classes=10):
        super(ModifiedCNN, self).__init__()

        # First convolution block
        self.conv1 = nn.Conv2d(
            in_channels=1,
            out_channels=8,
            kernel_size=3,
            padding=1
        )

        # Second convolution block
        self.conv2 = nn.Conv2d(
            in_channels=8,
            out_channels=16,
            kernel_size=3,
            padding=1
        )

        self.relu = nn.ReLU()
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        # Fully connected classification layer
        self.fc = nn.Linear(
            in_features=16 * 7 * 7, 
            out_features=num_classes  #Flatten: 784 features
        )

    def forward(self, x):
        x = self.conv1(x)
        x = self.relu(x)
        x = self.pool(x)

        x = self.conv2(x)
        x = self.relu(x)
        x = self.pool(x)

        x = torch.flatten(x, start_dim=1)

        x = self.fc(x)

        return x


if __name__ == "__main__":
    model = ModifiedCNN()

    dummy_input = torch.randn(1, 1, 28, 28)
    output = model(dummy_input)

    total_parameters = sum(
        parameter.numel() for parameter in model.parameters()
    )

    print("Modified CNN test successful!")
    print("Input shape:", dummy_input.shape)
    print("Output shape:", output.shape)
    print("Total parameters:", total_parameters)

    print("\nModel Architecture:")
    print(model)

    print("\nTrainable parameters:") #9,098 trainable parameters
    for name, parameter in model.named_parameters():
        print(f"{name}: {parameter.numel()} parameters")
