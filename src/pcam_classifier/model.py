from torch import nn


class BaselineCNN(nn.Module):
    def __init__(self, base_channels=16):
        super().__init__()
        self.network = nn.Sequential(
            nn.Conv2d(3, base_channels, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(base_channels, base_channels * 2, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(base_channels * 2, base_channels * 4, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Flatten(),
            nn.Linear(base_channels * 4 * 12 * 12, 1),
        )

    def forward(self, images):
        return self.network(images).squeeze(1)
