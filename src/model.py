import torch.nn as nn


class BaselineCNN(nn.Module):
    """Baseline-CNN für 48×48-Graustufenbilder des FER-2013-Datensatzes."""

    def __init__(
        self,
        number_of_classes=7,
        dropout_probability=0.0,
        batch_normalization=False,
    ):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32) if batch_normalization else nn.Identity(),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64) if batch_normalization else nn.Identity(),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128) if batch_normalization else nn.Identity(),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 6 * 6, 128),
            nn.ReLU(),
            nn.Dropout(p=dropout_probability),
            nn.Linear(128, number_of_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))
