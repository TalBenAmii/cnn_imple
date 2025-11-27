import torch
from torch import nn


class ImagenetModel(nn.Module):

    def __init__(
        self,
        input_shape: int,
        hidden_units: int,
        output_shape: int,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.dropout_p = dropout
        self.block_1 = nn.Sequential(
            nn.Conv2d(
                in_channels=input_shape,
                out_channels=hidden_units,
                kernel_size=3,
                stride=1,
                padding=0,
            ),
            nn.GroupNorm(32, hidden_units),
            nn.ReLU(),
            nn.Conv2d(
                in_channels=hidden_units,
                out_channels=hidden_units,
                kernel_size=3,
                stride=1,
                padding=0,
            ),
            nn.GroupNorm(32, hidden_units),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Dropout2d(p=self.dropout_p),
        )
        self.block_2 = nn.Sequential(
            nn.Conv2d(
                in_channels=hidden_units,
                out_channels=hidden_units * 2,
                kernel_size=3,
                stride=1,
                padding=0,
            ),
            nn.GroupNorm(64, hidden_units * 2),
            nn.ReLU(),
            nn.Conv2d(
                in_channels=hidden_units * 2,
                out_channels=hidden_units * 2,
                kernel_size=3,
                stride=1,
                padding=0,
            ),
            nn.GroupNorm(64, hidden_units * 2),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Dropout2d(p=self.dropout_p),
        )
        self.block_3 = nn.Sequential(
            nn.Conv2d(
                in_channels=hidden_units * 2,
                out_channels=hidden_units * 4,
                kernel_size=3,
                stride=1,
                padding=0,
            ),
            nn.GroupNorm(128, hidden_units * 4),
            nn.ReLU(),
            nn.Conv2d(
                in_channels=hidden_units * 4,
                out_channels=hidden_units * 4,
                kernel_size=3,
                stride=1,
                padding=0,
            ),
            nn.GroupNorm(128, hidden_units * 4),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=self.dropout_p),
            nn.Linear(in_features=hidden_units * 8 * 8, out_features=hidden_units * 4),
            nn.ReLU(),
            nn.Dropout(p=self.dropout_p),
            nn.Linear(in_features=hidden_units * 4, out_features=hidden_units * 2),
            nn.ReLU(),
            nn.Dropout(p=self.dropout_p),
            nn.Linear(in_features=hidden_units * 2, out_features=output_shape),
        )

    def forward(self, x: torch.Tensor):
        return self.classifier(self.block_3(self.block_2(self.block_1(x))))
