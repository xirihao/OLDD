"""Width-128 ConvNet for low- and medium-resolution DM experiments.

Adapted from VICO-UoE/DatasetCondensation; see LICENSE.
"""

from torch import nn


class ConvNet(nn.Module):
    def __init__(self, channel, num_classes, im_size=(32, 32)):
        super().__init__()
        width = 128
        num_blocks = 4 if im_size == (64, 64) else 3
        height, image_width = (32, 32) if im_size[0] == 28 else im_size
        layers = []
        in_channels = channel
        for depth in range(num_blocks):
            padding = 3 if channel == 1 and depth == 0 else 1
            layers.extend([
                nn.Conv2d(in_channels, width, kernel_size=3, padding=padding),
                # This matches the original implementation of instance norm.
                nn.GroupNorm(width, width, affine=True),
                nn.ReLU(inplace=True),
                nn.AvgPool2d(kernel_size=2, stride=2),
            ])
            in_channels = width
            height //= 2
            image_width //= 2
        self.features = nn.Sequential(*layers)
        self.classifier = nn.Linear(width * height * image_width, num_classes)

    def embed(self, images):
        return self.features(images).flatten(1)

    def forward(self, images):
        return self.classifier(self.embed(images))
