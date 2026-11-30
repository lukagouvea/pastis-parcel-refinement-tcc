from torch import nn
import torch
from torch.nn import functional as F


def double_conv(cin, cout):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1, bias=False),
                         nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
                         nn.Conv2d(cout, cout, 3, padding=1, bias=False),
                         nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class UNet2D(nn.Module):
    """Conventional four-level U-Net with concatenated skips and learned upsampling."""
    def __init__(self, in_channels=10, num_classes=20, base_width=32):
        super().__init__()
        widths = [base_width * 2**i for i in range(5)]
        self.encoders = nn.ModuleList([double_conv(a, b) for a, b in
                                      zip([in_channels] + widths[:-1], widths)])
        self.pool = nn.MaxPool2d(2)
        self.ups = nn.ModuleList([nn.ConvTranspose2d(widths[i], widths[i-1], 2, stride=2)
                                 for i in range(4, 0, -1)])
        self.decoders = nn.ModuleList([double_conv(widths[i], widths[i-1])
                                      for i in range(4, 0, -1)])
        self.head = nn.Conv2d(widths[0], num_classes, 1)
        for module in self.modules():
            if isinstance(module, (nn.Conv2d, nn.ConvTranspose2d)):
                nn.init.kaiming_normal_(module.weight, nonlinearity="relu")
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, x):
        skips = []
        for i, encoder in enumerate(self.encoders):
            x = encoder(x if i == 0 else self.pool(x))
            skips.append(x)
        for up, decoder, skip in zip(self.ups, self.decoders, reversed(skips[:-1])):
            x = up(x)
            if x.shape[-2:] != skip.shape[-2:]:
                x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            x = decoder(torch.cat([skip, x], dim=1))
        return self.head(x)
