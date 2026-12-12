"""U-Net for electrostatic potential prediction.

Channels: charge map and relative permittivity.
128 x 128 staggered grids: predict one potential per output pixel.
Legacy 80 x 80 grids: sample every fourth pixel for 20 x 20 labels.
"""
import torch
from torch import nn
from torch.nn import functional as F

class DoubleConv(nn.Module):
    """Two 3x3 convolutions that preserve spatial dimensions."""

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)

class Down(nn.Module):
    """Halve the resolution using max pooling, then apply DoubleConv."""

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.layers = nn.Sequential(
            nn.MaxPool2d(kernel_size=2),
            DoubleConv(in_channels, out_channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)

class Up(nn.Module):
    """Upsample, concatenate the encoder skip features, and apply DoubleConv."""

    def __init__(
        self, decoder_channels: int, skip_channels: int, out_channels: int
    ):
        super().__init__()
        self.conv = DoubleConv(decoder_channels + skip_channels, out_channels)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(
            x, size=skip.shape[-2:], mode="bilinear", align_corners=False
        )
        x = torch.cat([skip, x], dim=1)
        return self.conv(x)

class InputAttention(nn.Module):
    """Guide both input features with a sign-invariant charge map."""
    def __init__(self):
        super().__init__()
        self.projection = nn.Conv2d(1, 1, kernel_size=7, padding=3)
        nn.init.zeros_(self.projection.weight)
        nn.init.zeros_(self.projection.bias)

    def multiplier(self, x):
        return 2.0 * torch.sigmoid(self.projection(x[:, :1].abs()))

    def forward(self, x):
        return x * self.multiplier(x)


class UNetPotential(nn.Module):
    """U-Net with four encoder-decoder skip connections.

    Input (B, 2, 128, 128) -> output (B, 1, 128, 128).
    """

    def __init__(
        self, in_channels: int = 2, out_channels: int = 1, base_channels: int = 16
    ):
        super().__init__()
        b = base_channels
        self.in_channels = in_channels
        self.out_channels = out_channels

        # Encoder
        self.enc1 = DoubleConv(in_channels, b)  # 128 x 128
        self.down1 = Down(b, b * 2)             # 64 x 64
        self.down2 = Down(b * 2, b * 4)         # 32 x 32
        self.down3 = Down(b * 4, b * 8)         # 16 x 16
        self.down4 = Down(b * 8, b * 16)        #  8 x 8 (bottleneck)

        # Decoder; skip connections come from enc1/down1/down2/down3
        self.up1 = Up(b * 16, b * 8, b * 8)     # 16 x 16
        self.up2 = Up(b * 8, b * 4, b * 4)      # 32 x 32
        self.up3 = Up(b * 4, b * 2, b * 2)      # 64 x 64
        self.up4 = Up(b * 2, b, b)              # 128 x 128

        # Raw potential regression: no sigmoid or softmax
        self.head = nn.Conv2d(b, out_channels, kernel_size=1)
        self.input_attention = InputAttention()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4 or x.shape[1] != self.in_channels or x.shape[-2:] not in ((128, 128), (80, 80)):
            raise ValueError(
                f"Expected input shape (batch, {self.in_channels}, H, W) with 128x128 or 80x80 grid; "
                f"got {tuple(x.shape)}"
            )

        e1 = self.enc1(self.input_attention(x))
        e2 = self.down1(e1)
        e3 = self.down2(e2)
        e4 = self.down3(e3)
        z = self.down4(e4)

        d1 = self.up1(z, e4)
        d2 = self.up2(d1, e3)
        d3 = self.up3(d2, e2)
        d4 = self.up4(d3, e1)

        full_map = self.head(d4)
        if x.shape[-1] == 80:  # Legacy 80 -> 20 grid only
            return full_map[:, :, ::4, ::4]
        return full_map

if __name__ == "__main__":
    # This runs only when executing `python unet_model.py` directly.
    # Importing the model from a training script does not run this test.
    model = UNetPotential()
    model.eval()
    with torch.no_grad():
        x_demo = torch.zeros(2, 2, 128, 128)
        x_demo[:, 1] = 3.90
        y_demo = model(x_demo)

    print("Input shape:", tuple(x_demo.shape))
    print("Output shape:", tuple(y_demo.shape))
    print("Trainable parameters:", sum(p.numel() for p in model.parameters() if p.requires_grad))
    assert y_demo.shape == (2, 1, 128, 128)