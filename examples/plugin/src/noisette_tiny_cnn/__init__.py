"""An example noisette plugin.

The entry points in ``pyproject.toml`` point at the two objects below. Nothing
here registers anything itself: noisette reads the entry points the first time
a registry is consulted, and registers what they name.
"""

import torch
import torch.nn as nn

from noisette import NetworkSpec


def tiny_cnn(spec: NetworkSpec, *, width: int = 64, depth: int = 6) -> nn.Module:
    """A small residual CNN; see examples/custom_architecture.py for the module."""
    layers: list[nn.Module] = [nn.Conv2d(spec.in_channels, width, 3, padding=1)]
    for _ in range(depth):
        layers += [nn.GroupNorm(8, width), nn.SiLU(), nn.Conv2d(width, width, 3, padding=1)]
    layers.append(nn.Conv2d(width, spec.out_channels, 3, padding=1))
    body = nn.Sequential(*layers)

    class Net(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.body = body
            self.time = nn.Linear(1, spec.in_channels)

        def forward(
            self, x: torch.Tensor, t: torch.Tensor, y: torch.Tensor | None = None
        ) -> torch.Tensor:
            return self.body(x + self.time(t.float()[:, None] / 1000)[:, :, None, None])

    return Net()


def sigmoid_schedule(num_timesteps: int, *, beta_start: float, beta_end: float) -> torch.Tensor:
    """Betas that rise along a sigmoid from beta_start to beta_end (GeoDiff, Xu et al. 2022)."""
    ramp = torch.sigmoid(torch.linspace(-6, 6, num_timesteps, dtype=torch.float64))
    return (ramp * (beta_end - beta_start) + beta_start).float()
