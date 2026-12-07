"""Train your own network in place of the U-Net.

An architecture is a function from a :class:`noisette.NetworkSpec` — the input
and output channels, image size and class count the run requires — plus its own
keyword options, to an ``nn.Module``. The module takes ``(x, t, y=None)``.

    uv run python examples/custom_architecture.py --epochs 1

The options come from the config's ``model_options`` table, and both the name
and the options are saved in every checkpoint.
"""

import argparse
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

import noisette


class TinyCNN(nn.Module):
    """A plain residual conv stack with sinusoidal time and label embeddings."""

    def __init__(self, spec: noisette.NetworkSpec, width: int, depth: int) -> None:
        super().__init__()
        self.width = width
        self.inp = nn.Conv2d(spec.in_channels, width, 3, padding=1)
        self.time = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, width))
        # The extra row is the null label that classifier-free guidance trains with.
        self.labels = (
            nn.Embedding(spec.num_classes + 1, width) if spec.num_classes is not None else None
        )
        self.blocks = nn.ModuleList(
            nn.Sequential(nn.GroupNorm(8, width), nn.SiLU(), nn.Conv2d(width, width, 3, padding=1))
            for _ in range(depth)
        )
        self.out = nn.Conv2d(width, spec.out_channels, 3, padding=1)

    def embed_time(self, t: torch.Tensor) -> torch.Tensor:
        """Sinusoidal features of the integer timestep, through a small MLP."""
        half = self.width // 2
        freqs = torch.exp(-math.log(10_000) * torch.arange(half, device=t.device) / half)
        angles = t.float()[:, None] * freqs[None]
        return self.time(torch.cat([angles.sin(), angles.cos()], dim=1))

    def forward(
        self, x: torch.Tensor, t: torch.Tensor, y: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Predict what the run's parameterisation asks for — noise, by default."""
        emb = self.embed_time(t)
        if self.labels is not None:
            if y is None:
                y = torch.full((x.shape[0],), self.labels.num_embeddings - 1, device=x.device)
            emb = emb + self.labels(y)
        h = self.inp(x)
        for block in self.blocks:
            h = h + block(h + emb[:, :, None, None])
        return self.out(F.silu(h))


@noisette.register_architecture("tiny_cnn")
def tiny_cnn(spec: noisette.NetworkSpec, *, width: int = 64, depth: int = 6) -> nn.Module:
    """Build the network; `width` and `depth` come from the config's model_options."""
    return TinyCNN(spec, width, depth)


def main() -> None:
    """Parse the arguments and run the example."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=5)
    args = parser.parse_args()

    noisette.train(
        "configs/mnist.toml",
        architecture="tiny_cnn",
        model_options={"width": 64, "depth": 8},
        num_epochs=args.epochs,
        ckpt_dir="runs/tiny_cnn/checkpoints",
        out_dir="runs/tiny_cnn/contents",
        log_dir="runs/tiny_cnn",
    )
    # Loading works because this module registered "tiny_cnn" when it was imported.
    pipe = noisette.load("runs/tiny_cnn/checkpoints/best.pt")
    noisette.save_images(pipe.sample(labels=list(range(10)), seed=0), "runs/tiny_cnn/digits.png")


if __name__ == "__main__":
    main()
