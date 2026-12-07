"""Add a sampler under a new name.

A sampler is a function with :class:`noisette.Sampler`'s signature — the same
one :func:`noisette.diffusion.ddim_sample` has. This one is a preset: DDIM on
the ``karras`` spacing, which packs the steps where the noise level changes
fastest. A sampler written from scratch registers the same way.

    uv run python examples/custom_sampler.py checkpoints/best.pt
"""

import argparse
from typing import Any

import torch

import noisette
from noisette.diffusion import Diffusion, ddim_sample


@noisette.register_sampler("ddim_karras")
def ddim_karras(
    diffusion: Diffusion,
    num_samples: int,
    size: tuple[int, ...],
    device: torch.device | str,
    **kwargs: Any,
) -> torch.Tensor:
    """DDIM with the spacing pinned to ``karras``, whatever the caller asked for."""
    kwargs["spacing"] = "karras"
    return ddim_sample(diffusion, num_samples, size, device, **kwargs)


def main() -> None:
    """Parse the arguments and run the example."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint")
    args = parser.parse_args()

    print("samplers:", ", ".join(noisette.SAMPLERS.names()))
    pipe = noisette.load(args.checkpoint)
    for name in ("ddim", "ddim_karras"):
        images = pipe.sample(16, sampler=name, steps=10, seed=0)
        noisette.save_images(images, f"contents/{name}_10_steps.png")
        print(f"wrote contents/{name}_10_steps.png")


if __name__ == "__main__":
    main()
