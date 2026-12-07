"""Walk between two latents and sample every point on the way.

A grid of samples says what a model can draw. A walk between two of them says
something the grid cannot: whether the space in between is *populated*. Every
sampler here is a deterministic function of its starting latent when ``eta`` is
0, so a smooth path through that latent space produces a smooth path through
image space — if the model has learned one. Where it has not, the walk snaps
from one digit to another partway across, and that discontinuity is the model
telling you it memorised two modes and nothing between them.

The path is a *spherical* interpolation, not a straight line. Latents are drawn
from an isotropic Gaussian, where almost all the mass sits in a thin shell at
radius ``sqrt(d)`` — 55.4 for a 1x32x32 image. The midpoint of a straight line
between two such vectors has an expected norm of about ``0.71 * sqrt(d)``, well
inside the shell and far away from anything the model was trained on, so a
linear walk washes out in the middle and comes back. Slerp travels along the
shell and every point on it is as plausible a draw as the two ends.
"""

from collections.abc import Sequence
from pathlib import Path

import torch

from noisette.diffusion.latents import latent_walk, slerp
from noisette.generation.pipeline import Pipeline, save_images
from noisette.utils.precision import DEFAULT_PRECISION
from noisette.utils.seed import seed_everything

__all__ = ["interpolate_from_checkpoint", "latent_walk", "slerp"]


@torch.no_grad()
def interpolate_from_checkpoint(
    checkpoint: Path,
    out: Path,
    *,
    steps: int = 8,
    num_steps: int | None = None,
    sampler: str | None = None,
    spacing: str | None = None,
    labels: Sequence[int] | None = None,
    guidance: float | None = None,
    guidance_rescale: float | None = None,
    seed_start: int = 0,
    seed_end: int = 1,
    device: str | None = None,
    precision: str = DEFAULT_PRECISION,
) -> Path:
    """Sample a walk between two latents and write it as a strip.

    Sampling is deterministic here — ``eta`` is fixed at 0 — because a walk
    whose points each drew their own noise would vary for two reasons at once
    and show neither. Every difference along the strip is then the latent's.

    Args:
        checkpoint: file to sample from.
        out: image path to write. One row, oldest to newest, left to right.
        steps: points along the walk, counting both ends.
        num_steps: denoising steps per image. Defaults to the checkpoint's.
        sampler: which sampler to draw with, or None for the checkpoint's own.
        spacing: which timestep spacing to visit, or None for the checkpoint's.
        labels: the class to hold fixed across the walk. A single label is the
            useful case — the walk then shows what varies *within* a class.
            More than one is cycled over the strip, which mixes the two
            variables and is rarely what you want. None on a conditional
            checkpoint holds class 0.
        guidance: classifier-free guidance scale, or None for the checkpoint's.
        guidance_rescale: guidance rescale factor, or None for the checkpoint's.
        seed_start: seed for the latent the walk starts at.
        seed_end: seed for the latent it ends at.
        device: device to sample on. Defaults to CUDA when available.
        precision: what to run the network in; see
            :mod:`noisette.utils.precision`. Defaults to float32.

    Returns:
        The path that was written.

    Raises:
        ValueError: if `steps` is below 2, guidance is asked of an
            unconditional checkpoint, or no sampler, spacing or precision goes
            by the name given.
    """
    if steps < 2:
        raise ValueError(f"a walk needs at least its two ends, got steps={steps}")

    pipe = Pipeline.from_checkpoint(checkpoint, device=device, precision=precision)
    seed_everything(seed_start)
    images = pipe.interpolate(
        steps,
        seed_start=seed_start,
        seed_end=seed_end,
        label=labels,
        sampler=sampler,
        steps=num_steps,
        spacing=spacing,
        guidance=guidance,
        guidance_rescale=guidance_rescale,
    )
    return save_images(images, out, nrow=steps)
