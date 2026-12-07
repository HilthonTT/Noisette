"""The x_T every sampler starts from, the checks worth doing before it, and walks between two."""

import torch

__all__ = ["initial_latent", "latent_walk", "slerp"]


def initial_latent(
    num_samples: int,
    size: tuple[int, ...],
    device: torch.device | str,
    *,
    noise: torch.Tensor | None = None,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Return the starting latent, either the one given or a fresh draw.

    Args:
        num_samples: batch size to generate.
        size: shape of one sample, e.g. ``(1, 28, 28)``.
        device: device to generate on.
        noise: the starting x_T, of shape ``(num_samples, *size)``. None draws
            a fresh one. Passing it in is what makes a series of grids
            comparable: reusing one latent across epochs shows the same images
            sharpening, where a fresh draw each time shows a different sample
            of the model.
        generator: RNG for the draw. None uses the global RNG.

    Returns:
        Tensor of shape ``(num_samples, *size)`` on `device`.

    Raises:
        ValueError: if `noise` has the wrong shape, or `generator` lives on
            another device.
    """
    if generator is not None and generator.device.type != torch.device(device).type:
        raise ValueError(
            f"generator is on {generator.device.type}, but sampling runs on "
            f"{torch.device(device).type}"
        )
    if noise is not None:
        if noise.shape != (num_samples, *size):
            raise ValueError(
                f"noise must be shaped {(num_samples, *size)}, got {tuple(noise.shape)}"
            )
        return noise.to(device)
    return torch.randn(num_samples, *size, device=device, generator=generator)


def slerp(start: torch.Tensor, end: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Spherical linear interpolation between two latents.

    Args:
        start: the latent at ``weight = 0``, of any shape.
        end: the latent at ``weight = 1``, the same shape as `start`.
        weight: ``(steps,)`` positions along the path. Values outside [0, 1]
            extrapolate, which is meaningful on the sphere but leaves the
            region the model was trained on.

    Returns:
        ``(steps, *start.shape)``, the path from `start` to `end`.

    Raises:
        ValueError: if the two latents disagree on shape, or `weight` is not
            one-dimensional.
    """
    if start.shape != end.shape:
        raise ValueError(f"latents differ in shape: {tuple(start.shape)} and {tuple(end.shape)}")
    if weight.ndim != 1:
        raise ValueError(f"weight must be 1-D, got shape {tuple(weight.shape)}")

    flat_start, flat_end = start.flatten().double(), end.flatten().double()
    unit_start = flat_start / flat_start.norm().clamp_min(1e-12)
    unit_end = flat_end / flat_end.norm().clamp_min(1e-12)
    omega = (unit_start * unit_end).sum().clamp(-1.0, 1.0).acos()

    steps = weight.double().to(flat_start.device)
    sin_omega = omega.sin()
    if sin_omega.abs() < 1e-7:
        path = torch.outer(1.0 - steps, flat_start) + torch.outer(steps, flat_end)
    else:
        path = torch.outer(((1.0 - steps) * omega).sin() / sin_omega, flat_start) + torch.outer(
            (steps * omega).sin() / sin_omega, flat_end
        )
    return path.reshape(-1, *start.shape).to(start.dtype)


def latent_walk(
    size: tuple[int, ...],
    steps: int,
    *,
    device: torch.device | str,
    seed_start: int,
    seed_end: int,
) -> torch.Tensor:
    """Build the path between the latents two seeds draw.

    Seeds rather than tensors, because a seed is what a caller can write down
    and get back: the same pair reproduces the same walk on any machine.

    Args:
        size: shape of one latent, e.g. ``(1, 32, 32)``.
        steps: how many points on the path, counting both ends. Two gives just
            the endpoints.
        device: device to build on.
        seed_start: seed for the latent at the start of the walk.
        seed_end: seed for the latent at the end of it.

    Returns:
        ``(steps, *size)`` latents, the first from `seed_start` and the last
        from `seed_end`.

    Raises:
        ValueError: if `steps` is below 2.
    """
    if steps < 2:
        raise ValueError(f"a walk needs at least its two ends, got steps={steps}")

    ends = [
        torch.randn(size, generator=torch.Generator().manual_seed(seed))
        for seed in (seed_start, seed_end)
    ]
    path = slerp(ends[0], ends[1], torch.linspace(0, 1, steps))
    return path.to(device)
