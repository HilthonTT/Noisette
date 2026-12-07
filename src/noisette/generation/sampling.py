"""Generate images from a trained checkpoint and write them to disk.

The file-writing front end of :class:`~noisette.generation.pipeline.Pipeline`,
which is what to use from Python when you want the tensors instead.
"""

from collections.abc import Sequence
from pathlib import Path

from noisette.generation.pipeline import (
    Pipeline,
    load_for_sampling,
    resolve_labels,
    save_images,
)
from noisette.utils.precision import DEFAULT_PRECISION
from noisette.utils.seed import seed_everything

__all__ = ["grid_width", "load_for_sampling", "resolve_labels", "sample_from_checkpoint"]


def sample_from_checkpoint(
    checkpoint: Path,
    out: Path,
    *,
    num_images: int = 8,
    batch_size: int | None = None,
    num_steps: int | None = None,
    eta: float = 0.0,
    sampler: str | None = None,
    spacing: str | None = None,
    labels: Sequence[int] | None = None,
    guidance: float | None = None,
    guidance_rescale: float | None = None,
    save_individual: bool = False,
    seed: int | None = None,
    device: str | None = None,
    precision: str = DEFAULT_PRECISION,
) -> Path:
    """Draw images from a checkpoint's EMA weights and write them as a grid.

    Args:
        checkpoint: file to sample from.
        out: image path to write.
        num_images: how many images to generate.
        batch_size: how many to draw at a time, or None for all of them at
            once. A whole chain runs over the batch it is given, so the peak
            memory is set by this rather than by `num_images` — which is what
            makes a large `num_images` possible on a card that cannot hold one.

            It is not meant to change *what* is drawn. The starting latents are
            drawn for every image up front and handed to each batch in turn,
            rather than each batch drawing its own, so image `i` gets the same
            latent and the same label however the work is split — which is the
            part this module controls, and it holds exactly. Two caveats sit
            underneath it. A positive `eta` makes the sampler itself stochastic:
            it draws per-step noise per batch, and those draws do follow the
            split. And on CUDA the convolutions pick their algorithm by batch
            shape, so two splits agree to floating-point rounding rather than
            bit-for-bit — in practice a scattering of pixels off by 1/255,
            which is the ordinary cost of a different kernel and not something
            batching introduces here.
        num_steps: denoising steps. Defaults to the checkpoint's
            ``sample_steps``.
        eta: 0.0 is deterministic DDIM; 1.0 reproduces DDPM ancestral
            sampling. Only ``ddim`` accepts a non-zero value.
        sampler: which sampler to draw with, or None for the checkpoint's own.
            See :data:`~noisette.diffusion.samplers.SAMPLERS`.
        spacing: which subsequence of the training schedule to visit, or None
            for the checkpoint's own. ``quadratic`` packs the steps towards
            ``t = 0`` and is worth trying at low `num_steps`; see
            :data:`~noisette.diffusion.ddim.SPACINGS`.
        labels: classes to generate, cycled over the grid. Conditional
            checkpoints only; see :func:`resolve_labels` for the default.
        guidance: classifier-free guidance scale, or None to use the
            checkpoint's. 1.0 is the plain conditional prediction; higher
            sharpens class identity and costs a second forward pass per step.
        guidance_rescale: how much of the scale inflation guidance causes to
            correct, or None for the checkpoint's. See
            :func:`~noisette.diffusion.guidance.rescale_guided`; 0.7 is
            the published value, and it is worth reaching for whenever
            `guidance` is above about 3.
        save_individual: also write each image on its own, beside the grid and
            named after it — ``samples.png`` gives ``samples_0000.png`` and so
            on. A grid is for looking at; a directory of images is what
            anything downstream of this actually consumes.
        seed: seed applied before sampling, or None to leave the RNG alone.
        device: device to sample on. Defaults to CUDA when available.
        precision: what to run the network in; see
            :mod:`noisette.utils.precision`. The default is float32, which
            is both the slowest and the only one that does not depend on the
            hardware it ran on.

    Returns:
        The path of the grid that was written.

    Raises:
        ValueError: if ``num_images`` or ``batch_size`` is not positive, no
            sampler, spacing or precision goes by that name, or the
            conditioning arguments do not match the checkpoint.
    """
    if num_images < 1:
        raise ValueError(f"num_images must be positive, got {num_images}")
    if batch_size is not None and batch_size < 1:
        raise ValueError(f"batch_size must be positive, got {batch_size}")
    if seed is not None:
        seed_everything(seed)

    pipe = Pipeline.from_checkpoint(checkpoint, device=device, precision=precision)
    images = pipe.sample(
        num_images,
        labels=labels,
        sampler=sampler,
        steps=num_steps,
        spacing=spacing,
        eta=eta,
        guidance=guidance,
        guidance_rescale=guidance_rescale,
        batch_size=batch_size,
    )
    return save_images(
        images,
        out,
        nrow=grid_width(num_images, pipe.num_classes, labels),
        individual=save_individual,
    )


def grid_width(num_images: int, num_classes: int | None, labels: Sequence[int] | None) -> int:
    """Images per row in the saved grid.

    A default conditional grid cycles the classes, so laying it out one class
    per column makes the rows repeats of the same label sequence and the
    columns directly comparable. Everything else keeps the usual eight.

    Args:
        num_images: how many images the grid holds.
        num_classes: the checkpoint's class count, or None if unconditional.
        labels: the classes the caller asked for, if any.

    Returns:
        A positive row width.
    """
    if labels is None and num_classes is not None and num_classes <= 16:
        return min(num_classes, num_images)
    return min(8, num_images)
