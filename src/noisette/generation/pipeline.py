"""Load a checkpoint once, then draw images from it as tensors.

This is the library-facing way to use a trained model::

    import noisette

    pipe = noisette.load("checkpoints/best.pt")
    images = pipe.sample(16, labels=[7], sampler="dpmpp", steps=20, seed=0)
    noisette.save_images(images, "sevens.png")

The CLI's ``sample`` and ``interpolate`` commands are thin wrappers around
:meth:`Pipeline.sample` and :meth:`Pipeline.interpolate`, so anything they can
draw, this can too, and with the same defaults: every argument left at None
falls back to the setting the checkpoint was trained with.
"""

from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Literal

import torch
import torch.nn as nn
from torchvision.utils import save_image

from noisette.data.datasets import denormalize
from noisette.diffusion.gaussian_diffusion import Diffusion
from noisette.diffusion.guidance import conditioned, cycled_labels
from noisette.diffusion.latents import latent_walk
from noisette.diffusion.samplers import get_sampler
from noisette.training.checkpoints import read_checkpoint, restore_checkpoint
from noisette.training.config import TrainConfig
from noisette.training.ema import EMA
from noisette.training.model import build_model
from noisette.utils.device import resolve_device
from noisette.utils.precision import DEFAULT_PRECISION, apply_precision, resolve_precision

__all__ = [
    "Output",
    "Pipeline",
    "load",
    "load_for_sampling",
    "resolve_labels",
    "save_images",
    "to_pil",
]

Output = Literal["pixels", "model"]
"""What form :meth:`Pipeline.sample` returns its ``(N, C, H, W)`` tensor in.

``"pixels"``: on the CPU, in [0, 1] — ready for :func:`save_images`,
:func:`to_pil`, matplotlib or torchvision. ``"model"``: the sampler's raw
output in [-1, 1], left on the device, for feeding back into something else.
"""


def load_for_sampling(
    checkpoint: str | Path, device: str | None = None
) -> tuple[Diffusion, EMA, TrainConfig]:
    """Rebuild a model from a checkpoint and its embedded config.

    The architecture is taken from the config stored alongside the weights, so
    a checkpoint stays loadable without the TOML file it was trained from.

    Args:
        checkpoint: file written by
            :func:`~noisette.training.checkpoints.save_checkpoint`.
        device: device to load onto. Defaults to CUDA when available.

    Returns:
        The model, its EMA weights, and the config it was trained with. The
        config's ``device`` reflects where it was just loaded, not where it was
        trained.

    Raises:
        ValueError: if the checkpoint predates config provenance. A ValueError
            rather than a KeyError, matching
            :func:`~noisette.training.checkpoints.config_from_checkpoint`,
            which reports the same missing key on the training side: it is a
            statement about the file the user named, and the CLI turns those
            into a message rather than a traceback.
    """
    resolved = resolve_device(device)
    ckpt = read_checkpoint(Path(checkpoint), device=resolved)
    if "config" not in ckpt:
        raise ValueError(f"{checkpoint} stores no config; cannot infer the architecture")

    cfg = TrainConfig.from_mapping({**ckpt["config"], "device": resolved})
    diffusion = build_model(replace(cfg, grad_checkpoint=False)).to(resolved)
    ema = EMA(diffusion.net, decay=cfg.ema_decay, warmup=cfg.ema_warmup)
    restore_checkpoint(ckpt, diffusion=diffusion, ema=ema)
    return diffusion, ema, cfg


def resolve_labels(
    labels: Sequence[int] | None,
    *,
    num_images: int,
    num_classes: int | None,
    device: torch.device | str,
) -> torch.Tensor | None:
    """Turn the requested classes into one label per image.

    Args:
        labels: the classes asked for, repeated in order until every image has
            one — so ``[3]`` fills the grid with 3s and ``[0, 1]`` alternates.
            None asks for the default, which is one image per class, cycling.
        num_images: how many images will be generated.
        num_classes: the checkpoint's class count, or None if it is
            unconditional.
        device: device to build the tensor on.

    Returns:
        A ``(num_images,)`` long tensor, or None for an unconditional model.

    Raises:
        ValueError: if labels are asked of an unconditional checkpoint, the
            sequence is empty, or a label names no class.
    """
    if num_classes is None:
        if labels is not None:
            raise ValueError("this checkpoint is unconditional, so it cannot be given labels")
        return None

    if labels is None:
        return cycled_labels(num_images, num_classes, device)
    if not labels:
        raise ValueError("no labels given")

    out_of_range = sorted({label for label in labels if not 0 <= label < num_classes})
    if out_of_range:
        raise ValueError(
            f"label(s) {', '.join(map(str, out_of_range))} outside "
            f"[0, {num_classes - 1}] for this checkpoint"
        )

    asked = torch.tensor(labels, dtype=torch.long, device=device)
    return asked[torch.arange(num_images, device=device) % asked.shape[0]]


@dataclass(eq=False)
class Pipeline:
    """A trained model, ready to sample from.

    Build one with :meth:`from_checkpoint` (or :func:`noisette.load`); the
    constructor is for wiring up a process and network that are already in
    memory, such as the model :func:`noisette.train` returns.

    Attributes:
        diffusion: the diffusion process, which owns the schedule.
        net: the network to sample with — normally the EMA weights, already
            in the precision they will run in.
        config: the configuration the model was trained with. Its ``device``
            is where the pipeline runs.
    """

    diffusion: Diffusion
    net: nn.Module
    config: TrainConfig

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint: str | Path,
        *,
        device: str | None = None,
        precision: str = DEFAULT_PRECISION,
    ) -> Pipeline:
        """Load a checkpoint's EMA weights for sampling.

        Args:
            checkpoint: a ``.pt`` file written during training.
            device: where to run. Defaults to CUDA when available.
            precision: what to run the network in — ``"fp32"``, ``"fp16"``,
                ``"bf16"`` or ``"auto"``; see :mod:`noisette.utils.precision`.
                float32 is the default, and the only one whose output does not
                depend on the hardware.

        Returns:
            The pipeline.

        Raises:
            ValueError: if the checkpoint carries no config, or names an
                architecture, dataset or schedule this process has not
                registered.
        """
        diffusion, ema, cfg = load_for_sampling(checkpoint, device)
        net = apply_precision(ema.module, resolve_precision(precision, cfg.device), cfg.device)
        return cls(diffusion=diffusion, net=net, config=cfg)

    @property
    def device(self) -> str:
        """The device the pipeline samples on."""
        return self.config.device

    @property
    def num_classes(self) -> int | None:
        """How many classes the model can be asked for, or None if unconditional."""
        return self.config.num_classes

    @property
    def image_shape(self) -> tuple[int, int, int]:
        """``(channels, height, width)`` of one generated image."""
        size = self.config.image_size
        return (self.config.dataset_spec().channels, size, size)

    def sample(
        self,
        num_images: int | None = None,
        *,
        labels: Sequence[int] | None = None,
        sampler: str | None = None,
        steps: int | None = None,
        spacing: str | None = None,
        eta: float = 0.0,
        guidance: float | None = None,
        guidance_rescale: float | None = None,
        batch_size: int | None = None,
        noise: torch.Tensor | None = None,
        seed: int | None = None,
        output: Output = "pixels",
    ) -> torch.Tensor:
        """Draw images.

        Every option left at None uses what the checkpoint was trained with.

        Args:
            num_images: how many to draw. Defaults to ``len(labels)`` when
                labels are given, to the leading dimension of `noise` when
                that is, and otherwise to 8.
            labels: classes to draw, cycled over the images — ``[7]`` asks
                for all sevens. Conditional models only; None cycles through
                every class.
            sampler: a registered sampler name, such as ``"ddim"`` or
                ``"dpmpp"``.
            steps: denoising steps.
            spacing: which timesteps the steps visit, such as ``"uniform"``,
                ``"quadratic"`` or ``"karras"``.
            eta: stochasticity of ``ddim``: 0 is deterministic and 1 is DDPM's
                ancestral sampling. The other samplers only accept 0.
            guidance: classifier-free guidance scale. 1.0 turns it off.
            guidance_rescale: how much of guidance's over-saturation to
                correct; 0.7 is the published value.
            batch_size: how many images to run through the network at once,
                to bound memory. It does not change which images are drawn:
                every starting latent is drawn up front.
            noise: the starting latents, ``(num_images, *image_shape)``. Pass
                the same tensor twice to draw the same images with different
                settings.
            seed: seed for the starting latents and any sampler noise. Uses a
                private generator, so the global RNG is left alone. None draws
                from the global RNG.
            output: ``"pixels"`` for a CPU tensor in [0, 1], ``"model"`` for
                the raw [-1, 1] output on the device; see :data:`Output`.

        Returns:
            The images, in the form `output` asks for.

        Raises:
            ValueError: if a count is not positive, a name is not registered,
                or the conditioning arguments do not fit the model.
        """
        if num_images is None:
            if noise is not None:
                num_images = noise.shape[0]
            elif labels:
                num_images = len(labels)
            else:
                num_images = 8
        if num_images < 1:
            raise ValueError(f"num_images must be positive, got {num_images}")
        if batch_size is not None and batch_size < 1:
            raise ValueError(f"batch_size must be positive, got {batch_size}")
        if output not in ("pixels", "model"):
            raise ValueError(f"output must be 'pixels' or 'model', got {output!r}")
        cfg = self.config
        if guidance is not None and cfg.num_classes is None and guidance != 1.0:
            raise ValueError("this checkpoint is unconditional, so guidance does not apply")

        y = resolve_labels(
            labels, num_images=num_images, num_classes=cfg.num_classes, device=cfg.device
        )
        shape = self.image_shape
        generator = None if seed is None else torch.Generator(device=cfg.device).manual_seed(seed)
        if noise is None:
            noise = torch.randn(num_images, *shape, device=cfg.device, generator=generator)
        elif tuple(noise.shape) != (num_images, *shape):
            raise ValueError(
                f"noise must have shape {(num_images, *shape)}, got {tuple(noise.shape)}"
            )
        else:
            noise = noise.to(cfg.device)

        images = self._run(
            noise,
            y,
            sampler=sampler,
            steps=steps,
            spacing=spacing,
            eta=eta,
            guidance=guidance,
            guidance_rescale=guidance_rescale,
            batch_size=batch_size,
            generator=generator,
            keep_on_device=output == "model",
        )
        return self._format(images, output)

    def interpolate(
        self,
        num_points: int = 8,
        *,
        seed_start: int = 0,
        seed_end: int = 1,
        label: int | Sequence[int] | None = None,
        sampler: str | None = None,
        steps: int | None = None,
        spacing: str | None = None,
        guidance: float | None = None,
        guidance_rescale: float | None = None,
        output: Output = "pixels",
    ) -> torch.Tensor:
        """Draw a spherical walk between the latents two seeds give.

        Deterministic (``eta`` is 0), so every change along the walk is the
        latent's. See :mod:`noisette.generation.interpolation` for why the
        path is spherical.

        Args:
            num_points: points along the walk, counting both ends.
            seed_start: seed for the first latent.
            seed_end: seed for the last.
            label: the class to hold fixed, on a conditional model. None holds
                class 0; a sequence is cycled along the walk.
            sampler: as for :meth:`sample`.
            steps: as for :meth:`sample`.
            spacing: as for :meth:`sample`.
            guidance: as for :meth:`sample`.
            guidance_rescale: as for :meth:`sample`.
            output: as for :meth:`sample`.

        Returns:
            ``num_points`` images, start to end.

        Raises:
            ValueError: if `num_points` is below 2, or the conditioning
                arguments do not fit the model.
        """
        if num_points < 2:
            raise ValueError(f"a walk needs at least its two ends, got steps={num_points}")
        cfg = self.config
        if guidance is not None and cfg.num_classes is None and guidance != 1.0:
            raise ValueError("this checkpoint is unconditional, so guidance does not apply")
        if label is not None and cfg.num_classes is None:
            raise ValueError("this checkpoint is unconditional, so it cannot be given labels")

        noise = latent_walk(
            self.image_shape,
            num_points,
            device=cfg.device,
            seed_start=seed_start,
            seed_end=seed_end,
        )
        y = None
        if cfg.num_classes is not None:
            labels = [label] if isinstance(label, int) else list(label or [0])
            asked = torch.tensor(labels, dtype=torch.long, device=cfg.device)
            out_of_range = sorted({int(v) for v in asked if not 0 <= v < cfg.num_classes})
            if out_of_range:
                raise ValueError(
                    f"label(s) {', '.join(map(str, out_of_range))} outside "
                    f"[0, {cfg.num_classes - 1}] for this checkpoint"
                )
            y = asked[torch.arange(num_points, device=cfg.device) % asked.shape[0]]

        images = self._run(
            noise,
            y,
            sampler=sampler,
            steps=steps,
            spacing=spacing,
            eta=0.0,
            guidance=guidance,
            guidance_rescale=guidance_rescale,
            batch_size=None,
            generator=None,
            keep_on_device=output == "model",
        )
        return self._format(images, output)

    def _run(
        self,
        noise: torch.Tensor,
        y: torch.Tensor | None,
        *,
        sampler: str | None,
        steps: int | None,
        spacing: str | None,
        eta: float,
        guidance: float | None,
        guidance_rescale: float | None,
        batch_size: int | None,
        generator: torch.Generator | None,
        keep_on_device: bool,
    ) -> torch.Tensor:
        """Run the sampler over `noise`, in batches, and return model-space images."""
        cfg = self.config
        draw = get_sampler(cfg.sampler if sampler is None else sampler)
        scale = cfg.guidance if guidance is None else guidance
        rescale = cfg.guidance_rescale if guidance_rescale is None else guidance_rescale
        total = noise.shape[0]
        batch = total if batch_size is None else min(batch_size, total)

        chunks = []
        for start in range(0, total, batch):
            stop = min(start + batch, total)
            chunk = draw(
                self.diffusion,
                stop - start,
                self.image_shape,
                cfg.device,
                num_steps=steps if steps is not None else cfg.sample_steps,
                eta=eta,
                model=conditioned(
                    self.net,
                    None if y is None else y[start:stop],
                    num_classes=cfg.num_classes,
                    scale=scale,
                    rescale=rescale,
                ),
                noise=noise[start:stop],
                generator=generator,
                spacing=cfg.sample_spacing if spacing is None else spacing,
            )
            chunks.append(chunk if keep_on_device else chunk.cpu())
        return torch.cat(chunks)

    @staticmethod
    def _format(images: torch.Tensor, output: Output) -> torch.Tensor:
        return images if output == "model" else denormalize(images)


def load(
    checkpoint: str | Path, *, device: str | None = None, precision: str = DEFAULT_PRECISION
) -> Pipeline:
    """Load a checkpoint for sampling. Shorthand for :meth:`Pipeline.from_checkpoint`."""
    return Pipeline.from_checkpoint(checkpoint, device=device, precision=precision)


def save_images(
    images: torch.Tensor,
    path: str | Path,
    *,
    nrow: int = 8,
    individual: bool = False,
) -> Path:
    """Write images in [0, 1] as one grid, and optionally one file each.

    Args:
        images: ``(N, C, H, W)``, as :meth:`Pipeline.sample` returns them.
        path: the grid's path. Parent directories are created.
        nrow: images per row.
        individual: also write ``<stem>_0000<suffix>`` and so on beside it.

    Returns:
        The grid's path.
    """
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    save_image(images, out, nrow=nrow)
    if individual:
        for index, image in enumerate(images):
            save_image(image, out.with_name(f"{out.stem}_{index:04d}{out.suffix}"))
    return out


def to_pil(images: torch.Tensor) -> list[Any]:
    """Convert images in [0, 1] to a list of :class:`PIL.Image.Image`.

    Args:
        images: ``(N, C, H, W)`` in [0, 1], as :meth:`Pipeline.sample` returns them.

    Returns:
        One PIL image per input, greyscale or RGB to match the channels.
    """
    from torchvision.transforms.functional import to_pil_image

    return [to_pil_image(image.detach().cpu()) for image in images]
