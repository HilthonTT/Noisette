"""Noisette: small, readable diffusion models in PyTorch.

The names here are the stable public API; everything else is importable from
its subpackage but may move between minor versions.

Sampling from a trained checkpoint::

    import noisette

    pipe = noisette.load("checkpoints/best.pt")
    images = pipe.sample(16, labels=[7], sampler="dpmpp", steps=20, seed=0)
    noisette.save_images(images, "sevens.png")

Training::

    noisette.train("configs/mnist.toml", num_epochs=5)

Extending — every name a config can give is a registry entry, and new ones
can be added in code or by another package's entry points::

    @noisette.register_sampler("euler")
    def euler(diffusion, num_samples, size, device, **kwargs): ...

See :mod:`noisette.registry`.

Attributes are imported on first use, so ``import noisette`` is cheap and the
CLI starts without loading what a command does not need.
"""

from importlib import import_module
from typing import TYPE_CHECKING, Any

from noisette.version import __version__

if TYPE_CHECKING:
    from noisette.data.datasets import DATASETS, DatasetSpec, register_dataset
    from noisette.diffusion.ddim import SPACINGS, register_spacing
    from noisette.diffusion.gaussian_diffusion import Diffusion
    from noisette.diffusion.samplers import SAMPLERS, Sampler, register_sampler
    from noisette.diffusion.schedules import SCHEDULES, register_schedule
    from noisette.generation.pipeline import Pipeline, load, save_images, to_pil
    from noisette.models.architectures import (
        ARCHITECTURES,
        Denoiser,
        NetworkSpec,
        register_architecture,
    )
    from noisette.registry import Registry
    from noisette.training.config import TrainConfig, load_config, resolve_config
    from noisette.training.interrupt import TrainingCancelled
    from noisette.training.observer import TrainObserver
    from noisette.training.train import train

_EXPORTS: dict[str, str] = {
    # Sampling
    "Pipeline": "noisette.generation.pipeline",
    "load": "noisette.generation.pipeline",
    "save_images": "noisette.generation.pipeline",
    "to_pil": "noisette.generation.pipeline",
    # Training
    "train": "noisette.training.train",
    "TrainConfig": "noisette.training.config",
    "load_config": "noisette.training.config",
    "resolve_config": "noisette.training.config",
    "TrainObserver": "noisette.training.observer",
    "TrainingCancelled": "noisette.training.interrupt",
    "Diffusion": "noisette.diffusion.gaussian_diffusion",
    # Extension points
    "Registry": "noisette.registry",
    "SAMPLERS": "noisette.diffusion.samplers",
    "Sampler": "noisette.diffusion.samplers",
    "register_sampler": "noisette.diffusion.samplers",
    "SPACINGS": "noisette.diffusion.ddim",
    "register_spacing": "noisette.diffusion.ddim",
    "SCHEDULES": "noisette.diffusion.schedules",
    "register_schedule": "noisette.diffusion.schedules",
    "DATASETS": "noisette.data.datasets",
    "DatasetSpec": "noisette.data.datasets",
    "register_dataset": "noisette.data.datasets",
    "ARCHITECTURES": "noisette.models.architectures",
    "Denoiser": "noisette.models.architectures",
    "NetworkSpec": "noisette.models.architectures",
    "register_architecture": "noisette.models.architectures",
}

__all__ = [
    "ARCHITECTURES",
    "DATASETS",
    "SAMPLERS",
    "SCHEDULES",
    "SPACINGS",
    "DatasetSpec",
    "Denoiser",
    "Diffusion",
    "NetworkSpec",
    "Pipeline",
    "Registry",
    "Sampler",
    "TrainConfig",
    "TrainObserver",
    "TrainingCancelled",
    "__version__",
    "load",
    "load_config",
    "register_architecture",
    "register_dataset",
    "register_sampler",
    "register_schedule",
    "register_spacing",
    "resolve_config",
    "save_images",
    "to_pil",
    "train",
]


def __getattr__(name: str) -> Any:
    """Import a public name from the module that defines it, on first use."""
    module = _EXPORTS.get(name)
    if module is None:
        raise AttributeError(f"module 'noisette' has no attribute {name!r}")
    value = getattr(import_module(module), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    """List the public API alongside the module's own attributes."""
    return sorted({*globals(), *_EXPORTS})
