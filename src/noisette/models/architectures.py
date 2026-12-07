"""The networks a run can train, by name.

A config's ``architecture`` field names an entry in :data:`ARCHITECTURES`, and
its ``model_options`` table is handed to that entry as keyword arguments. Both
are stored in every checkpoint, so a checkpoint rebuilds its own network: the
only requirement on the loading side is that the architecture is registered
there too — which an entry-point plugin guarantees, and code that registers in
a script has to do before loading.

Registering a network::

    import noisette


    @noisette.register_architecture("tiny_mlp")
    def tiny_mlp(spec: noisette.NetworkSpec, *, hidden: int = 256) -> nn.Module:
        return MyMLP(spec.in_channels, spec.out_channels, spec.image_size, hidden)

and then ``architecture = "tiny_mlp"`` and ``model_options = { hidden = 512 }``
in a config.

What the network has to do is what :class:`Denoiser` spells out: take the noisy
batch, the integer timesteps and, on a conditional run, the labels, and return
a prediction the shape of the input with ``spec.out_channels`` channels.
"""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

import torch
import torch.nn as nn

from noisette.models.unet import UNet
from noisette.registry import Registry

__all__ = [
    "ARCHITECTURES",
    "DEFAULT_ARCHITECTURE",
    "ArchitectureBuilder",
    "Denoiser",
    "HalfPrecisionCapable",
    "NetworkSpec",
    "architecture_names",
    "build_network",
    "register_architecture",
]


@dataclass(frozen=True, slots=True)
class NetworkSpec:
    """What every architecture is told about the network it has to build.

    These are the facts that come from the run rather than from the
    architecture's own hyperparameters: the data decides the channels and the
    size, the parameterisation decides the output width, and the conditioning
    decides whether there are labels.

    Attributes:
        in_channels: channels of the noisy image the network receives.
        out_channels: channels it must predict. Twice `in_channels` when the
            variance is learned, since the network then also emits the variance
            interpolation.
        image_size: height and width of the (square) input.
        num_classes: label count for a conditional run, or None. The labels
            arrive as integers in ``[0, num_classes]``, where ``num_classes``
            itself is the null token classifier-free guidance trains with.
        grad_checkpoint: the config asked to trade compute for memory by
            recomputing activations in the backward pass. An architecture that
            cannot do that is free to ignore it.
    """

    in_channels: int
    out_channels: int
    image_size: int
    num_classes: int | None = None
    grad_checkpoint: bool = False


@runtime_checkable
class Denoiser(Protocol):
    """The call every registered network must answer.

    ``y`` is omitted, or None, on an unconditional run; a conditional network
    given None should predict unconditionally, as if every label were null.
    """

    def __call__(
        self, x: torch.Tensor, t: torch.Tensor, y: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Map ``(B, C, H, W)`` noisy images at timesteps ``(B,)`` to a prediction."""
        ...


@runtime_checkable
class HalfPrecisionCapable(Protocol):
    """A network that can hold its own weights in float16.

    Only needed for ``full_fp16``; autocast works with any network.
    """

    def convert_to_fp16(self) -> None:
        """Put the weights that should be half precision into float16, in place."""
        ...

    def convert_to_fp32(self) -> None:
        """Undo :meth:`convert_to_fp16`."""
        ...


ArchitectureBuilder = Callable[..., nn.Module]
"""How an architecture is registered: ``builder(spec, **options) -> nn.Module``.

The first positional argument is the :class:`NetworkSpec`; the keyword
arguments are the config's ``model_options``, so the builder's own signature
is what documents and validates them.
"""


ARCHITECTURES: Registry[ArchitectureBuilder] = Registry(
    "architecture", entry_point_group="noisette.architectures"
)
"""Name to network factory. ``unet`` is the DDPM U-Net and the default."""

DEFAULT_ARCHITECTURE = "unet"

register_architecture = ARCHITECTURES.register
"""Register an :class:`ArchitectureBuilder` under a name, directly or as a decorator."""


@register_architecture("unet")
def unet(
    spec: NetworkSpec,
    /,
    *,
    base_channels: int = 64,
    channel_mult: tuple[int, ...] = (1, 2, 2),
    num_res_blocks: int = 2,
    attn_resolutions: tuple[int, ...] = (16,),
    dropout: float = 0.1,
    num_heads: int = 4,
) -> nn.Module:
    """The DDPM U-Net; see :class:`~noisette.models.unet.UNet` for the options."""
    return UNet(
        in_channels=spec.in_channels,
        out_channels=spec.out_channels,
        base_channels=base_channels,
        channel_mult=tuple(channel_mult),
        num_res_blocks=num_res_blocks,
        attn_resolutions=tuple(attn_resolutions),
        dropout=dropout,
        image_size=spec.image_size,
        num_heads=num_heads,
        num_classes=spec.num_classes,
        use_checkpoint=spec.grad_checkpoint,
    )


def architecture_names() -> tuple[str, ...]:
    """The registered architecture names, sorted."""
    return ARCHITECTURES.names()


def build_network(name: str, spec: NetworkSpec, options: Mapping[str, Any]) -> nn.Module:
    """Build a registered architecture.

    Args:
        name: a key of :data:`ARCHITECTURES`.
        spec: what the run requires of the network.
        options: the architecture's own keyword arguments.

    Returns:
        The untrained network.

    Raises:
        ValueError: if the name is unknown, an option is not one the
            architecture takes, or what it built is not an ``nn.Module``.
    """
    builder = ARCHITECTURES.lookup(name)
    try:
        net = builder(spec, **options)
    except TypeError as exc:
        # The usual cause is a misspelt model_options key, which Python reports
        # as an unexpected keyword argument; say which config table it was.
        if "argument" in str(exc):
            raise ValueError(f"architecture {name!r} rejected model_options: {exc}") from exc
        raise
    if not isinstance(net, nn.Module):
        raise ValueError(f"architecture {name!r} must build an nn.Module, got {type(net).__name__}")
    return net
