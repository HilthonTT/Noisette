"""The samplers a checkpoint can be drawn from, by name.

A sampler is a function over a trained process, not a property of it, so which
one to use is a runtime choice: the same checkpoint can be drawn from with
either. This module is the one place that knows the set of them, so the CLI,
the config, the training loop's per-epoch grids and the FID command all agree
on the names without importing each other.
"""

from collections.abc import Callable
from typing import Protocol, cast, overload

import torch
import torch.nn as nn

from noisette.diffusion.ddim import ddim_sample
from noisette.diffusion.dpm_solver import dpmpp_sample
from noisette.diffusion.gaussian_diffusion import Diffusion
from noisette.diffusion.heun import heun_sample
from noisette.diffusion.plms import plms_sample
from noisette.registry import Registry

__all__ = [
    "DEFAULT_SAMPLER",
    "SAMPLERS",
    "Sampler",
    "get_sampler",
    "register_sampler",
    "sampler_names",
]


class Sampler(Protocol):
    """The call signature every sampler shares.

    Keyword-for-keyword the signature of
    :func:`~noisette.diffusion.ddim.ddim_sample`, which is the reference
    implementation; a sampler that cannot honour an argument — `eta`, for the
    deterministic solvers — raises rather than ignoring it.
    """

    def __call__(
        self,
        diffusion: Diffusion,
        num_samples: int,
        size: tuple[int, ...],
        device: torch.device | str,
        num_steps: int = ...,
        eta: float = ...,
        model: nn.Module | None = ...,
        timesteps: torch.Tensor | None = ...,
        clip_denoised: bool = ...,
        noise: torch.Tensor | None = ...,
        generator: torch.Generator | None = ...,
        spacing: str = ...,
    ) -> torch.Tensor:
        """Draw ``num_samples`` images. See :func:`ddim_sample` for the arguments."""
        ...


SAMPLERS: Registry[Sampler] = Registry("sampler", entry_point_group="noisette.samplers")
"""Name to sampler.

Extend it with :func:`register_sampler`, or from another package through the
``noisette.samplers`` entry-point group; see :mod:`noisette.registry`.

``ddim`` is the safe default and the only one that can be made stochastic;
the other three are deterministic ODE solvers that buy their accuracy in
different currencies. ``dpmpp`` reaches second order by reusing the previous
step's evaluation, so a step costs what a DDIM step costs — the fast one, and
the one to reach for at 15 to 20 steps. ``heun`` reaches second order by
evaluating twice per step, which is more expensive per step but correct from
the first one rather than the second. ``plms`` reaches fourth order from three
steps of history at one evaluation per step, and wants 20 steps or more for the
order ramp to pay for itself.

Which of them wins is a property of the model, not of the list: ``fid --kid``
at a fixed number of *network evaluations* is the comparison that settles it,
and ``heun`` spends two of those per step where the rest spend one.
"""

SAMPLERS.register("ddim", ddim_sample)
SAMPLERS.register("dpmpp", dpmpp_sample)
SAMPLERS.register("heun", heun_sample)
SAMPLERS.register("plms", plms_sample)


@overload
def register_sampler[F: Callable[..., torch.Tensor]](
    name: str, sampler: None = None, *, replace: bool = False
) -> Callable[[F], F]: ...


@overload
def register_sampler[F: Callable[..., torch.Tensor]](
    name: str, sampler: F, *, replace: bool = False
) -> F: ...


def register_sampler[F: Callable[..., torch.Tensor]](
    name: str, sampler: F | None = None, *, replace: bool = False
) -> F | Callable[[F], F]:
    """Register a sampler under a name, directly or as a decorator.

    The function is called with :class:`Sampler`'s arguments; a wrapper that
    forwards ``**kwargs`` to another sampler is fine. Once registered, the
    name works everywhere a built-in one does: ``--sampler``, the ``sampler``
    config field, the per-epoch grids, ``fid`` and the server.

    Args:
        name: the name to register it under.
        sampler: the function, or None to use this as a decorator.
        replace: allow overriding an existing registration.

    Returns:
        `sampler`, or a decorator that registers its argument and returns it.
    """
    if sampler is None:

        def decorator(fn: F) -> F:
            return register_sampler(name, fn, replace=replace)

        return decorator
    SAMPLERS.register(name, cast(Sampler, sampler), replace=replace)
    return sampler


DEFAULT_SAMPLER = "ddim"
"""What a config that says nothing gets, and what every checkpoint so far used."""


def sampler_names() -> tuple[str, ...]:
    """The registered sampler names.

    Returns:
        The keys of :data:`SAMPLERS`, sorted, for error messages and CLI choices.
    """
    return SAMPLERS.names()


def get_sampler(name: str) -> Sampler:
    """Resolve a sampler name to the function that implements it.

    Args:
        name: a key of :data:`SAMPLERS`.

    Returns:
        The sampler.

    Raises:
        ValueError: if no sampler is registered under that name.
    """
    return SAMPLERS.lookup(name)
