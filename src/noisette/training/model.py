"""Building the diffusion process a config describes.

Separate from the training loop on purpose: sampling, evaluation, FID and the
server all have to rebuild a checkpoint's model before they can load its
weights, and none of them should have to import a training loop to do it.
"""

from noisette.diffusion.ddpm import DDPM
from noisette.diffusion.gaussian_diffusion import (
    Diffusion,
    GaussianDiffusion,
    LossType,
    LossWeighting,
    ModelMeanType,
    ModelVarType,
)
from noisette.diffusion.schedules import build_betas, enforce_zero_terminal_snr
from noisette.diffusion.timesteps import timestep_sampler
from noisette.models.architectures import NetworkSpec, build_network
from noisette.training.config import TrainConfig

__all__ = ["build_model"]


def build_model(cfg: TrainConfig) -> Diffusion:
    """Construct the network the config names and wrap it in the diffusion process.

    The network comes from the architecture registry — the U-Net unless
    ``architecture`` says otherwise; see
    :mod:`noisette.models.architectures` — and the betas from the schedule
    registry.

    The parameterisation fields pick the process:
    :class:`~noisette.diffusion.ddpm.DDPM` for the default
    epsilon/fixed-small/MSE combination it was written for, and
    :class:`~noisette.diffusion.gaussian_diffusion.GaussianDiffusion` for
    anything else — the loss weighting, the timestep sampler and ``zero_snr``
    each count as "anything else", since
    :class:`~noisette.diffusion.ddpm.DDPM` has no way to express them. A
    learned variance also doubles the network's output channels, since it
    emits the variance parameters alongside the mean.
    ``num_classes`` gives the U-Net a label embedding; the process itself is
    unchanged, since conditioning is carried by the network alone.

    Args:
        cfg: run configuration.

    Returns:
        An untrained diffusion process on the CPU.
    """
    mean_type, var_type, loss_type, weighting = cfg.diffusion_types()
    channels = cfg.dataset_spec().channels
    spec = NetworkSpec(
        in_channels=channels,
        out_channels=channels * (2 if var_type.is_learned else 1),
        image_size=cfg.image_size,
        num_classes=cfg.num_classes,
        grad_checkpoint=cfg.grad_checkpoint,
    )
    net = build_network(cfg.architecture, spec, cfg.model_options_for_build())
    betas = build_betas(
        cfg.schedule, cfg.num_timesteps, beta_start=cfg.beta_start, beta_end=cfg.beta_end
    )
    if cfg.zero_snr:
        betas = enforce_zero_terminal_snr(betas)

    plain = (mean_type, var_type, loss_type, weighting) == (
        ModelMeanType.EPSILON,
        ModelVarType.FIXED_SMALL,
        LossType.MSE,
        LossWeighting.UNIFORM,
    )
    if plain and cfg.timestep_sampler == "uniform" and not cfg.zero_snr:
        return DDPM(eps_model=net, betas=betas, num_timesteps=cfg.num_timesteps)

    return GaussianDiffusion(
        net,
        betas=betas,
        num_timesteps=cfg.num_timesteps,
        model_mean_type=mean_type,
        model_var_type=var_type,
        loss_type=loss_type,
        loss_weighting=weighting,
        min_snr_gamma=cfg.min_snr_gamma,
        timestep_sampler=timestep_sampler(cfg.timestep_sampler, cfg.num_timesteps),
    )
