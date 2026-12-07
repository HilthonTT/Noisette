"""The public, library-facing surface: ``import noisette`` and what it offers."""

import re
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn
from PIL import Image

import noisette
from noisette.data.datasets import denormalize
from noisette.diffusion.samplers import SAMPLERS
from noisette.diffusion.schedules import SCHEDULES
from noisette.models.architectures import ARCHITECTURES, NetworkSpec
from noisette.training.checkpoints import LAST_CHECKPOINT
from noisette.training.config import TrainConfig, resolve_config

# The public names ------------------------------------------------------------


def test_every_public_name_resolves_and_is_listed():
    exported = set(
        re.findall(r'^    "(\w+)": "noisette', Path(noisette.__file__).read_text(), re.M)
    )
    assert set(noisette.__all__) == exported | {"__version__"}
    for name in noisette.__all__:
        assert getattr(noisette, name) is not None
    assert set(noisette.__all__) <= set(dir(noisette))


def test_an_unknown_attribute_is_an_attribute_error():
    with pytest.raises(AttributeError, match="no attribute 'nope'"):
        noisette.nope  # noqa: B018


# Config resolution -----------------------------------------------------------


def test_a_config_can_come_from_a_file_a_mapping_or_nothing(tmp_path):
    toml = tmp_path / "run.toml"
    toml.write_text("[data]\nimage_size = 16\n[model]\nbase_channels = 8\nchannel_mult = [1]\n")

    from_file = resolve_config(toml, device="cpu")
    from_str = resolve_config(str(toml), device="cpu")
    from_map = resolve_config(
        {"data": {"image_size": 16}, "model": {"base_channels": 8, "channel_mult": [1]}},
        device="cpu",
    )
    assert from_file == from_str == from_map
    assert from_file.channel_mult == (1,)
    assert resolve_config(device="cpu") == TrainConfig(device="cpu")


def test_overrides_are_coerced_like_a_file(tmp_path):
    cfg = resolve_config(None, ckpt_dir=str(tmp_path / "ck"), attn_resolutions=[8], device="cpu")
    assert cfg.ckpt_dir == tmp_path / "ck"
    assert cfg.attn_resolutions == (8,)


def test_overrides_are_validated():
    with pytest.raises(ValueError, match="unknown config field"):
        resolve_config(None, learning_rate=1e-3)
    with pytest.raises(ValueError, match="lr must be positive"):
        TrainConfig(device="cpu").with_overrides(lr=-1.0)


def test_model_options_is_a_table_wherever_it_is_written(tmp_path):
    inside = tmp_path / "inside.toml"
    inside.write_text("[model]\nmodel_options = { num_heads = 2 }\n")
    top = tmp_path / "top.toml"
    top.write_text("[model_options]\nnum_heads = 2\n")
    assert noisette.load_config(inside).model_options == {"num_heads": 2}
    assert noisette.load_config(top).model_options == {"num_heads": 2}


# End to end: plug everything in, train, load, sample --------------------------


class ToyDenoiser(nn.Module):
    """The smallest network that honours the Denoiser contract."""

    def __init__(self, spec: NetworkSpec, width: int) -> None:
        super().__init__()
        self.inp = nn.Conv2d(spec.in_channels, width, 3, padding=1)
        self.time = nn.Linear(1, width)
        self.labels = nn.Embedding(spec.num_classes + 1, width) if spec.num_classes else None
        self.out = nn.Conv2d(width, spec.out_channels, 3, padding=1)

    def forward(self, x, t, y=None):
        h = self.inp(x) + self.time(t.float().unsqueeze(1) / 10)[:, :, None, None]
        if self.labels is not None:
            if y is None:
                y = torch.full((x.shape[0],), self.labels.num_embeddings - 1, device=x.device)
            h = h + self.labels(y)[:, :, None, None]
        return self.out(torch.nn.functional.silu(h))


@pytest.fixture
def plugged_in():
    """Register a toy dataset, architecture, schedule and sampler for one test."""

    @noisette.register_dataset("toy_squares", channels=1, native_size=8, num_classes=2)
    def toy_squares(root, train, download, transform):
        rng = np.random.default_rng(0 if train else 1)
        images = [
            Image.fromarray((rng.random((8, 8)) * 255).astype(np.uint8), mode="L") for _ in range(8)
        ]
        return [(transform(image), index % 2) for index, image in enumerate(images)]

    noisette.register_architecture("toy", lambda spec, *, width=8: ToyDenoiser(spec, width))
    noisette.register_schedule(
        "gentle", lambda n, *, beta_start, beta_end: torch.linspace(1e-3, 0.2, n)
    )

    calls = []

    @noisette.register_sampler("counting")
    def counting(diffusion, num_samples, size, device, **kwargs):
        calls.append(num_samples)
        return SAMPLERS["ddim"](diffusion, num_samples, size, device, **kwargs)

    yield calls
    noisette.DATASETS.unregister("toy_squares")
    ARCHITECTURES.unregister("toy")
    SCHEDULES.unregister("gentle")
    SAMPLERS.unregister("counting")


@pytest.fixture
def trained(plugged_in, tmp_path):
    noisette.train(
        {
            "data": {"dataset": "toy_squares", "image_size": 8, "batch_size": 4},
            "model": {"architecture": "toy", "model_options": {"width": 6}},
        },
        num_workers=0,
        num_classes=2,
        class_dropout=0.1,
        guidance=1.5,
        schedule="gentle",
        num_timesteps=10,
        sample_steps=4,
        val_steps=4,
        val_batches=1,
        num_epochs=1,
        sample_every=0,
        amp=False,
        device="cpu",
        log_console=False,
        ckpt_dir=str(tmp_path / "ck"),
        out_dir=str(tmp_path / "out"),
        log_dir=str(tmp_path / "log"),
    )
    return tmp_path / "ck" / LAST_CHECKPOINT


def test_a_plugged_in_run_round_trips_through_its_checkpoint(trained):
    pipe = noisette.load(trained, device="cpu")
    assert isinstance(pipe.net, ToyDenoiser)
    assert pipe.config.architecture == "toy"
    assert pipe.config.model_options == {"width": 6}
    assert pipe.image_shape == (1, 8, 8)
    assert pipe.num_classes == 2


def test_sample_returns_pixels_and_is_reproducible_by_seed(trained):
    pipe = noisette.load(trained, device="cpu")
    torch.manual_seed(123)
    before = torch.get_rng_state()

    first = pipe.sample(4, labels=[1], seed=7)
    second = pipe.sample(4, labels=[1], seed=7)

    assert first.shape == (4, 1, 8, 8)
    assert first.min() >= 0 and first.max() <= 1
    assert torch.equal(first, second)
    assert torch.equal(torch.get_rng_state(), before), "a seeded draw touched the global RNG"


def test_sample_counts_default_from_labels_or_noise(trained):
    pipe = noisette.load(trained, device="cpu")
    assert pipe.sample(labels=[0, 1, 0]).shape[0] == 3
    assert pipe.sample(noise=torch.randn(5, 1, 8, 8)).shape[0] == 5
    assert pipe.sample().shape[0] == 8


def test_the_same_noise_gives_the_same_images(trained):
    pipe = noisette.load(trained, device="cpu")
    noise = torch.randn(2, 1, 8, 8)
    assert torch.equal(pipe.sample(noise=noise, labels=[0]), pipe.sample(noise=noise, labels=[0]))


def test_noise_of_the_wrong_shape_is_refused(trained):
    pipe = noisette.load(trained, device="cpu")
    with pytest.raises(ValueError, match="noise must have shape"):
        pipe.sample(2, noise=torch.randn(2, 3, 8, 8))


def test_model_output_stays_in_model_space(trained):
    pipe = noisette.load(trained, device="cpu")
    raw = pipe.sample(2, seed=0, output="model")
    pixels = pipe.sample(2, seed=0)
    assert torch.allclose(denormalize(raw), pixels)
    with pytest.raises(ValueError, match="output must be"):
        pipe.sample(2, output="pil")  # type: ignore[arg-type]


def test_a_registered_sampler_is_used_by_name(trained, plugged_in):
    pipe = noisette.load(trained, device="cpu")
    pipe.sample(3, sampler="counting", batch_size=2)
    assert plugged_in == [2, 1]


def test_interpolate_walks_between_two_seeds(trained):
    pipe = noisette.load(trained, device="cpu")
    walk = pipe.interpolate(5, seed_start=0, seed_end=1, label=1)
    assert walk.shape == (5, 1, 8, 8)
    again = pipe.interpolate(5, seed_start=0, seed_end=1, label=1)
    assert torch.equal(walk, again)


def test_images_convert_to_pil_and_save(trained, tmp_path):
    pipe = noisette.load(trained, device="cpu")
    images = pipe.sample(3, seed=0)
    pil = noisette.to_pil(images)
    assert [image.size for image in pil] == [(8, 8)] * 3
    assert pil[0].mode == "L"

    grid = noisette.save_images(images, tmp_path / "out" / "grid.png", individual=True)
    assert grid.exists()
    assert sorted(p.name for p in grid.parent.glob("grid_*.png")) == [
        "grid_0000.png",
        "grid_0001.png",
        "grid_0002.png",
    ]


def test_a_checkpoint_needs_its_architecture_registered_to_load(trained):
    builder = ARCHITECTURES.unregister("toy")
    try:
        with pytest.raises(ValueError, match="unknown architecture 'toy'"):
            noisette.load(trained, device="cpu")
    finally:
        ARCHITECTURES.register("toy", builder)
