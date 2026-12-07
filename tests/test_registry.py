from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from noisette import registry as registry_module
from noisette.data.datasets import DATASETS, DatasetSpec, dataset_names, register_dataset
from noisette.diffusion.schedules import SCHEDULES, build_betas, register_schedule
from noisette.models.architectures import (
    ARCHITECTURES,
    NetworkSpec,
    build_network,
    register_architecture,
)
from noisette.models.unet import UNet
from noisette.registry import Registry
from noisette.training.config import TrainConfig
from noisette.training.model import build_model


def _entry_point(name, obj=None, *, error=None):
    def load():
        if error is not None:
            raise error
        return obj

    return SimpleNamespace(name=name, value=f"plugin_pkg:{name}", load=load)


@pytest.fixture
def plugins(monkeypatch):
    """Stand in for importlib.metadata.entry_points, keyed by group."""
    groups: dict[str, list] = {}
    monkeypatch.setattr(
        registry_module, "entry_points", lambda *, group: list(groups.get(group, []))
    )
    return groups


def test_entries_can_be_registered_directly_or_by_decorator():
    things: Registry[int] = Registry("thing")
    assert things.register("one", 1) == 1

    @things.register("double")
    def double(x):
        return 2 * x

    assert things["one"] == 1
    assert things.lookup("double") is double
    assert things.names() == ("double", "one")
    assert set(things) == {"one", "double"}
    assert len(things) == 2


def test_a_taken_name_needs_replace_to_be_overwritten():
    things: Registry[int] = Registry("thing")
    things.register("one", 1)
    with pytest.raises(ValueError, match="already registered"):
        things.register("one", 2)
    things.register("one", 2, replace=True)
    assert things["one"] == 2
    things["one"] = 3
    assert things["one"] == 3


@pytest.mark.parametrize("name", ["", "has space", "-leading", "semi;colon", 7])
def test_malformed_names_are_refused(name):
    with pytest.raises(ValueError, match="name must be"):
        Registry("thing").register(name, 1)


def test_an_unknown_name_lists_what_there_is():
    things: Registry[int] = Registry("widget")
    things.register("a", 1)
    things.register("b", 2)
    with pytest.raises(ValueError, match=r"unknown widget 'c', expected one of a, b"):
        things.lookup("c")
    with pytest.raises(KeyError):
        things["c"]


def test_entries_can_be_removed():
    things: Registry[int] = Registry("thing")
    things.register("a", 1)
    assert things.unregister("a") == 1
    assert "a" not in things
    with pytest.raises(ValueError, match="unknown thing"):
        things.unregister("a")


def test_plugins_load_on_first_use(plugins):
    plugins["test.things"] = [_entry_point("from_plugin", 42)]
    things: Registry[int] = Registry("thing", entry_point_group="test.things")
    things.register("builtin", 1)

    assert things.names() == ("builtin", "from_plugin")
    assert things["from_plugin"] == 42


def test_a_plugin_that_fails_to_load_is_skipped_with_a_warning(plugins):
    plugins["test.things"] = [
        _entry_point("broken", error=ImportError("no module named torch_nightly")),
        _entry_point("fine", 2),
    ]
    things: Registry[int] = Registry("thing", entry_point_group="test.things")
    with pytest.warns(RuntimeWarning, match="could not load thing plugin 'broken'"):
        names = things.names()
    assert names == ("fine",)


def test_a_plugin_cannot_take_a_builtin_name(plugins):
    plugins["test.things"] = [_entry_point("builtin", 99)]
    things: Registry[int] = Registry("thing", entry_point_group="test.things")
    things.register("builtin", 1)
    with pytest.warns(RuntimeWarning, match="already registered"):
        assert things["builtin"] == 1


def test_the_builtin_registries_read_their_own_entry_point_groups():
    groups = {
        "noisette.samplers",
        "noisette.spacings",
        "noisette.schedules",
        "noisette.datasets",
        "noisette.architectures",
    }
    from noisette.diffusion.ddim import SPACINGS
    from noisette.diffusion.samplers import SAMPLERS

    found = {r.entry_point_group for r in (SAMPLERS, SPACINGS, SCHEDULES, DATASETS, ARCHITECTURES)}
    assert found == groups


# Datasets -------------------------------------------------------------------


@pytest.fixture
def cleanup():
    """Unregister whatever a test adds to a built-in registry."""
    added: list[tuple[Registry, str]] = []
    yield added
    for reg, name in added:
        if name in reg:
            reg.unregister(name)


def test_register_dataset_makes_a_name_a_config_can_use(cleanup):
    @register_dataset("dots", channels=1, native_size=8, num_classes=2)
    def dots(root, train, download, transform):
        return []

    cleanup.append((DATASETS, "dots"))
    assert DATASETS["dots"] == DatasetSpec(
        name="dots", channels=1, native_size=8, num_classes=2, hflip=False, builder=dots
    )
    assert "dots" in dataset_names()
    assert TrainConfig(dataset="dots", image_size=8, device="cpu").dataset_spec().channels == 1


def test_the_folder_name_is_reserved():
    with pytest.raises(ValueError, match="reserved"):
        register_dataset("folder", list, channels=3, native_size=32)


def test_a_spec_must_be_filed_under_its_own_name():
    spec = DatasetSpec(
        name="a", channels=1, native_size=8, num_classes=0, hflip=False, builder=list
    )
    with pytest.raises(ValueError, match="registered as 'b'"):
        DATASETS.register("b", spec)


# Schedules ------------------------------------------------------------------


def test_a_registered_schedule_reaches_the_model(cleanup):
    @register_schedule("flat")
    def flat(num_timesteps, *, beta_start, beta_end):
        return torch.full((num_timesteps,), 0.01)

    cleanup.append((SCHEDULES, "flat"))
    cfg = TrainConfig(
        schedule="flat",
        num_timesteps=10,
        sample_steps=5,
        val_steps=5,
        base_channels=8,
        channel_mult=(1,),
        attn_resolutions=(),
        device="cpu",
    )
    diffusion = build_model(cfg)
    assert torch.allclose(diffusion.betas, torch.full((10,), 0.01))


def test_an_unknown_schedule_fails_while_the_config_is_read():
    with pytest.raises(ValueError, match="unknown schedule 'nope', expected one of cosine, linear"):
        TrainConfig(schedule="nope", device="cpu")


@pytest.mark.parametrize(
    ("betas", "message"),
    [(torch.full((5,), 0.01), "1-D tensor of 10"), (torch.full((10,), 1.5), "outside")],
)
def test_build_betas_checks_what_a_schedule_returns(cleanup, betas, message):
    register_schedule("bad", lambda num_timesteps, **_: betas)
    cleanup.append((SCHEDULES, "bad"))
    with pytest.raises(ValueError, match=message):
        build_betas("bad", 10)


# Architectures --------------------------------------------------------------


class Tiny(nn.Module):
    def __init__(self, spec: NetworkSpec, width: int):
        super().__init__()
        self.width = width
        self.conv = nn.Conv2d(spec.in_channels, spec.out_channels, 1)

    def forward(self, x, t, y=None):
        return self.conv(x)


def test_model_options_reach_a_registered_architecture(cleanup):
    register_architecture("tiny", lambda spec, *, width=4: Tiny(spec, width))
    cleanup.append((ARCHITECTURES, "tiny"))
    cfg = TrainConfig(architecture="tiny", model_options={"width": 7}, device="cpu")
    net = build_model(cfg).net
    assert isinstance(net, Tiny)
    assert net.width == 7


def test_a_misspelt_model_option_names_the_table(cleanup):
    register_architecture("tiny", lambda spec, *, width=4: Tiny(spec, width))
    cleanup.append((ARCHITECTURES, "tiny"))
    cfg = TrainConfig(architecture="tiny", model_options={"widht": 7}, device="cpu")
    with pytest.raises(ValueError, match="rejected model_options"):
        build_model(cfg)


def test_an_architecture_must_build_a_module(cleanup):
    register_architecture("not_a_net", lambda spec: "hello")
    cleanup.append((ARCHITECTURES, "not_a_net"))
    with pytest.raises(ValueError, match=r"must build an nn\.Module"):
        build_network("not_a_net", NetworkSpec(1, 1, 8), {})


def test_an_unknown_architecture_fails_while_the_config_is_read():
    with pytest.raises(ValueError, match="unknown architecture 'dit'"):
        TrainConfig(architecture="dit", device="cpu")


def test_the_unet_reads_its_own_fields_and_extra_options():
    cfg = TrainConfig(
        base_channels=8,
        channel_mult=(1,),
        attn_resolutions=(16,),
        image_size=16,
        model_options={"num_heads": 2},
        device="cpu",
    )
    net = build_model(cfg).net
    assert isinstance(net, UNet)
    assert net.init_conv.out_channels == 8


def test_model_options_may_not_repeat_a_unet_field():
    with pytest.raises(ValueError, match="repeats base_channels"):
        TrainConfig(model_options={"base_channels": 32}, device="cpu")


def test_model_options_must_be_a_table():
    with pytest.raises(ValueError, match="table of named values"):
        TrainConfig(model_options="wide", device="cpu")  # type: ignore[arg-type]


def test_changing_the_architecture_blocks_a_resume(cleanup):
    from noisette.training.checkpoints import check_resume_compatible

    register_architecture("tiny", lambda spec, *, width=4: Tiny(spec, width))
    cleanup.append((ARCHITECTURES, "tiny"))
    stored = TrainConfig(device="cpu")
    changed = TrainConfig(architecture="tiny", device="cpu")
    from dataclasses import asdict

    with pytest.raises(ValueError, match="architecture: checkpoint 'unet', config 'tiny'"):
        check_resume_compatible({"config": asdict(stored)}, changed)
