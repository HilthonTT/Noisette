# Using Noisette as a library

Everything the CLI does is available from Python, and every name a config gives
— sampler, timestep spacing, noise schedule, dataset, network — can be extended
without touching Noisette itself.

- [Sampling](#sampling)
- [Training](#training)
- [Extending](#extending)
  - [A dataset](#a-dataset)
  - [A network](#a-network)
  - [A sampler, spacing or schedule](#a-sampler-spacing-or-schedule)
  - [Shipping it as a plugin](#shipping-it-as-a-plugin)
  - [From the command line](#from-the-command-line)
- [What is stable](#what-is-stable)

Runnable versions of everything here are in [`examples/`](../../examples/).

## Sampling

```python
import noisette

pipe = noisette.load("checkpoints/best.pt")  # CUDA when available
images = pipe.sample(16, labels=[7], sampler="dpmpp", steps=20, seed=0)
noisette.save_images(images, "sevens.png")
```

`sample` returns an `(N, C, H, W)` tensor in [0, 1] on the CPU. Pass
`output="model"` for the raw [-1, 1] output left on the device, and
`noisette.to_pil(images)` converts to PIL images.

Every option left out falls back to what the checkpoint was trained with:

| Argument | Meaning |
| :-- | :-- |
| `num_images` | How many. Defaults to `len(labels)`, or to `noise.shape[0]`, or to 8 |
| `labels` | Classes, cycled over the images. Conditional models only |
| `sampler`, `steps`, `spacing`, `eta` | The reverse chain; see [Sampling](sampling.md) |
| `guidance`, `guidance_rescale` | Classifier-free guidance |
| `seed` | Seeds the latents through a private generator; the global RNG is untouched |
| `noise` | The starting latents themselves, to redraw the same images with other settings |
| `batch_size` | Bounds memory without changing which images are drawn |

`pipe.interpolate(10, seed_start=0, seed_end=1, label=3)` draws a walk between
two latents. `pipe.config` is the full `TrainConfig` the checkpoint was trained
with; `pipe.image_shape`, `pipe.num_classes` and `pipe.device` are shortcuts.

`load(..., precision="fp16")` (or `"bf16"`, `"auto"`) runs the network in half
precision; float32 is the default because it is the only one whose output does
not depend on the hardware.

## Training

```python
noisette.train("configs/mnist.toml", num_epochs=5, lr=1e-4)
```

The first argument is a `TrainConfig`, a TOML path, a mapping shaped like a
config file (tables allowed), or nothing for the defaults. Keyword arguments
override fields and are validated and coerced the way a TOML file's values are,
so `ckpt_dir="runs/a"` becomes a `Path`. `noisette.resolve_config` does the same
without training, and `cfg.with_overrides(...)` copies a config with changes.

`train` returns the trained process with its EMA weights loaded. To sample from
it without a round trip through disk:

```python
cfg = noisette.resolve_config("configs/smoke.toml")
diffusion = noisette.train(cfg)
pipe = noisette.Pipeline(diffusion=diffusion, net=diffusion.net, config=cfg)
```

Pass `observer=` a `noisette.TrainObserver` to receive every batch and epoch
event — it is how the TUI watches a run.

## Extending

### A dataset

Any torchvision dataset with the usual `(root, train, download, transform)`
signature registers as it is:

```python
from torchvision.datasets import KMNIST

noisette.register_dataset("kmnist", KMNIST, channels=1, native_size=28, num_classes=10)
noisette.train("configs/mnist.toml", dataset="kmnist")
```

Anything else is a function with that signature. It receives a `transform` that
resizes and scales PIL images to [-1, 1], and returns a dataset of
`(image, label)` pairs; an unlabelled dataset returns 0 for every label and
leaves `num_classes` at 0. For a plain directory of images there is nothing to
register: use `dataset = "folder"`, see
[Configuration](configuration.md#training-on-your-own-images).

### A network

An architecture is a function from a `NetworkSpec` plus its own keyword options
to an `nn.Module`:

```python
@noisette.register_architecture("tiny_cnn")
def tiny_cnn(spec: noisette.NetworkSpec, *, width: int = 64, depth: int = 6) -> nn.Module:
    return TinyCNN(spec.in_channels, spec.out_channels, spec.num_classes, width, depth)
```

```toml
[model]
architecture = "tiny_cnn"
model_options = { width = 96, depth = 8 }
```

`NetworkSpec` carries what the run decides: `in_channels`, `out_channels`
(doubled when the variance is learned), `image_size`, `num_classes` and
`grad_checkpoint`. The module is called as `net(x, t, y=None)`:

- `x` is the noisy batch, `(B, C, H, W)`; `t` the integer timesteps, `(B,)`.
- `y` is given on a conditional run: integer labels in `[0, num_classes]`,
  where `num_classes` itself is the null label classifier-free guidance trains.
  `y=None` should predict unconditionally.
- It returns `(B, out_channels, H, W)`.

The name and `model_options` are stored in every checkpoint and checked on
`--resume`. `full_fp16` additionally needs `convert_to_fp16` and
`convert_to_fp32` methods; autocast (`amp`) works with any network.

For the built-in `unet`, the five top-level U-Net fields (`base_channels`,
`channel_mult`, `num_res_blocks`, `attn_resolutions`, `dropout`) still apply,
and `model_options` adds the rest — `num_heads`, for instance.

### A sampler, spacing or schedule

```python
@noisette.register_sampler("ddim_karras")
def ddim_karras(diffusion, num_samples, size, device, **kwargs):
    kwargs["spacing"] = "karras"
    return noisette.SAMPLERS["ddim"](diffusion, num_samples, size, device, **kwargs)


@noisette.register_schedule("sigmoid")
def sigmoid(num_timesteps: int, *, beta_start: float, beta_end: float) -> torch.Tensor:
    ramp = torch.sigmoid(torch.linspace(-6, 6, num_timesteps, dtype=torch.float64))
    return (ramp * (beta_end - beta_start) + beta_start).float()
```

A sampler takes the arguments `noisette.Sampler` describes, the same ones
`ddim_sample` takes, and should raise rather than ignore an argument it cannot
honour. A schedule returns `num_timesteps` betas in (0, 1), and is checked for
it. A spacing is a `TimestepSpacing`. Once registered, each name works wherever
a built-in one does: configs, `--sampler`, the per-epoch grids, `fid` and the
server.

`noisette.SAMPLERS`, `SPACINGS`, `SCHEDULES`, `DATASETS` and `ARCHITECTURES`
are the registries themselves. They behave like dictionaries, and
`.names()`, `.lookup(name)` and `.unregister(name)` do what they say.

### Shipping it as a plugin

A package that declares entry points in Noisette's groups is picked up when it
is installed, with no import needed anywhere:

```toml
[project.entry-points."noisette.architectures"]
tiny_cnn = "my_package:tiny_cnn"

[project.entry-points."noisette.schedules"]
sigmoid = "my_package:sigmoid"
```

The groups are `noisette.samplers`, `noisette.spacings`, `noisette.schedules`,
`noisette.datasets` (each entry a `DatasetSpec`) and `noisette.architectures`.
This is the route to take for anything a checkpoint depends on, since it makes
the checkpoint loadable by anyone who installs the plugin. A plugin cannot take
a built-in name, and one that fails to import is skipped with a warning rather
than breaking every command. See [`examples/plugin/`](../../examples/plugin/).

### From the command line

`--import` runs a module or a `.py` file before the command, so whatever it
registers can be named:

```bash
noisette --import my_parts.py list
noisette --import my_parts.py train --config run.toml --set 'architecture="tiny_cnn"'
noisette --import my_parts.py sample --checkpoint runs/a/best.pt --sampler ddim_karras
```

`noisette list` shows what every registry holds, and `noisette list samplers`
one per line.

## What is stable

The names `import noisette` exposes (`noisette.__all__`) are the public API and
change only with a deprecation period. The subpackages are importable and
documented, but their internals may move between minor versions until 1.0.
