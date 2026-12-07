# Examples

Each script runs on its own from the repository root, after
`uv sync --all-extras --dev`:

```bash
uv run python examples/sample.py checkpoints/best.pt
```

| Script | Shows |
| :-- | :-- |
| [`sample.py`](sample.py) | Load a checkpoint and draw images as tensors: `noisette.load(...).sample(...)` |
| [`custom_dataset.py`](custom_dataset.py) | Train on a dataset that is not built in, with `register_dataset` |
| [`custom_architecture.py`](custom_architecture.py) | Train your own network in place of the U-Net, with `register_architecture` |
| [`custom_sampler.py`](custom_sampler.py) | Add a sampler under a new name, with `register_sampler` |
| [`plugin/`](plugin/) | Ship any of the above as an installable package, found through entry points |

Everything registered in a script is also usable from the command line with
`--import`:

```bash
noisette --import examples/custom_architecture.py list architectures
noisette --import examples/custom_architecture.py train --config configs/mnist.toml \
    --set 'architecture="tiny_cnn"'
```

A checkpoint records the names it was trained with, so loading one trained on a
registered component needs the same registration in the loading process — the
same `--import`, the same import in your script, or the plugin installed.
