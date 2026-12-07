"""Training: the loop, and the pieces it is assembled from.

The loop itself is :func:`noisette.training.train.train`, and it stays in
its module rather than being re-exported here — binding the function on the
package would shadow the module of the same name. That function is assembly
alone; the run it drives is split by when the work happens:
:mod:`~noisette.training.setup` (every decision made before the first
batch), :mod:`~noisette.training.plan` (the line announcing them),
:mod:`~noisette.training.batches` (the batches fixed once and reused),
:mod:`~noisette.training.loop` (a batch, an epoch, and the bookkeeping
after one), :mod:`~noisette.training.artifacts` (what a run writes out)
and :mod:`~noisette.training.reporting` (how its numbers get out).

Around all of it sit the pieces a run is built from:
:mod:`~noisette.training.model` (build the process a config describes),
:mod:`~noisette.training.checkpoints` (save and resume it),
:mod:`~noisette.training.lr` (the LR schedule),
:mod:`~noisette.training.ema` and
:mod:`~noisette.training.validation`.

Only the model builder and checkpoint I/O are of interest outside training —
sampling, evaluation and the server all rebuild a checkpoint before loading it
— so they are re-exported here and reachable without importing the loop.
"""

from noisette.training.checkpoints import (
    BEST_CHECKPOINT,
    INTERRUPTED_CHECKPOINT,
    LAST_CHECKPOINT,
    load_checkpoint,
    read_checkpoint,
    restore_checkpoint,
    save_checkpoint,
)
from noisette.training.config import TrainConfig, load_config
from noisette.training.ema import EMA
from noisette.training.model import build_model

__all__ = [
    "BEST_CHECKPOINT",
    "EMA",
    "INTERRUPTED_CHECKPOINT",
    "LAST_CHECKPOINT",
    "TrainConfig",
    "build_model",
    "load_checkpoint",
    "load_config",
    "read_checkpoint",
    "restore_checkpoint",
    "save_checkpoint",
]
