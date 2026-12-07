"""Deprecated alias for the training modules this package was split into.

The loop was named ``train_mnist`` back when MNIST was the only thing it could
train on. It now trains whatever :data:`~noisette.data.datasets.DATASETS`
holds, so the name is gone; importing it still works, and warns.

New code should import from the module that owns the name:

============================  ==================================================
was                           now
============================  ==================================================
``train_mnist.train_mnist``   :func:`noisette.training.train.train`
``train_mnist.build_model``   :func:`noisette.training.model.build_model`
``train_mnist.*checkpoint*``  :mod:`noisette.training.checkpoints`
``train_mnist.lr_factor``     :func:`noisette.training.lr.lr_factor`
============================  ==================================================
"""

import warnings

from noisette.training.checkpoints import (
    ARCHITECTURE_FIELDS,
    BEST_CHECKPOINT,
    INTERRUPTED_CHECKPOINT,
    LAST_CHECKPOINT,
    check_resume_compatible,
    load_checkpoint,
    read_checkpoint,
    restore_checkpoint,
    save_checkpoint,
)
from noisette.training.config import TrainConfig
from noisette.training.lr import lr_factor
from noisette.training.model import build_model
from noisette.training.train import (
    QUARTILE_EVERY,
    epoch_seed,
    save_samples,
    train,
    validation_batches,
)

__all__ = [
    "ARCHITECTURE_FIELDS",
    "BEST_CHECKPOINT",
    "INTERRUPTED_CHECKPOINT",
    "LAST_CHECKPOINT",
    "QUARTILE_EVERY",
    "TrainConfig",
    "build_model",
    "check_resume_compatible",
    "epoch_seed",
    "load_checkpoint",
    "lr_factor",
    "read_checkpoint",
    "restore_checkpoint",
    "save_checkpoint",
    "save_samples",
    "train_mnist",
    "validation_batches",
]

train_mnist = train
"""Deprecated alias for :func:`noisette.training.train.train`."""

warnings.warn(
    "noisette.training.train_mnist is deprecated and will be removed in 0.3.0; "
    "the loop is in noisette.training.train, the model builder in "
    "noisette.training.model, and checkpoint I/O in "
    "noisette.training.checkpoints",
    DeprecationWarning,
    stacklevel=2,
)
