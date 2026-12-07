"""Command line entry point for Noisette.

``noisette <command>`` resolves to :func:`main`, which is the whole of the
public surface here. Underneath it, :mod:`~noisette.cli.parser` declares
the commands and their flags, :mod:`~noisette.cli.options` turns the text
they collect into values, and :mod:`~noisette.cli.commands` runs them.

The parsing helpers stay re-exported because they are the seam the tests reach
for: what a flag means is checkable without running the command behind it.
"""

from noisette.cli.commands import main
from noisette.cli.options import (
    add_precision_argument,
    class_labels,
    config_from_args,
    config_override,
    sweep_axis,
    toml_value,
)
from noisette.cli.parser import build_parser

__all__ = [
    "add_precision_argument",
    "build_parser",
    "class_labels",
    "config_from_args",
    "config_override",
    "main",
    "sweep_axis",
    "toml_value",
]
