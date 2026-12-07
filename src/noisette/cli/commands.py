"""What each subcommand does, and the dispatch that picks one.

Every handler takes the parsed namespace and returns a process exit code, so
:func:`main` is a lookup and a call. The error handling sits there rather than
in the handlers: a missing checkpoint, an unreadable config and a Ctrl+C all
reach the terminal as one line, not a traceback.
"""

import argparse
import dataclasses
import importlib
import importlib.util
import sys
from collections.abc import Sequence
from pathlib import Path

from noisette.cli.options import config_from_args
from noisette.cli.parser import REGISTRY_KINDS, build_parser
from noisette.experiments.plotting import plot_runs
from noisette.experiments.sweep import run_sweep, sweep_points, sweep_summary
from noisette.generation.interpolation import interpolate_from_checkpoint
from noisette.generation.sampling import sample_from_checkpoint
from noisette.metrics.evaluate import fid_for_checkpoint
from noisette.metrics.likelihood import evaluate_checkpoint
from noisette.server.config import ServerConfig
from noisette.training.train import train as train_run

__all__ = ["main"]


def _train(args: argparse.Namespace) -> int:
    """Run the training subcommand."""
    cfg = config_from_args(args)
    train_run(cfg, resume=args.resume)
    print(f"checkpoints in {cfg.ckpt_dir}, samples in {cfg.out_dir}, metrics in {cfg.log_dir}")
    return 0


def _eval(args: argparse.Namespace) -> int:
    """Run the evaluation subcommand."""
    result = evaluate_checkpoint(
        args.checkpoint,
        split=args.split,
        num_steps=args.num_steps,
        batch_size=args.batch_size,
        data_root=args.data_root,
        use_ema=args.use_ema,
        seed=args.seed,
        device=args.device,
        bpd=args.bpd,
        bpd_images=args.bpd_images,
    )
    print(result.format())
    return 0


def _fid(args: argparse.Namespace) -> int:
    """Run the scoring subcommand: FID always, KID and precision/recall on request."""
    result = fid_for_checkpoint(
        args.checkpoint,
        num_images=args.num_images,
        split=args.split,
        batch_size=args.batch_size,
        data_root=args.data_root,
        num_steps=args.steps,
        eta=args.eta,
        sampler=args.sampler,
        spacing=args.spacing,
        guidance=args.guidance,
        guidance_rescale=args.guidance_rescale,
        use_ema=args.use_ema,
        cache=args.cache,
        seed=args.seed,
        device=args.device,
        kid=args.kid,
        kid_subsets=args.kid_subsets,
        kid_subset_size=args.kid_subset_size,
        precision_recall=args.precision_recall,
        neighbours=args.neighbours,
        sample_precision=args.precision,
        sfid=args.sfid,
        inception_score=args.inception_score,
        is_splits=args.is_splits,
    )
    print(result.format())
    return 0


def _interpolate(args: argparse.Namespace) -> int:
    """Run the interpolate subcommand."""
    out = interpolate_from_checkpoint(
        args.checkpoint,
        args.out,
        steps=args.steps,
        num_steps=args.num_steps,
        sampler=args.sampler,
        spacing=args.spacing,
        labels=args.labels,
        guidance=args.guidance,
        guidance_rescale=args.guidance_rescale,
        seed_start=args.seed_start,
        seed_end=args.seed_end,
        device=args.device,
        precision=args.precision,
    )
    print(f"wrote {out}")
    return 0


def _tui(args: argparse.Namespace) -> int:
    """Run the dashboard subcommand."""
    from noisette.tui import run_tui

    cfg = config_from_args(args)
    cfg = dataclasses.replace(cfg, log_console=False)
    run_tui(cfg, resume=args.resume, autostart=args.start)
    return 0


def _sweep(args: argparse.Namespace) -> int:
    """Run the sweep subcommand."""
    args.resume = None
    base = config_from_args(args)
    points = sweep_points(base, args.axes, args.out_root)

    print(f"{len(points)} points under {args.out_root}")
    for point in points:
        print(f"  {point.name}")
    if args.dry_run:
        return 0

    runs = list(run_sweep(points, train=train_run, skip_existing=args.skip_existing))
    print()
    print(sweep_summary(runs))
    return 0 if all(run.ok for run in runs) else 1


def _plot(args: argparse.Namespace) -> int:
    """Run the plot subcommand."""
    out = plot_runs(args.runs, args.out, dpi=args.dpi)
    print(f"wrote {out}")
    return 0


def _serve(args: argparse.Namespace) -> int:
    """Run the serve subcommand."""
    config = ServerConfig(
        checkpoint=args.checkpoint,
        host=args.host,
        port=args.port,
        device=args.device,
        use_ema=args.use_ema,
        max_images=args.max_images,
        max_inflight=args.max_inflight,
        image_dir=args.image_dir,
        cors_origins=tuple(args.cors_origins or ()),
        image_ttl=args.image_ttl,
        keep_images=args.keep_images,
        precision=args.precision,
    )
    if not config.checkpoint.is_file():
        raise ValueError(f"no such checkpoint: {config.checkpoint}")

    from noisette.server.app import serve as run_server

    print(f"serving {config.checkpoint} on http://{config.host}:{config.port}")
    run_server(config)
    return 0


def _sample(args: argparse.Namespace) -> int:
    """Run the sampling subcommand."""
    out = sample_from_checkpoint(
        args.checkpoint,
        args.out,
        num_images=args.num_images,
        batch_size=args.batch_size,
        num_steps=args.steps,
        eta=args.eta,
        sampler=args.sampler,
        spacing=args.spacing,
        labels=args.labels,
        guidance=args.guidance,
        guidance_rescale=args.guidance_rescale,
        save_individual=args.save_individual,
        seed=args.seed,
        device=args.device,
        precision=args.precision,
    )
    print(f"wrote {args.num_images} images to {out}")
    if args.save_individual:
        print(f"and one file each, {out.with_name(f'{out.stem}_0000{out.suffix}')} onwards")
    return 0


def registry_names(kind: str) -> tuple[str, ...]:
    """The names one registry holds, as ``noisette list`` shows them.

    Args:
        kind: one of :data:`~noisette.cli.parser.REGISTRY_KINDS`.

    Returns:
        The sorted names. ``datasets`` includes ``folder``, which is a name a
        config may give even though it is not a registry entry.
    """
    from noisette.data.datasets import dataset_names
    from noisette.diffusion.ddim import spacing_names
    from noisette.diffusion.samplers import sampler_names
    from noisette.diffusion.schedules import schedule_names
    from noisette.models.architectures import architecture_names

    lookup = {
        "samplers": sampler_names,
        "spacings": spacing_names,
        "schedules": schedule_names,
        "datasets": dataset_names,
        "architectures": architecture_names,
    }
    return lookup[kind]()


def _list(args: argparse.Namespace) -> int:
    """Run the listing subcommand."""
    if args.kind is not None:
        for name in registry_names(args.kind):
            print(name)
        return 0
    width = max(map(len, REGISTRY_KINDS))
    for kind in REGISTRY_KINDS:
        print(f"{kind:<{width}}  {', '.join(registry_names(kind))}")
    return 0


def import_extensions(targets: Sequence[str]) -> None:
    """Import what ``--import`` names, so its registrations take effect.

    Args:
        targets: dotted module names, or paths to ``.py`` files. A path is
            loaded directly, which is what makes a script next to the config
            usable without packaging it: the ``noisette`` console script does
            not put the working directory on ``sys.path``.

    Raises:
        ImportError: if a module cannot be found or fails while importing.
    """
    for target in targets:
        path = Path(target)
        try:
            if path.suffix == ".py":
                _import_file(path)
            else:
                importlib.import_module(target)
        except ModuleNotFoundError as exc:
            hint = "" if path.suffix == ".py" else "; give a .py path, or install the package"
            raise ImportError(f"--import {target}: {exc}{hint}") from exc
        except ImportError as exc:
            raise ImportError(f"--import {target}: {exc}") from exc
        except Exception as exc:
            raise ImportError(f"--import {target}: {type(exc).__name__}: {exc}") from exc


def _import_file(path: Path) -> None:
    """Import a ``.py`` file under its own name, from its own directory.

    Under its own name, and with its directory on ``sys.path``, rather than
    loaded from a spec under a made-up name: DataLoader workers on Windows and
    macOS are fresh processes that unpickle the dataset, and a class defined in
    the file can only be unpickled if the worker can import its module by the
    name recorded in the pickle. Workers inherit the parent's ``sys.path``.

    Raises:
        ImportError: if the file is missing, or its name is already taken by
            another module, which would be imported in its place.
    """
    if not path.is_file():
        raise ImportError("no such file")
    resolved = path.resolve()
    name = resolved.stem
    folder = str(resolved.parent)
    if folder not in sys.path:
        sys.path.insert(0, folder)
    existing = sys.modules.get(name)
    if existing is None:
        found = importlib.util.find_spec(name)
        origin = found.origin if found is not None else None
    else:
        origin = getattr(existing, "__file__", None)
    if origin is None or Path(origin).resolve() != resolved:
        raise ImportError(
            f"the module name {name!r} is taken by {origin or 'a built-in module'}; rename the file"
        )
    try:
        importlib.import_module(name)
    except BaseException:
        sys.modules.pop(name, None)
        raise


def _leading_options(argv: Sequence[str]) -> list[str]:
    """The arguments before the subcommand: the only place ``--import`` goes.

    The real parser accepts ``--import`` only there, so importing one that
    appears after the subcommand would run its code and then fail anyway.
    """
    end = 0
    while end < len(argv):
        token = argv[end]
        if token == "--import":
            end += 2
        elif token.startswith("-"):
            end += 1
        else:
            break
    return list(argv[:end])


def main(argv: Sequence[str] | None = None) -> int:
    """Run the CLI.

    Args:
        argv: Argument list, defaulting to ``sys.argv[1:]``.

    Returns:
        A process exit code.
    """
    # ``--import`` has to run before the real parser is built: the parser
    # offers the registered names as choices, and those are what it adds.
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--import", dest="imports", action="append", default=[])
    leading = _leading_options(sys.argv[1:] if argv is None else argv)
    early, _ = pre.parse_known_args(leading)
    try:
        import_extensions(early.imports)
    except ImportError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    args = build_parser().parse_args(argv)
    handlers = {
        "list": _list,
        "train": _train,
        "eval": _eval,
        "fid": _fid,
        "interpolate": _interpolate,
        "plot": _plot,
        "sample": _sample,
        "sweep": _sweep,
        "serve": _serve,
        "tui": _tui,
    }
    handler = handlers[args.command]
    try:
        return handler(args)
    except (OSError, ValueError, ImportError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("interrupted", file=sys.stderr)
        return 130


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
