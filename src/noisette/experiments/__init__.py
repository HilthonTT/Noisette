"""Running and comparing many training runs: hyperparameter sweeps and plots.

Neither module trains anything itself; :mod:`.sweep` drives
:func:`noisette.training.train` once per point, and :mod:`.plotting` reads the
``metrics.jsonl`` files those runs leave behind.
"""
