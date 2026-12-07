"""Entry point for ``python -m noisette.cli``.

The same CLI as ``python -m noisette`` and the ``noisette`` console
script. The wrappers in ``scripts/`` launch it by this name, so it has to keep
working now that ``cli`` is a package rather than a module.
"""

import sys

from noisette.cli import main

if __name__ == "__main__":
    sys.exit(main())
