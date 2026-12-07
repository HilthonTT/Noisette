"""Named, extensible collections of the parts a run is assembled from.

Every choice a config makes by name — which sampler, which timestep spacing,
which noise schedule, which dataset, which network architecture — is looked up
in a :class:`Registry`. The built-in options register themselves when their
module is imported; anything else can join them in one of two ways:

* **In code**, before the name is used::

      import noisette


      @noisette.register_sampler("euler")
      def euler_sample(diffusion, num_samples, size, device, **kwargs): ...

* **As a plugin**, from another installed package, by declaring an entry point
  in the group the registry names (see :attr:`Registry.entry_point_group`)::

      [project.entry-points."noisette.samplers"]
      euler = "my_package.samplers:euler_sample"

  Entry points are read the first time the registry is consulted, so an
  installed plugin is available to the CLI, configs and checkpoints alike
  without anything having to import it first. That is also what makes a
  checkpoint trained with a plugin architecture loadable in a fresh process.

A registry behaves like a ``dict`` from name to object, so existing code that
iterates over one, indexes it or patches it with ``monkeypatch.setitem``
keeps working.
"""

import re
import warnings
from collections.abc import Callable, Iterator, MutableMapping
from importlib.metadata import entry_points
from typing import overload

__all__ = ["Registry"]

_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.\-]*$")


class Registry[T](MutableMapping[str, T]):
    """A name-to-object mapping that plugins can extend.

    Args:
        kind: what the entries are, singular, for messages — ``"sampler"``.
        entry_point_group: the :mod:`importlib.metadata` entry-point group
            plugins register under, or None for a registry that only takes
            entries in code.
    """

    def __init__(self, kind: str, *, entry_point_group: str | None = None) -> None:
        self.kind = kind
        self.entry_point_group = entry_point_group
        self._entries: dict[str, T] = {}
        self._plugins_loaded = entry_point_group is None

    @overload
    def register(
        self, name: str, obj: None = None, *, replace: bool = False
    ) -> Callable[[T], T]: ...

    @overload
    def register(self, name: str, obj: T, *, replace: bool = False) -> T: ...

    def register(
        self, name: str, obj: T | None = None, *, replace: bool = False
    ) -> T | Callable[[T], T]:
        """Add an entry, directly or as a decorator.

        Args:
            name: what configs and the CLI will call it. Letters, digits,
                ``_``, ``.`` and ``-``, starting with a letter or digit.
            obj: the entry. Omit it to use this as a decorator.
            replace: allow overwriting an existing entry. Off by default, so a
                typo or a clashing plugin fails loudly instead of quietly
                changing what an existing name means.

        Returns:
            `obj` itself, or a decorator that registers and returns its
            argument.

        Raises:
            ValueError: if the name is malformed, or taken and `replace` is
                false.
        """
        if obj is None:

            def decorator(item: T) -> T:
                return self.register(name, item, replace=replace)

            return decorator

        if not isinstance(name, str) or not _NAME.match(name):
            raise ValueError(
                f"{self.kind} name must be letters, digits, '_', '.' or '-', got {name!r}"
            )
        self.validate(name, obj)
        if not replace and name in self._entries:
            raise ValueError(
                f"a {self.kind} named {name!r} is already registered; "
                f"pass replace=True to override it"
            )
        self._entries[name] = obj
        return obj

    def validate(self, name: str, obj: T) -> None:
        """Check an entry before it is added. Subclasses override this.

        Args:
            name: the name it is being registered under.
            obj: the entry.

        Raises:
            ValueError: if the entry cannot be registered under that name.
        """

    def unregister(self, name: str) -> T:
        """Remove an entry and return it.

        Raises:
            ValueError: if nothing is registered under `name`.
        """
        self._load_plugins()
        if name not in self._entries:
            raise self._unknown(name)
        return self._entries.pop(name)

    def lookup(self, name: str) -> T:
        """Resolve a name, with an error that lists what was available.

        Raises:
            ValueError: if nothing is registered under `name`.
        """
        self._load_plugins()
        try:
            return self._entries[name]
        except KeyError:
            raise self._unknown(name) from None

    def names(self) -> tuple[str, ...]:
        """Every registered name, sorted."""
        self._load_plugins()
        return tuple(sorted(self._entries))

    def _unknown(self, name: str) -> ValueError:
        return ValueError(
            f"unknown {self.kind} {name!r}, expected one of {', '.join(self.names())}"
        )

    def _load_plugins(self) -> None:
        """Register every entry point in :attr:`entry_point_group`, once.

        A plugin that fails to import, or that tries to take a name already
        registered, is skipped with a warning rather than raised: one broken
        third-party package should not take down every command that happens to
        list the samplers.
        """
        if self._plugins_loaded:
            return
        self._plugins_loaded = True
        assert self.entry_point_group is not None
        for point in entry_points(group=self.entry_point_group):
            if point.name in self._entries:
                warnings.warn(
                    f"ignoring {self.kind} plugin {point.name!r} from {point.value}: "
                    f"that name is already registered",
                    RuntimeWarning,
                    stacklevel=3,
                )
                continue
            try:
                self.register(point.name, point.load())
            except Exception as exc:
                warnings.warn(
                    f"could not load {self.kind} plugin {point.name!r} from {point.value}: {exc}",
                    RuntimeWarning,
                    stacklevel=3,
                )

    def __getitem__(self, name: str) -> T:
        """Look a name up, raising KeyError like a dict would."""
        self._load_plugins()
        return self._entries[name]

    def __setitem__(self, name: str, obj: T) -> None:
        """Register `obj`, replacing any entry of the same name."""
        self.register(name, obj, replace=True)

    def __delitem__(self, name: str) -> None:
        """Remove an entry, raising KeyError like a dict would."""
        self._load_plugins()
        del self._entries[name]

    def __iter__(self) -> Iterator[str]:
        """Iterate over the registered names, in registration order."""
        self._load_plugins()
        return iter(dict(self._entries))

    def __len__(self) -> int:
        """How many entries are registered."""
        self._load_plugins()
        return len(self._entries)

    def __repr__(self) -> str:
        """Show the kind and the names, which is what a REPL user wants."""
        return f"Registry({self.kind!r}, {list(self.names())})"
