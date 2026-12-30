"""This module defines the single index types and some internal index utilities."""

# Copyright (C) 2008-2016 Martin Sandve Alnæs and Anders Logg
#
# This file is part of UFL (https://www.fenicsproject.org)
#
# SPDX-License-Identifier:    LGPL-3.0-or-later
#
# Modified by Massimiliano Leoni, 2016.

import collections.abc
import typing

import ufl  # For annotations only: Sphinx documents a class imported by name again.
from ufl.core.expr import Expr
from ufl.core.terminal import Terminal
from ufl.core.ufl_type import ufl_type
from ufl.utils.counted import Counted
from ufl.utils.stacks import StackDict

# Export list for ufl.classes
__all_classes__ = ["IndexBase", "FixedIndex", "Index"]


class IndexBase:
    """Base class for all indices."""

    __slots__ = ()

    def __init__(self) -> None:
        """Initialise."""


class FixedIndex(IndexBase):
    """UFL value: An index with a specific value assigned."""

    __slots__ = ("_hash", "_value")

    _cache: dict[int, "FixedIndex"] = {}

    def __getnewargs__(self) -> tuple[int]:
        """Get new args."""
        return (self._value,)

    # Returns the cached instance for the value, which need not be of type cls.
    def __new__(cls, value: int) -> "FixedIndex":
        """Create new FixedIndex."""
        self = FixedIndex._cache.get(value)
        if self is None:
            if not isinstance(value, int):
                raise ValueError("Expecting integer value for fixed index.")
            self = IndexBase.__new__(cls)
            self._init(value)
            FixedIndex._cache[value] = self
        return self

    def _init(self, value: int) -> None:
        """Initialise."""
        IndexBase.__init__(self)
        self._value = value
        self._hash = hash(("FixedIndex", self._value))

    def __init__(self, value: int) -> None:
        """Initialise."""

    def __hash__(self) -> int:
        """Hash."""
        return self._hash

    def __eq__(self, other: object) -> bool:
        """Check equality."""
        return isinstance(other, FixedIndex | int) and int(self) == int(other)

    def __int__(self) -> int:
        """Convert to int."""
        return self._value

    def __str__(self) -> str:
        """Represent with a string."""
        return f"{self._value}"

    def __repr__(self) -> str:
        """Return representation."""
        return f"FixedIndex({self._value})"


class Index(IndexBase, Counted):
    """UFL value: An index with no value assigned.

    Used to represent free indices in Einstein indexing notation.
    """

    __slots__ = ("_count", "_counted_class")

    def __init__(self, count: int | None = None) -> None:
        """Initialise."""
        IndexBase.__init__(self)
        Counted.__init__(self, count, Index)

    def __hash__(self) -> int:
        """Hash."""
        return hash(("Index", self._count))

    def __eq__(self, other: object) -> bool:
        """Check equality."""
        return isinstance(other, Index) and (self._count == other._count)

    def __str__(self) -> str:
        """Represent as a string."""
        c = f"{self._count}"
        if len(c) > 1:
            c = f"{{{c}}}"
        return f"i_{c}"

    def __repr__(self) -> str:
        """Return representation."""
        return f"Index({self._count})"


@ufl_type
class MultiIndex(Terminal):
    """Represents a sequence of indices, either fixed or free."""

    __slots__ = ("_indices",)

    _cache: dict[tuple[int, ...], "MultiIndex"] = {}
    _indices: tuple[IndexBase, ...]

    def __getnewargs__(self) -> tuple[tuple[IndexBase, ...]]:
        """Get new args."""
        return (self._indices,)

    # Returns the cached instance for purely fixed indices, which need not be of type cls.
    def __new__(cls, indices: tuple[IndexBase, ...]) -> "MultiIndex":
        """Create new MultiIndex."""
        if not isinstance(indices, tuple):
            raise ValueError("Expecting a tuple of indices.")

        if all(isinstance(ind, FixedIndex) for ind in indices):
            # Cache multiindices consisting of purely fixed indices
            # (aka flyweight pattern)
            # The isinstance check repeats the one above for the type checker.
            key = tuple(ind._value for ind in indices if isinstance(ind, FixedIndex))
            self = MultiIndex._cache.get(key)
            if self is not None:
                return self
            self = Terminal.__new__(cls)
            MultiIndex._cache[key] = self
        else:
            # Create a new object if we have any free indices (too
            # many combinations to cache)
            if not all(isinstance(ind, IndexBase) for ind in indices):
                raise ValueError("Expecting only Index and FixedIndex objects.")
            self = Terminal.__new__(cls)

        # Initialize here instead of in __init__ to avoid overwriting
        # self._indices from cached objects
        self._init(indices)
        return self

    def __init__(self, indices: tuple[IndexBase, ...]) -> None:
        """Initialise."""

    def _init(self, indices: tuple[IndexBase, ...]) -> None:
        """Initialise."""
        Terminal.__init__(self)
        self._indices = indices

    def indices(self) -> tuple[IndexBase, ...]:
        """Return tuple of indices."""
        return self._indices

    def _ufl_compute_hash_(self) -> int:
        """Compute UFL hash."""
        return hash(("MultiIndex", *map(hash, self._indices)))

    def __eq__(self, other: object) -> bool:
        """Check equality."""
        return isinstance(other, MultiIndex) and self._indices == other._indices

    # The component passed in is not used: Indexed.evaluate passes None.
    def evaluate(
        self,
        x: typing.Any,
        mapping: collections.abc.Mapping[Expr, typing.Any],
        component: tuple[int, ...] | None,
        index_values: StackDict[Index, int],
        derivatives: tuple[int, ...] = (),
    ) -> tuple[int, ...]:
        """Evaluate index."""
        # Build component from index values
        values = []
        for i in self._indices:
            if isinstance(i, FixedIndex):
                values.append(i._value)
            elif isinstance(i, Index):
                values.append(index_values[i])
        return tuple(values)

    @property
    def ufl_shape(self) -> tuple[int, ...]:
        """Get the UFL shape.

        This should not be used.
        """
        raise ValueError("Multiindex has no shape (it is not a tensor expression).")

    @property
    def ufl_free_indices(self) -> tuple[int, ...]:
        """Get the UFL free indices.

        This should not be used.
        """
        raise ValueError("Multiindex has no free indices (it is not a tensor expression).")

    @property
    def ufl_index_dimensions(self) -> tuple[int, ...]:
        """Get the UFL index dimensions.

        This should not be used.
        """
        raise ValueError("Multiindex has no free indices (it is not a tensor expression).")

    def is_cellwise_constant(self) -> bool:
        """Check if cellwise constant.

        Always True.
        """
        return True

    def ufl_domains(self) -> "tuple[ufl.AbstractDomain, ...]":
        """Return tuple of domains related to this terminal object."""
        return ()

    # --- Adding multiindices ---

    def __add__(self, other: "tuple[IndexBase, ...] | MultiIndex") -> "MultiIndex":
        """Add."""
        if isinstance(other, tuple):
            return MultiIndex(self._indices + other)
        elif isinstance(other, MultiIndex):
            return MultiIndex(self._indices + other._indices)
        return NotImplemented

    def __radd__(self, other: "tuple[IndexBase, ...] | MultiIndex") -> "MultiIndex":
        """Add."""
        if isinstance(other, tuple):
            return MultiIndex(other + self._indices)
        elif isinstance(other, MultiIndex):
            return MultiIndex(other._indices + self._indices)
        return NotImplemented

    # --- String formatting ---

    def __str__(self) -> str:
        """Format as a string."""
        return ", ".join(map(str, self._indices))

    def __repr__(self) -> str:
        """Return representation."""
        return f"MultiIndex({self._indices!r})"

    # --- Iteration protocol ---
    # A MultiIndex is a sequence of indices, not of expressions as for an Expr.
    def __len__(self) -> int:
        """Get length."""
        return len(self._indices)

    def __getitem__(self, i: int) -> IndexBase:  # type: ignore[override]
        """Get an item."""
        return self._indices[i]

    def __iter__(self) -> collections.abc.Iterator[IndexBase]:  # type: ignore[override]
        """Return iteratable."""
        return iter(self._indices)


def indices(n: int) -> tuple[Index, ...]:
    """Return a tuple of n new Index objects."""
    return tuple(Index() for i in range(n))
