"""Various utility data structures."""

# Copyright (C) 2008-2016 Martin Sandve Alnæs
#
# This file is part of UFL (https://www.fenicsproject.org)
#
# SPDX-License-Identifier:    LGPL-3.0-or-later

import collections.abc
from typing import TypeVar

K = TypeVar("K")
V = TypeVar("V")


class Stack(list[V]):
    """A stack datastructure."""

    def __init__(self, *args: collections.abc.Iterable[V]) -> None:
        """Initialise."""
        list.__init__(self, *args)

    def push(self, v: V) -> None:
        """Push."""
        list.append(self, v)

    def peek(self) -> V:
        """Peek."""
        return self[-1]


class StackDict(dict[K, V]):
    """A dictionary type.

    A dict that can be changed incrementally with 'd.push(k,v)' and have
    changes rolled back with 'k,v = d.pop()'.
    """

    def __init__(
        self,
        *args: collections.abc.Mapping[K, V] | collections.abc.Iterable[tuple[K, V]],
        **kwargs: V,
    ) -> None:
        """Initialise."""
        dict.__init__(self, *args, **kwargs)
        self._l: list[tuple[K, V | None]] = []

    def push(self, k: K, v: V | None) -> None:
        """Store previous state for this key."""
        self._l.append((k, self.get(k, None)))
        if v is None:
            if k in self:
                del self[k]
        else:
            self[k] = v

    def pop(self) -> tuple[K, V | None]:  # type: ignore[override]
        """Restore previous state for this key.

        Unlike ``dict.pop``, this takes no key: it undoes the last ``push``.
        """
        k, v = self._l.pop()
        if v is None:
            if k in self:
                del self[k]
        else:
            self[k] = v
        return k, v
