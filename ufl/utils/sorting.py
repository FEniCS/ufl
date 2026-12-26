"""Utilites for sorting."""

# Copyright (C) 2008-2016 Johan Hake
#
# This file is part of UFL (https://www.fenicsproject.org)
#
# SPDX-License-Identifier:    LGPL-3.0-or-later

import typing
import warnings
from collections import Counter, deque

import numpy as np


def topological_sorting(nodes, edges):
    """Return a topologically sorted list of the nodes.

    Count incoming edges once, without consuming the adjacency lists.
    Nodes blocked by a cycle are omitted.
    """
    incoming = Counter(target for targets in edges.values() for target in targets)
    ready = deque(node for node in nodes if not incoming[node])
    result = []
    while ready:
        node = ready.popleft()
        result.append(node)
        for target in edges[node]:
            incoming[target] -= 1
            if not incoming[target]:
                # Newly available sub-elements take priority over earlier roots.
                ready.appendleft(target)

    return result


def sorted_by_count(seq):
    """Sort a sequence by the item.count()."""
    return sorted(seq, key=lambda x: x.count())


def sorted_by_key(mapping):
    """Sort dict items by key, allowing different key types."""

    # Python3 doesn't allow comparing builtins of different type,
    # therefore the typename trick here
    def _key(x):
        return (type(x[0]).__name__, x[0])

    return sorted(mapping.items(), key=_key)


def canonicalize_metadata(
    metadata: dict[str, typing.Any]
    | str
    | list[typing.Any]
    | tuple[typing.Any, ...]
    | np.ndarray
    | None,
) -> tuple[typing.Any, ...]:
    """Assuming metadata to be a dict with string keys and builtin python types as values.

    Transform dict to a tuple of (key, value) item tuples ordered by key,
    with dict, list and tuple values converted the same way recursively.
    Lists and tuples are converted to tuples. Other values are converted using str().
    This is such that the end result can be hashed and sorted using regular <,
    because python 3 doesn't allow e.g. (3 < "auto") which occurs regularly in metadata.
    """
    if metadata is None:
        return ()

    values: typing.Sequence[typing.Any]
    if isinstance(metadata, dict):
        keys = sorted(metadata.keys())
        assert all(isinstance(key, str) for key in keys)
        values = [metadata[key] for key in keys]
    elif isinstance(metadata, tuple | list):
        values = metadata

    newvalues = []
    for value in values:
        if isinstance(value, dict | list | tuple):
            value = canonicalize_metadata(value)
        elif isinstance(value, int | float | str | np.ndarray) or value is None:
            value = str(value)
        elif hasattr(value, "ufl_signature"):
            value = value.ufl_signature
        else:
            warnings.warn(
                f"Applying str() to a metadata value of type {type(value).__name__}, "
                "don't know if this is safe."
            )
            value = str(value)
        newvalues.append(value)

    if isinstance(metadata, dict):
        return tuple(zip(keys, newvalues))
    else:
        return tuple(newvalues)
