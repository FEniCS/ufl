"""Utilites for sorting."""

# Copyright (C) 2008-2016 Johan Hake
#
# This file is part of UFL (https://www.fenicsproject.org)
#
# SPDX-License-Identifier:    LGPL-3.0-or-later

import typing
import warnings
from collections import deque
from collections.abc import Hashable, Mapping, Sequence

import numpy as np

_T = typing.TypeVar("_T", bound=Hashable)


def topological_sorting(nodes: Sequence[_T], edges: Mapping[_T, Sequence[_T]]) -> list[_T]:
    """Sort nodes so that each node comes before the targets of its edges.

    Args:
        nodes: The nodes.
        edges: The targets of the edges from each node, with an entry for every node.

    Returns:
        The sorted nodes. Nodes on a cycle, or reachable from one, are omitted.
    """
    # Work with node numbers to avoid hashing the nodes in the main loop.
    keys = list(edges)
    number = {node: i for i, node in enumerate(keys)}
    targets = [[number[target] for target in ts] for ts in edges.values()]
    incoming = [0] * len(keys)
    for ts in targets:
        for j in ts:
            incoming[j] += 1

    ready = deque(number[node] for node in nodes if not incoming[number[node]])
    result: list[_T] = []
    while ready:
        i = ready.popleft()
        result.append(keys[i])
        ts, targets[i] = targets[i], []
        for j in ts:
            incoming[j] -= 1
            if not incoming[j]:
                # A node that has just become free comes before the waiting ones. Knuth's
                # Algorithm T puts it last, which is also valid but gives a different order.
                ready.appendleft(j)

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
