"""Utilites for types with a globally counted unique id attached to each object."""

# Copyright (C) 2008-2016 Martin Sandve Alnæs
#
# This file is part of UFL (https://www.fenicsproject.org)
#
# SPDX-License-Identifier:    LGPL-3.0-or-later
#
# Modified by Massimiliano Leoni, 2016

from collections.abc import Callable
from typing import Any, Protocol, TypeVar

_T = TypeVar("_T")


class _HasUFLId(Protocol):
    """An object of a class that :func:`attach_ufl_id` was applied to."""

    _ufl_id: int


def attach_ufl_id(cls: type[_T]) -> type[_T]:
    """Equip class with ``.ufl_id()`` and handle bookkeeping.

    Usage:

        1. Apply to class::

            @attach_ufl_id
            class MyClass(object):

        2. If ``__slots__`` is defined, include ``_ufl_id`` attribute::

            __slots__ = ("_ufl_id",)

        3. Add keyword argument to constructor::

            def __init__(self, *args, ufl_id=None):

        4. Call ``self._init_ufl_id`` with ``ufl_id`` and assign to ``._ufl_id``
           attribute::

            self._ufl_id = self._init_ufl_id(ufl_id)

    Result:

        ``MyClass().ufl_id()`` returns unique value for each constructed object.

    """

    def _get_ufl_id(self: _HasUFLId) -> int:
        """Return the ufl_id of this object."""
        return self._ufl_id

    def _init_ufl_id(cls: type[Any]) -> Callable[[object, int | None], int]:
        """Initialize new ufl_id for the object under construction."""
        # Bind cls with closure here

        def init_ufl_id(self: object, ufl_id: int | None) -> int:
            if ufl_id is None:
                ufl_id = cls._ufl_global_id
            cls._ufl_global_id = max(ufl_id, cls._ufl_global_id) + 1
            return ufl_id

        return init_ufl_id

    # Modify class:
    # The attributes are attached dynamically, so a type checker cannot know them on ``cls``.
    cls._ufl_global_id = 0  # type: ignore[attr-defined]
    cls.ufl_id = _get_ufl_id  # type: ignore[attr-defined]
    cls._init_ufl_id = _init_ufl_id(cls)  # type: ignore[attr-defined]
    return cls
