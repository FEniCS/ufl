"""Utilites for types with a globally counted unique id attached to each object."""

# Copyright (C) 2008-2016 Martin Sandve Alnæs
#
# This file is part of UFL (https://www.fenicsproject.org)
#
# SPDX-License-Identifier:    LGPL-3.0-or-later
#
# Modified by Massimiliano Leoni, 2016

from typing import Any, ClassVar


class UFLIdMixin:
    """Mixin for the classes that :func:`attach_ufl_id` gives a counter of unique ids."""

    __slots__ = ()

    _ufl_id: int
    # The class that holds the counter, and the counter itself. Set by attach_ufl_id.
    _ufl_id_class: ClassVar[Any]
    _ufl_global_id: ClassVar[int]

    def ufl_id(self) -> int:
        """Return the ufl_id of this object."""
        return self._ufl_id

    def _init_ufl_id(self, ufl_id: int | None) -> int:
        """Initialize new ufl_id for the object under construction."""
        cls = self._ufl_id_class
        if ufl_id is None:
            ufl_id = cls._ufl_global_id
        cls._ufl_global_id = max(ufl_id, cls._ufl_global_id) + 1
        return ufl_id


def attach_ufl_id(cls):
    """Equip class with ``.ufl_id()`` and handle bookkeeping.

    Usage:

        1. Apply to class::

            @attach_ufl_id
            class MyClass(UFLIdMixin):

           The base class is optional: it declares the methods to type checkers.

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
    cls._ufl_id_class = cls
    cls._ufl_global_id = 0
    cls.ufl_id = UFLIdMixin.ufl_id
    cls._init_ufl_id = UFLIdMixin._init_ufl_id
    return cls
