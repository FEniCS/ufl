"""Operator."""
# Copyright (C) 2008-2016 Martin Sandve Alnæs
#
# This file is part of UFL (https://www.fenicsproject.org)
#
# SPDX-License-Identifier:    LGPL-3.0-or-later
#
# Modified by Anders Logg, 2008
# Modified by Massimiliano Leoni, 2016

import collections.abc
import typing

from ufl.core.expr import Expr
from ufl.core.ufl_type import ufl_type


@ufl_type
class Operator(Expr):
    """Base class for all operators, i.e. non-terminal expression types."""

    __slots__ = ("ufl_operands",)

    def __init__(self, operands: tuple[Expr, ...] | None = None) -> None:
        """Initialise."""
        Expr.__init__(self)

        # If operands is None, the type sets this itself. This is to
        # get around some tricky too-fancy __new__/__init__ design in
        # algebra.py, for now.  It would be nicer to make the classes
        # in algebra.py pass operands here.
        if operands is not None:
            self.ufl_operands = operands

    def _ufl_expr_reconstruct_(self, *operands: typing.Any) -> Expr:
        """Return a new object of the same type with new operands."""
        return type(self)(*operands)

    def _ufl_signature_data_(
        self, renumbering: collections.abc.Mapping[typing.Any, int] | None = None
    ) -> collections.abc.Hashable:
        """Get UFL signature data."""
        return self._ufl_typecode_

    def _ufl_compute_hash_(self) -> int:
        """Compute a hash code for this expression. Used by sets and dicts."""
        return hash((self._ufl_typecode_, *map(hash, self.ufl_operands)))

    def __repr__(self) -> str:
        """Default repr string construction for operators."""
        # This should work for most cases
        return f"{type(self).__name__}({', '.join(map(repr, self.ufl_operands))})"
