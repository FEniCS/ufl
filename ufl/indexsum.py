"""This module defines the IndexSum class."""

# Copyright (C) 2008-2016 Martin Sandve Alnæs
#
# This file is part of UFL (https://www.fenicsproject.org)
#
# SPDX-License-Identifier:    LGPL-3.0-or-later

from collections.abc import Mapping
from typing import Any

from ufl.algebra import Product
from ufl.constantvalue import Zero
from ufl.core.expr import Expr, ufl_err_str
from ufl.core.multiindex import Index, MultiIndex
from ufl.core.operator import Operator
from ufl.core.ufl_type import ufl_type
from ufl.indexed import Indexed
from ufl.precedence import parstr
from ufl.utils.stacks import StackDict

# --- Sum over an index ---


@ufl_type
class IndexSum(Operator):
    """Index sum."""

    __slots__ = ("_dimension", "_initialised", "ufl_free_indices", "ufl_index_dimensions")
    _initialised: bool
    ufl_operands: tuple[Expr, MultiIndex]
    ufl_free_indices: tuple[int, ...]
    ufl_index_dimensions: tuple[int, ...]

    def __new__(cls, summand: Expr, index: MultiIndex) -> Expr:  # type: ignore[misc]
        """Create a new IndexSum."""
        # Error checks
        if not isinstance(summand, Expr):
            raise ValueError(f"Expecting Expr instance, got {ufl_err_str(summand)}")
        if not isinstance(index, MultiIndex):
            raise ValueError(f"Expecting MultiIndex instance, got {ufl_err_str(index)}")
        if len(index) != 1:
            raise ValueError(f"Expecting a single Index but got {len(index)}.")

        (j,) = index
        if not isinstance(j, Index):
            raise ValueError(f"Expecting a free Index to sum over, got {ufl_err_str(j)}.")
        # Simplification to zero
        if isinstance(summand, Zero):
            sh = summand.ufl_shape
            fi = summand.ufl_free_indices
            fid = summand.ufl_index_dimensions
            pos = fi.index(j.count())
            fi = fi[:pos] + fi[pos + 1 :]
            fid = fid[:pos] + fid[pos + 1 :]
            return Zero(sh, fi, fid)

        # Factor out common factors
        if isinstance(summand, Product):
            a, b = summand.ufl_operands
            if j.count() not in a.ufl_free_indices:
                return Product(a, IndexSum(b, index))
            elif j.count() not in b.ufl_free_indices:
                return Product(b, IndexSum(a, index))

        self = Operator.__new__(cls)
        self._initialised = False
        return self

    def __init__(self, summand: Expr, index: MultiIndex) -> None:
        """Initialise."""
        if self._initialised:
            return
        (j,) = index
        # Checked in __new__, repeated for the type checker.
        assert isinstance(j, Index)
        fi = summand.ufl_free_indices
        fid = summand.ufl_index_dimensions
        pos = fi.index(j.count())
        self._dimension = fid[pos]
        self.ufl_free_indices = fi[:pos] + fi[pos + 1 :]
        self.ufl_index_dimensions = fid[:pos] + fid[pos + 1 :]
        Operator.__init__(self, (summand, index))
        self._initialised = True

    @property
    def ufl_shape(self) -> tuple[int, ...]:
        """Return the shape of the first operand."""
        return self.ufl_operands[0].ufl_shape

    def index(self) -> Index:
        """Get index."""
        i = self.ufl_operands[1][0]
        # The constructor rejects a FixedIndex.
        assert isinstance(i, Index)
        return i

    def dimension(self) -> int:
        """Get dimension."""
        return self._dimension

    def _simplify_indexed(self, multiindex: MultiIndex) -> Expr:
        """Return a simplified Expr used in the constructor of Indexed(self, multiindex)."""
        A, i = self.ufl_operands
        return IndexSum(Indexed(A, multiindex), i)

    def evaluate(
        self,
        x: Any,
        mapping: Mapping[Expr, Any],
        component: tuple[int, ...],
        index_values: StackDict[Index, int],
    ) -> Any:
        """Evaluate."""
        (i,) = self.ufl_operands[1]
        # The constructor rejects a FixedIndex.
        assert isinstance(i, Index)
        tmp = 0
        for k in range(self._dimension):
            index_values.push(i, k)
            tmp += self.ufl_operands[0].evaluate(x, mapping, component, index_values)
            index_values.pop()
        return tmp

    def __str__(self) -> str:
        """Format as a string."""
        return f"sum_{{{self.ufl_operands[1]!s}}} {parstr(self.ufl_operands[0], self)} "
