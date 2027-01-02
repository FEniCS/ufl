"""Averaging operations."""

# Copyright (C) 2008-2016 Martin Sandve Alnæs
#
# This file is part of UFL (https://www.fenicsproject.org)
#
# SPDX-License-Identifier:    LGPL-3.0-or-later

from collections.abc import Mapping
from typing import Any

from ufl.constantvalue import ConstantValue
from ufl.core.expr import Expr
from ufl.core.multiindex import Index
from ufl.core.operator import Operator
from ufl.core.ufl_type import ufl_type
from ufl.utils.stacks import StackDict


@ufl_type
class CellAvg(Operator):
    """Cell average."""

    __slots__ = ()

    def __new__(cls, f: Expr) -> Expr:  # type: ignore[misc]
        """Create a new CellAvg."""
        if isinstance(f, ConstantValue):
            return f
        return super().__new__(cls)

    def __init__(self, f: Expr) -> None:
        """Initialise."""
        Operator.__init__(self, (f,))

    @property
    def ufl_shape(self) -> tuple[int, ...]:
        """Return the shape of the first operand."""
        return self.ufl_operands[0].ufl_shape

    @property
    def ufl_free_indices(self) -> tuple[int, ...]:
        """Return the free indices of the first operand."""
        return self.ufl_operands[0].ufl_free_indices

    @property
    def ufl_index_dimensions(self) -> tuple[int, ...]:
        """Return the index dimensions of the first operand."""
        return self.ufl_operands[0].ufl_index_dimensions

    def evaluate(
        self,
        x: Any,
        mapping: Mapping[Expr, Any],
        component: tuple[int, ...],
        index_values: StackDict[Index, int],
    ) -> Any:
        """Performs an approximate symbolic evaluation, since we don't have a cell."""
        return self.ufl_operands[0].evaluate(x, mapping, component, index_values)

    def __str__(self) -> str:
        """Format as a string."""
        return f"cell_avg({self.ufl_operands[0]})"


@ufl_type
class FacetAvg(Operator):
    """Facet average."""

    __slots__ = ()

    def __new__(cls, f: Expr) -> Expr:  # type: ignore[misc]
        """Create a new FacetAvg."""
        if isinstance(f, ConstantValue):
            return f
        return super().__new__(cls)

    def __init__(self, f: Expr) -> None:
        """Initialise."""
        Operator.__init__(self, (f,))

    @property
    def ufl_shape(self) -> tuple[int, ...]:
        """Return the shape of the first operand."""
        return self.ufl_operands[0].ufl_shape

    @property
    def ufl_free_indices(self) -> tuple[int, ...]:
        """Return the free indices of the first operand."""
        return self.ufl_operands[0].ufl_free_indices

    @property
    def ufl_index_dimensions(self) -> tuple[int, ...]:
        """Return the index dimensions of the first operand."""
        return self.ufl_operands[0].ufl_index_dimensions

    def evaluate(
        self,
        x: Any,
        mapping: Mapping[Expr, Any],
        component: tuple[int, ...],
        index_values: StackDict[Index, int],
    ) -> Any:
        """Performs an approximate symbolic evaluation, since we dont have a cell."""
        return self.ufl_operands[0].evaluate(x, mapping, component, index_values)

    def __str__(self) -> str:
        """Format as a string."""
        return f"facet_avg({self.ufl_operands[0]})"
