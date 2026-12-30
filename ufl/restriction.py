"""Restriction operations."""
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
from ufl.precedence import parstr
from ufl.utils.stacks import StackDict

# --- Restriction operators ---


@ufl_type
class Restricted(Operator):
    """Restriction."""

    __slots__ = ()
    _side: str
    _ufl_is_terminal_modifier_ = True

    def __new__(cls, expression: Expr) -> Expr:  # type: ignore[misc]
        """Create a new Restricted."""
        if isinstance(expression, ConstantValue):
            return expression
        else:
            return Operator.__new__(cls)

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

    def side(self) -> str:
        """Get the side."""
        return self._side

    def evaluate(
        self,
        x: Any,
        mapping: Mapping[Expr, Any],
        component: tuple[int, ...],
        index_values: StackDict[Index, int],
    ) -> Any:
        """Evaluate."""
        return self.ufl_operands[0].evaluate(x, mapping, component, index_values)

    def __str__(self) -> str:
        """Format as a string."""
        return f"{parstr(self.ufl_operands[0], self)}({self._side})"


@ufl_type
class PositiveRestricted(Restricted):
    """Positive restriction."""

    __slots__ = ()
    _side = "+"


@ufl_type
class NegativeRestricted(Restricted):
    """Negative restriction."""

    __slots__ = ()
    _side = "-"
