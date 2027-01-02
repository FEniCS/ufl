"""Define the Variable and Label classes.

These are used to label expressions as variables for differentiation.
"""
# Copyright (C) 2008-2016 Martin Sandve Alnæs
#
# This file is part of UFL (https://www.fenicsproject.org)
#
# SPDX-License-Identifier:    LGPL-3.0-or-later

from collections.abc import Hashable, Mapping
from typing import TYPE_CHECKING, Any

from ufl.constantvalue import as_ufl
from ufl.core.expr import Expr
from ufl.core.multiindex import Index
from ufl.core.operator import Operator
from ufl.core.terminal import Terminal
from ufl.core.ufl_type import ufl_type
from ufl.utils.counted import Counted
from ufl.utils.stacks import StackDict

if TYPE_CHECKING:
    from ufl.domain import AbstractDomain


@ufl_type
class Label(Terminal, Counted):
    """Label."""

    __slots__ = ("_count", "_counted_class")

    def __init__(self, count: int | None = None) -> None:
        """Initialise."""
        Terminal.__init__(self)
        Counted.__init__(self, count, Label)

    def __str__(self) -> str:
        """Format as a string."""
        return f"Label({self._count})"

    def __repr__(self) -> str:
        """Representation."""
        return f"Label({self._count})"

    @property
    def ufl_shape(self) -> tuple[int, ...]:
        """Get the UFL shape."""
        raise ValueError("Label has no shape (it is not a tensor expression).")

    @property
    def ufl_free_indices(self) -> tuple[int, ...]:
        """Get the UFL free indices."""
        raise ValueError("Label has no free indices (it is not a tensor expression).")

    @property
    def ufl_index_dimensions(self) -> tuple[int, ...]:
        """Get the UFL index dimensions."""
        raise ValueError("Label has no free indices (it is not a tensor expression).")

    def is_cellwise_constant(self) -> bool:
        """Return true if the object is constant on each cell."""
        return True

    def ufl_domains(self) -> "tuple[AbstractDomain, ...]":
        """Return tuple of domains related to this terminal object."""
        return ()

    def _ufl_signature_data_(self, renumbering: Mapping[Any, int]) -> Hashable:
        """UFL signature data."""
        if self not in renumbering:
            return ("Label", self._count)
        return ("Label", renumbering[self])


@ufl_type
class Variable(Operator):
    """A Variable is a representative for another expression.

    It will be used by the end-user mainly for defining
    a quantity to differentiate w.r.t. using diff.
    Example::

      e = <...>
      e = variable(e)
      f = exp(e**2)
      df = diff(f, e)
    """

    ufl_free_indices = ()
    ufl_index_dimensions = ()
    __slots__ = ()
    ufl_operands: tuple[Expr, Label]

    def __init__(self, expression: Expr | complex, label: Label | None = None) -> None:
        """Initalise."""
        # Conversion
        expression = as_ufl(expression)
        if label is None:
            label = Label()

        # Checks
        if not isinstance(expression, Expr):
            raise ValueError("Expecting Expr.")
        if not isinstance(label, Label):
            raise ValueError("Expecting a Label.")
        if expression.ufl_free_indices:
            raise ValueError("Variable cannot wrap an expression with free indices.")

        Operator.__init__(self, (expression, label))

    @property
    def ufl_shape(self) -> tuple[int, ...]:
        """Return the shape of the first operand."""
        return self.ufl_operands[0].ufl_shape

    def ufl_domains(self) -> "tuple[AbstractDomain, ...]":
        """Get the UFL domains."""
        from ufl.domain import extract_domains

        return extract_domains(self.ufl_operands[0])

    def evaluate(
        self,
        x: Any,
        mapping: Mapping[Expr, Any],
        component: tuple[int, ...],
        index_values: StackDict[Index, int],
    ) -> Any:
        """Evaluate."""
        a = self.ufl_operands[0].evaluate(x, mapping, component, index_values)
        return a

    def expression(self) -> Expr:
        """Get expression."""
        return self.ufl_operands[0]

    def label(self) -> Label:
        """Get label."""
        return self.ufl_operands[1]

    def __eq__(self, other: object) -> bool:
        """Check equality."""
        return (
            isinstance(other, Variable)
            and self.ufl_operands[1] == other.ufl_operands[1]
            and self.ufl_operands[0] == other.ufl_operands[0]
        )

    def __str__(self) -> str:
        """Format as a string."""
        return f"var{self.ufl_operands[1].count()}({self.ufl_operands[0]})"
