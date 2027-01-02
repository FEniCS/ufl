"""This module defines special types for representing mapping of expressions to expressions."""
# Copyright (C) 2014 Martin Sandve Alnæs
#
# This file is part of UFL (https://www.fenicsproject.org)
#
# SPDX-License-Identifier:    LGPL-3.0-or-later

from collections.abc import Iterator
from typing import TYPE_CHECKING, NoReturn

from ufl.argument import Coargument
from ufl.coefficient import Cofunction
from ufl.core.expr import Expr
from ufl.core.operator import Operator
from ufl.core.ufl_type import ufl_type

if TYPE_CHECKING:
    from ufl.domain import AbstractDomain

# --- Non-tensor types ---


@ufl_type
class ExprList(Operator):
    """List of Expr objects. For internal use, never to be created by end users."""

    __slots__ = ()

    def __init__(self, *operands: Expr | Cofunction | Coargument) -> None:
        """Initialise."""
        # A Cofunction or Coargument is stored as an operand although it is not an Expr.
        Operator.__init__(self, operands)  # type: ignore[arg-type]
        # Enable Cofunction/Coargument for BaseForm differentiation
        if not all(isinstance(i, Expr | Cofunction | Coargument) for i in operands):
            raise ValueError("Expecting Expr, Cofunction or Coargument in ExprList.")

    def __getitem__(self, i: int) -> Expr:
        """Get an item."""
        return self.ufl_operands[i]

    def __len__(self) -> int:
        """Get the length."""
        return len(self.ufl_operands)

    def __iter__(self) -> Iterator[Expr]:
        """Return iterable."""
        return iter(self.ufl_operands)

    def __str__(self) -> str:
        """Format as a string."""
        return "ExprList(*({},))".format(", ".join(str(i) for i in self.ufl_operands))

    def __repr__(self) -> str:
        """Representation."""
        r = f"ExprList(*{self.ufl_operands!r})"
        return r

    @property
    def ufl_shape(self) -> tuple[int, ...]:
        """Get the UFL shape."""
        raise ValueError("A non-tensor type has no ufl_shape.")

    @property
    def ufl_free_indices(self) -> tuple[int, ...]:
        """Get the UFL free indices."""
        raise ValueError("A non-tensor type has no ufl_free_indices.")

    def free_indices(self) -> NoReturn:
        """Get the free indices."""
        raise ValueError("A non-tensor type has no free_indices.")

    @property
    def ufl_index_dimensions(self) -> tuple[int, ...]:
        """Get the UFL index dimensions."""
        raise ValueError("A non-tensor type has no ufl_index_dimensions.")

    def index_dimensions(self) -> NoReturn:
        """Get the index dimensions."""
        raise ValueError("A non-tensor type has no index_dimensions.")


@ufl_type
class ExprMapping(Operator):
    """Mapping of Expr objects. For internal use, never to be created by end users."""

    __slots__ = ()

    def __init__(self, *operands: Expr) -> None:
        """Initialise."""
        Operator.__init__(self, operands)
        if not all(isinstance(e, Expr) for e in operands):
            raise ValueError("Expecting Expr in ExprMapping.")

    def ufl_domains(self) -> "tuple[AbstractDomain, ...] | list[AbstractDomain]":
        """Get the UFL domains."""
        # Because this type can act like a terminal if it has no
        # operands, we need to override some recursive operations
        from ufl.domain import extract_domains

        if self.ufl_operands:
            return extract_domains(self)
        else:
            return []

    def __str__(self) -> str:
        """Format as a string."""
        return f"ExprMapping(*{self.ufl_operands!r})"

    def __repr__(self) -> str:
        """Representation."""
        r = f"ExprMapping(*{self.ufl_operands!r})"
        return r

    @property
    def ufl_shape(self) -> tuple[int, ...]:
        """Get the UFL shape."""
        raise ValueError("A non-tensor type has no ufl_shape.")

    @property
    def ufl_free_indices(self) -> tuple[int, ...]:
        """Get the UFL free indices."""
        raise ValueError("A non-tensor type has no ufl_free_indices.")

    def free_indices(self) -> NoReturn:
        """Get the free indices."""
        raise ValueError("A non-tensor type has no free_indices.")

    @property
    def ufl_index_dimensions(self) -> tuple[int, ...]:
        """Get the UFL index dimensions."""
        raise ValueError("A non-tensor type has no ufl_index_dimensions.")

    def index_dimensions(self) -> NoReturn:
        """Get the index dimensions."""
        raise ValueError("A non-tensor type has no index_dimensions.")
