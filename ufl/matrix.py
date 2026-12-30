"""This module defines the Matrix class."""
# Copyright (C) 2021 India Marsden
#
# This file is part of UFL (https://www.fenicsproject.org)
#
# SPDX-License-Identifier:    LGPL-3.0-or-later
#
# Modified by Nacime Bouziani, 2021-2022.

from ufl.argument import Argument
from ufl.core.ufl_type import ufl_type
from ufl.domain import AbstractDomain
from ufl.form import BaseForm
from ufl.functionspace import AbstractFunctionSpace
from ufl.utils.counted import Counted

# --- The Matrix class represents a matrix, an assembled two form ---


@ufl_type
class Matrix(BaseForm, Counted):
    """An assemble linear operator between two function spaces."""

    # Not an Expr, so this doesn't come from the ufl_type() decorator. A
    # Matrix has no ufl_operands to descend into: it's a leaf whose domains
    # and arguments are derived from its function spaces, so generic
    # traversal (e.g. traverse_unique_terminals) should stop here.
    _ufl_is_terminal_ = True

    __slots__ = (
        "_arguments",
        "_coefficients",
        "_count",
        "_counted_class",
        "_domains",
        "_hash",
        "_repr",
        "_ufl_function_spaces",
        "_ufl_shape",
        "ufl_operands",
    )
    _ufl_function_spaces: tuple[AbstractFunctionSpace, AbstractFunctionSpace]
    _hash: int | None

    def __getnewargs__(self) -> tuple[AbstractFunctionSpace, AbstractFunctionSpace, int]:
        """Get new args."""
        return (self._ufl_function_spaces[0], self._ufl_function_spaces[1], self._count)

    def __init__(
        self,
        row_space: AbstractFunctionSpace,
        column_space: AbstractFunctionSpace,
        count: int | None = None,
    ) -> None:
        """Initialise."""
        BaseForm.__init__(self)
        Counted.__init__(self, count, Matrix)

        if not isinstance(row_space, AbstractFunctionSpace):
            raise ValueError("Expecting a FunctionSpace as the row space.")

        if not isinstance(column_space, AbstractFunctionSpace):
            raise ValueError("Expecting a FunctionSpace as the column space.")

        self._ufl_function_spaces = (row_space, column_space)

        self.ufl_operands = ()
        self._domains = None
        self._hash = None
        self._repr = (
            f"Matrix({self._ufl_function_spaces[0]!r} "
            f"{self._ufl_function_spaces[1]!r}, {self._count!r})"
        )

    def ufl_function_spaces(self) -> tuple[AbstractFunctionSpace, AbstractFunctionSpace]:
        """Get the tuple of function spaces of this coefficient."""
        return self._ufl_function_spaces

    def _analyze_form_arguments(self) -> None:
        """Define arguments of a matrix when considered as a form."""
        self._arguments = (
            Argument(self._ufl_function_spaces[0], 0),
            Argument(self._ufl_function_spaces[1], 1),
        )
        self._coefficients = ()

    def _analyze_domains(self) -> None:
        """Analyze which domains can be found in a Matrix."""
        from ufl.domain import join_domains, sort_domains

        # Collect unique domains
        domains = (fs.ufl_domain() for fs in self._ufl_function_spaces)
        self._domains = sort_domains(join_domains([d for d in domains if d is not None]))

    def ufl_domains(self) -> tuple[AbstractDomain, ...]:
        """Return all domains found in the base form."""
        if self._domains is None:
            self._analyze_domains()
        assert self._domains is not None
        return self._domains

    def __str__(self) -> str:
        """Format as a string."""
        count = str(self._count)
        if len(count) == 1:
            return f"A_{count}"
        else:
            return f"A_{{{count}}}"

    def __repr__(self) -> str:
        """Representation."""
        return self._repr

    def __hash__(self) -> int:
        """Hash."""
        if self._hash is None:
            self._hash = hash(self._repr)
        return self._hash

    def equals(self, other: object) -> bool:
        """Compare the concrete type, count and function spaces."""
        if type(other) is not type(self):
            return False
        if self is other:
            return True
        return (
            self._count == other._count and self._ufl_function_spaces == other._ufl_function_spaces
        )
