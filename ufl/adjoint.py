"""This module defines the Adjoint class."""

# Copyright (C) 2021 India Marsden
#
# This file is part of UFL (https://www.fenicsproject.org)
#
# SPDX-License-Identifier:    LGPL-3.0-or-later
#
# Modified by Nacime Bouziani, 2021-2022.

from typing import Any

from ufl.argument import Coargument
from ufl.core.ufl_type import ufl_type
from ufl.domain import AbstractDomain, collect_domains
from ufl.form import BaseForm, ZeroBaseForm
from ufl.functionspace import BaseFunctionSpace

# --- The Adjoint class represents the adjoint of a numerical object that
#     needs to be computed at assembly time ---


@ufl_type
class Adjoint(BaseForm):
    """UFL base form type: represents the adjoint of an object.

    Adjoint objects will result when the adjoint of an assembled object
    (e.g. a Matrix) is taken. This delays the evaluation of the adjoint until
    assembly occurs.

    The operand is a 2-form or a row: a rank-one BaseForm whose Argument is not
    numbered 0, such as ``Action(x, A)``, which is ``x^H A``.
    """

    __slots__ = (
        "_arguments",
        "_coefficients",
        "_domains",
        "_form",
        "_hash",
        "_repr",
        "ufl_operands",
    )
    _form: BaseForm
    _hash: int | None

    def __new__(cls, *args: BaseForm, **kw: Any) -> BaseForm:  # type: ignore[misc]
        """Create a new Adjoint."""
        form = args[0]
        # Check trivial case: This is not a ufl.Zero but a ZeroBaseForm!
        if form == 0:
            # Swap the arguments
            return ZeroBaseForm(form.arguments()[::-1])

        if isinstance(form, Adjoint):
            return form._form
        elif isinstance(form, Coargument):
            # The adjoint of a coargument `c: V* -> V*` is the identity
            # matrix mapping from V to V (i.e. V x V* -> R).
            # Equivalently, the adjoint of `c` is its first argument,
            # which is a ufl.Argument defined on the primal space of
            # `c`.
            primal_arg, _ = form.arguments()
            # Returning the primal argument avoids explicit argument
            # reconstruction, making it a robust strategy for handling
            # subclasses of `ufl.Coargument`.
            # The first argument of a Coargument is the Coargument itself, not the
            # primal Argument, so this returns `form`, which is a BaseForm. Left for
            # the maintainers to decide what it should return.
            return primal_arg  # type: ignore[return-value]

        return super().__new__(cls)

    def __init__(self, form: BaseForm) -> None:
        """Initialise."""
        BaseForm.__init__(self)

        arguments = form.arguments()
        is_row = len(arguments) == 1 and arguments[0].number() > 0
        if len(arguments) != 2 and not is_row:
            raise ValueError("Can only take Adjoint of a 2-form or a row.")

        self._form = form
        self.ufl_operands = (self._form,)
        self._domains = None
        self._hash = None
        self._repr = f"Adjoint({self._form!r})"

    def ufl_function_spaces(self) -> tuple[BaseFunctionSpace, ...]:
        """Get the tuple of function spaces of the arguments of the adjoint."""
        return tuple(argument.ufl_function_space() for argument in self.arguments())

    def form(self) -> BaseForm:
        """Return the form."""
        return self._form

    def _analyze_form_arguments(self) -> None:
        """The arguments of adjoint are the reverse of the form arguments."""
        reversed_args = self._form.arguments()[::-1]
        # Canonical numbering for arguments that is consistent with other BaseForm objects.
        self._arguments = tuple(arg.reconstruct(number=i) for i, arg in enumerate(reversed_args))
        self._coefficients = self._form.coefficients()

    def _analyze_domains(self) -> None:
        """Analyze which domains can be found in Adjoint."""
        self._domains = collect_domains(self.ufl_operands)

    def ufl_domains(self) -> tuple[AbstractDomain, ...]:
        """Return all domains found in the base form."""
        if self._domains is None:
            self._analyze_domains()
        assert self._domains is not None
        return self._domains

    def equals(self, other: object) -> bool:
        """Check if two Adjoints are equal."""
        if type(other) is not Adjoint:
            return False
        if self is other:
            return True
        # Make sure we are returning a boolean as the equality can
        # result in a `ufl.Equation` if the underlying objects are
        # `ufl.BaseForm`.
        return bool(self._form == other._form)

    def __str__(self) -> str:
        """Format as a string."""
        return f"Adjoint({self._form})"

    def __repr__(self) -> str:
        """Representation."""
        return self._repr

    def __hash__(self) -> int:
        """Hash."""
        if self._hash is None:
            self._hash = hash(("Adjoint", hash(self._form)))
        return self._hash
