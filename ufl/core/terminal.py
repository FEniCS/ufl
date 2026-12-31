"""This module defines the Terminal class.

Terminal the superclass for all types that are terminal nodes in an expression tree.
"""
# Copyright (C) 2008-2016 Martin Sandve Alnæs
#
# This file is part of UFL (https://www.fenicsproject.org)
#
# SPDX-License-Identifier:    LGPL-3.0-or-later
#
# Modified by Anders Logg, 2008
# Modified by Massimiliano Leoni, 2016

from __future__ import annotations

import warnings
from typing import TYPE_CHECKING

from ufl.core.expr import Expr
from ufl.core.ufl_type import ufl_type

if TYPE_CHECKING:
    from ufl.finiteelement import AbstractFiniteElement
    from ufl.functionspace import BaseFunctionSpace


@ufl_type
class Terminal(Expr):
    """Base class for terminal objects.

    A terminal node in the UFL expression tree.
    """

    _ufl_is_terminal_ = True
    __slots__ = ()

    def __init__(self):
        """Initialise the terminal."""
        Expr.__init__(self)

    ufl_operands = ()

    @property
    def ufl_free_indices(self) -> tuple[int, ...]:
        """A terminal has no free indices, unless a subclass defines them."""
        return ()

    @property
    def ufl_index_dimensions(self) -> tuple[int, ...]:
        """A terminal has no free indices, unless a subclass defines them."""
        return ()

    def ufl_domains(self):
        """Return tuple of domains related to this terminal object."""
        raise NotImplementedError("Missing implementation of domains().")

    def _ufl_converted_value_(self) -> float | complex | None:
        """Return the value from the type's own conversion to a number, or None.

        Expr.__float__ and Expr.__complex__ call evaluate, so they are not used.
        """
        cls = type(self)
        for convert, inherited in (
            (float, cls.__float__ is Expr.__float__),
            (complex, cls.__complex__ is Expr.__complex__),
        ):
            if not inherited:
                try:
                    return convert(self)
                except Exception:
                    continue
        return None

    def evaluate(self, x, mapping, component, index_values, derivatives=()):
        """Get *self* from *mapping* and return the component asked for."""
        f = mapping.get(self)
        # No mapping, trying to evaluate self as a constant
        if f is None:
            value = self._ufl_converted_value_()
            if value is not None:
                return 0.0 if derivatives else value
            # If it has an ufl_evaluate function, call it
            if hasattr(self, "ufl_evaluate"):
                return self.ufl_evaluate(x, component, derivatives)
            # Take component if any
            warnings.warn(
                f"Couldn't map '{self}' to a float, returning ufl object without evaluation."
            )
            f = self
            if component:
                f = f[component]
            return f

        # Found a callable in the mapping
        if callable(f):
            if derivatives:
                f = f(x, derivatives)
            else:
                f = f(x)
        else:
            if derivatives:
                return 0.0

        # Take component if any (expecting nested tuple)
        for c in component:
            f = f[c]
        return f

    def _evaluate_derivatives(self, x, mapping, component, index_values, derivatives):
        """Evaluate derivatives of the terminal in the given directions."""
        return self.evaluate(x, mapping, component, index_values, derivatives=derivatives)

    def _ufl_signature_data_(self, renumbering):
        """Default signature data for of terminals just return the repr string."""
        return repr(self)

    def _ufl_compute_hash_(self):
        """Default hash of terminals just hash the repr string."""
        return hash(repr(self))

    def __eq__(self, other):
        """Default comparison of terminals just compare repr strings."""
        return repr(self) == repr(other)


# --- Subgroups of terminals ---


@ufl_type
class FormArgument(Terminal):
    """An abstract class for a form argument (a thing in a primal finite element space)."""

    __slots__ = ()

    def __init__(self):
        """Initialise the form argument."""
        Terminal.__init__(self)

    if TYPE_CHECKING:
        # Declared for type checking only. The concrete form arguments inherit these
        # from ``BaseArgument`` and ``BaseCoefficient``, which follow this class in
        # their method resolution order, so defining them here would shadow them.

        def ufl_function_space(self) -> BaseFunctionSpace:
            """Get the function space of this form argument."""

        def ufl_element(self) -> AbstractFiniteElement:
            """Get the finite element of the function space of this form argument."""
