"""Tools to strip away and reattach coordinate derivatives.

This is used in compute_form_data.
"""

# Copyright (C) 2018 Florian Wechsung
#
# This file is part of UFL (https://www.fenicsproject.org)
#
# SPDX-License-Identifier:    LGPL-3.0-or-later

from collections.abc import Sequence
from functools import singledispatchmethod
from typing import overload

import ufl.classes
from ufl.classes import Expr, Integral
from ufl.corealg.dag_traverser import DAGTraverser
from ufl.differentiation import CoordinateDerivative
from ufl.exprcontainers import ExprList, ExprMapping

_CoordinateDerivativeOperands = tuple[ExprList, ExprList, ExprMapping]
"""The operands of a ``CoordinateDerivative`` after its integrand.

These are the coefficients, the arguments and the coefficient derivatives.
"""


class CoordinateDerivativeIsOutermostChecker(DAGTraverser[bool]):
    """Traverses the tree to make sure that CoordinateDerivatives are only on the outside.

    The visitor returns False as long as no CoordinateDerivative has been seen.
    """

    @singledispatchmethod
    def process(self, o: ufl.classes.Expr) -> bool:
        """Process ``o``."""
        return super().process(o)

    @process.register
    def _(self, o: ufl.classes.MultiIndex) -> bool:
        """Apply to multi_index."""
        return False

    @process.register
    def _(self, o: ufl.classes.Terminal) -> bool:
        """Apply to terminal."""
        return False

    @process.register
    @DAGTraverser.postorder
    def _(self, o: ufl.classes.Expr, *operands: bool) -> bool:
        """Apply to expr.

        If we have already seen a CoordinateDerivative, then no other
        expressions apart from more CoordinateDerivatives are allowed to wrap
        around it.
        """
        if any(operands):
            raise ValueError("CoordinateDerivative(s) must be outermost")
        return False

    @process.register
    @DAGTraverser.postorder
    def _(self, o: ufl.classes.CoordinateDerivative, expr: bool, *_: bool) -> bool:
        """Apply to coordinate derivative."""
        return True


@overload
def strip_coordinate_derivatives(
    integrals: list[Integral],
) -> list[tuple[Integral, list[_CoordinateDerivativeOperands]]] | tuple[list[Integral], None]: ...


@overload
def strip_coordinate_derivatives(
    integrals: Integral,
) -> tuple[Integral, list[_CoordinateDerivativeOperands]]: ...


def strip_coordinate_derivatives(
    integrals: list[Integral] | Integral,
) -> (
    list[tuple[Integral, list[_CoordinateDerivativeOperands]]]
    | tuple[list[Integral], None]
    | tuple[Integral, list[_CoordinateDerivativeOperands]]
):
    """Strip coordinate derivatives."""
    if isinstance(integrals, list):
        if len(integrals) == 0:
            return integrals, None
        stripped_integrals_and_cds = []
        for integral in integrals:
            (si, cd) = strip_coordinate_derivatives(integral)
            stripped_integrals_and_cds.append((si, cd))
        return stripped_integrals_and_cds

    elif isinstance(integrals, Integral):
        integral = integrals
        integrand = integral.integrand()
        checker = CoordinateDerivativeIsOutermostChecker()
        checker(integrand)
        coordinate_derivatives: list[_CoordinateDerivativeOperands] = []

        def take_top_coordinate_derivatives(o: Expr) -> Expr:
            """Get all coordinate derivatives and store them.

            So we can apply them later again.
            """
            if isinstance(o, CoordinateDerivative):
                o_ = o.ufl_operands
                coordinate_derivatives.append((o_[1], o_[2], o_[3]))
                return take_top_coordinate_derivatives(o_[0])
            else:
                return o

        newintegrand = take_top_coordinate_derivatives(integrand)
        return (integral.reconstruct(integrand=newintegrand), coordinate_derivatives)

    else:
        raise ValueError(f"Invalid type {integrals.__class__.__name__}")


def attach_coordinate_derivatives(
    integral: Integral, coordinate_derivatives: Sequence[_CoordinateDerivativeOperands] | None
) -> Integral:
    """Attach coordinate derivatives."""
    if coordinate_derivatives is None:
        return integral

    if isinstance(integral, Integral):
        integrand = integral.integrand()
        # apply the stored coordinate derivatives back onto the integrand
        for tup in reversed(coordinate_derivatives):
            integrand = CoordinateDerivative(integrand, tup[0], tup[1], tup[2])
        return integral.reconstruct(integrand=integrand)
    else:
        raise ValueError(f"Invalid type {integral.__class__.__name__}")
