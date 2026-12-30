"""Algorithm for replacing gradients in an expression."""

# Copyright (C) 2008-2016 Martin Sandve Alnæs
#
# This file is part of UFL (https://www.fenicsproject.org)
#
# SPDX-License-Identifier:    LGPL-3.0-or-later

from __future__ import annotations

import warnings
from functools import singledispatchmethod
from typing import TypeVar, overload

from ufl.algorithms.map_integrands import map_integrands
from ufl.classes import (
    Coargument,
    Expr,
    FormArgument,
    Interpolate,
    ReferenceValue,
)
from ufl.corealg.dag_traverser import DAGTraverser
from ufl.domain import AbstractDomain, extract_unique_domain
from ufl.finiteelement import AbstractFiniteElement
from ufl.form import BaseForm, Form
from ufl.integral import Integral

_T = TypeVar("_T", bound=Expr | BaseForm | Integral)


class FunctionPullbackApplier(DAGTraverser[Expr | BaseForm]):
    """A pull back applier for form arguments and interpolations."""

    @singledispatchmethod
    def process(self, o: Expr | BaseForm) -> Expr | BaseForm:
        """Process ``o``.

        Args:
            o: `Expr` or `BaseForm` to be processed.

        Returns:
            Processed `Expr` or `BaseForm`.

        """
        return super().process(o)

    @process.register
    def _(self, o: Expr | BaseForm) -> Expr | BaseForm:
        """Handle Expr and BaseForm."""
        return self.reuse_if_untouched(o)

    @process.register
    def _(self, o: FormArgument) -> Expr:
        """Represent 0-derivatives of a form argument on the reference element."""
        r = ReferenceValue(o)
        space = o.ufl_function_space()
        element = o.ufl_element()

        if r.ufl_shape != element.reference_value_shape:
            raise ValueError(
                "Expecting reference space expression with shape "
                f"'{element.reference_value_shape}', got '{r.ufl_shape}'"
            )
        f = element.pullback.apply(r)
        if f.ufl_shape != space.value_shape:
            raise ValueError(
                f"Expecting pulled back expression with shape '{space.value_shape}', "
                f"got '{f.ufl_shape}'"
            )

        assert f.ufl_shape == o.ufl_shape
        return f

    @process.register
    @DAGTraverser.postorder
    def _(self, o: Interpolate, operand: Expr) -> Expr:
        """Evaluate an interpolation on the reference cell of its target element."""
        dual_arg, _ = o.argument_slots()
        element = o.target_space.ufl_element()
        domain = extract_unique_domain(operand) or dual_arg.ufl_function_space().ufl_domain()
        # Build the node here rather than reconstructing o: the mapped operand
        # no longer has the physical value shape that a subclass may check.
        r = Interpolate(apply_inverse_pullback(operand, element, domain), dual_arg)
        if not isinstance(dual_arg, Coargument):
            # The dual slot contracts the target, so the value is not a field to pull back.
            return r
        return element.pullback.apply(ReferenceValue(r), domain)


def apply_inverse_pullback(
    expr: Expr, element: AbstractFiniteElement, domain: AbstractDomain | None = None
) -> Expr:
    """Map a physical expression onto the reference cell of an element.

    This is a rule on a single node, not a DAG traversal: the expression is
    mapped as a whole, and an interpolation inside it is left alone for
    `apply_function_pullbacks` to lower.

    Args:
        expr: An expression on a physical cell, whose shape must be the
            physical value shape of the element
        element: The element whose pull back is inverted
        domain: The domain to use if the expression carries none

    Returns:
        The expression on the reference cell, with shape
        ``element.reference_value_shape``
    """
    mesh = extract_unique_domain(expr) or domain
    if domain is not None and mesh != domain:
        raise NotImplementedError("Multiple domains not supported")
    # There is no mesh if the expression has no domain and none is given. A pull back whose
    # physical value shape does not depend on the domain, like the identity, accepts that.
    physical_value_shape = element.pullback.physical_value_shape(
        element,
        mesh,  # type: ignore[arg-type]
    )
    if expr.ufl_shape != physical_value_shape:
        raise ValueError(
            f"Expecting physical expression with shape '{physical_value_shape}', "
            f"got '{expr.ufl_shape}'"
        )
    r = element.pullback.apply_inverse(expr, mesh)
    if r.ufl_shape != element.reference_value_shape:
        raise ValueError(
            f"Expecting reference expression with shape "
            f"'{element.reference_value_shape}', got '{r.ufl_shape}'"
        )
    return r


def apply_interpolate_pullbacks(expr: _T) -> _T:
    """Return the expression unchanged.

    Deprecated: `apply_function_pullbacks` now changes the representation of
    the interpolations together with the form arguments.

    Args:
        expr: An Expr or Form

    Returns:
        The expression, unchanged
    """
    warnings.warn(
        "apply_interpolate_pullbacks is deprecated, "
        "apply_function_pullbacks now applies the interpolation pullbacks.",
        DeprecationWarning,
        stacklevel=2,
    )
    return expr


@overload
def apply_function_pullbacks(expr: Form) -> Form: ...


@overload
def apply_function_pullbacks(expr: Integral) -> Integral: ...


@overload
def apply_function_pullbacks(expr: Expr) -> Expr: ...


@overload
def apply_function_pullbacks(expr: BaseForm) -> BaseForm | Expr: ...


def apply_function_pullbacks(expr: Expr | BaseForm | Integral) -> Expr | BaseForm | Integral:
    """Change representation of coefficients and arguments in an expression.

    Applies Piola mappings where applicable and represents all
    form arguments in reference value. An interpolation is evaluated on the
    reference cell of its target element, so its operand is mapped there and
    the result is pulled back to the physical cell for the expression that
    holds it.

    Args:
        expr: An Expression
    """
    return map_integrands(FunctionPullbackApplier(), expr)
