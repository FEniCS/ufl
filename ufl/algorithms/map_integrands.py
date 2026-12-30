"""Basic algorithms for applying functions to sub-expressions."""

# Copyright (C) 2008-2016 Martin Sandve Alnæs
#
# This file is part of UFL (https://www.fenicsproject.org)
#
# SPDX-License-Identifier:    LGPL-3.0-or-later

# NOTE: Placing this under algorithms/ because I want corealg/ to stay clean
# as part of a careful refactoring process, and this file depends on ufl.form
# which drags in a lot of stuff.

from collections.abc import Callable, Container
from typing import Any, cast, overload

from ufl.action import Action
from ufl.adjoint import Adjoint
from ufl.constantvalue import Zero
from ufl.core.expr import Expr
from ufl.corealg.map_dag import map_expr_dag
from ufl.form import BaseForm, Form, FormSum, ZeroBaseForm
from ufl.integral import Integral


@overload
def map_integrands(
    function: Callable[[Any], Expr | BaseForm],
    form: Form,
    only_integral_type: Container[str] | None = None,
) -> Form: ...


@overload
def map_integrands(
    function: Callable[[Any], Expr | BaseForm],
    form: Integral,
    only_integral_type: Container[str] | None = None,
) -> Integral: ...


@overload
def map_integrands(
    function: Callable[[Any], Expr | BaseForm],
    form: Expr,
    only_integral_type: Container[str] | None = None,
) -> Expr: ...


@overload
def map_integrands(
    function: Callable[[Any], Expr | BaseForm],
    form: BaseForm,
    only_integral_type: Container[str] | None = None,
) -> BaseForm | Expr: ...


def map_integrands(
    function: Callable[[Any], Expr | BaseForm],
    form: Expr | BaseForm | Integral,
    only_integral_type: Container[str] | None = None,
) -> Expr | BaseForm | Integral:
    """Map integrands.

    Apply transform(expression) to each integrand expression in form, or
    to form if it is an Expr.
    """
    if isinstance(form, Form):
        mapped_integrals = [
            map_integrands(function, itg, only_integral_type) for itg in form.integrals()
        ]
        nonzero_integrals = [
            itg for itg in mapped_integrals if not isinstance(itg.integrand(), Zero)
        ]
        return Form(nonzero_integrals)
    elif isinstance(form, Integral):
        itg = form
        if (only_integral_type is None) or (itg.integral_type() in only_integral_type):
            # The integrand of an Integral is an Expr.
            return itg.reconstruct(cast(Expr, function(itg.integrand())))
        else:
            return itg
    elif isinstance(form, FormSum):
        mapped_components = [
            map_integrands(function, component, only_integral_type)
            for component in form.components()
        ]
        # A component that loses all its integrals vanishes. An empty Form has lost its
        # arguments, so the zero takes them from the component before the map.
        mapped_components = [
            ZeroBaseForm(component.arguments())
            if isinstance(mapped, Form) and mapped.empty()
            else mapped
            for mapped, component in zip(mapped_components, form.components())
        ]
        nonzero_components = [
            (component, w)
            for component, w in zip(mapped_components, form.weights())
            # Catch ufl.Zero and ZeroBaseForm
            if component != 0
        ]

        if not nonzero_components:
            # Every component vanished: preserve the argument shape (which may
            # include a new derivative direction picked up while mapping)
            # instead of collapsing to a bare `0` and losing it.
            vanished = mapped_components[0]
            assert isinstance(vanished, BaseForm)
            return ZeroBaseForm(vanished.arguments())

        # Simplify case with one nonzero component and the corresponding weight is 1
        if len(nonzero_components) == 1 and nonzero_components[0][1] == 1:
            return nonzero_components[0][0]

        if all(not isinstance(component, BaseForm) for component, _ in nonzero_components):
            # Simplification of `BaseForm` objects may turn `FormSum` into a sum of `Expr` objects
            # that are not `BaseForm`, i.e. into a `Sum` object.
            # Example: `Action(Adjoint(c*), u)` with `c*` a `Coargument` and u a `Coefficient`.
            total = sum(component * w for component, w in nonzero_components)
            assert isinstance(total, Expr)
            return total
        # FormSum expects BaseForm components. A mix of forms and of expressions that
        # are not forms is not ruled out here.
        return FormSum(*nonzero_components)  # type: ignore[arg-type]
    elif isinstance(form, Adjoint):
        # Zeros are caught inside `Adjoint.__new__`
        mapped = map_integrands(function, form._form, only_integral_type)
        # Adjoint takes a BaseForm, and fails for any other expression.
        assert isinstance(mapped, BaseForm)
        return Adjoint(mapped)
    elif isinstance(form, Action):
        left = map_integrands(function, form._left, only_integral_type)
        right = map_integrands(function, form._right, only_integral_type)
        # Zeros are caught inside `Action.__new__`
        return Action(left, right)
    elif isinstance(form, ZeroBaseForm):
        # An argument is not a form with integrands, so it is mapped as a whole.
        # The function is expected to return an argument for an argument, which its
        # declared type does not say.
        return ZeroBaseForm(
            tuple(function(arg) for arg in form._arguments)  # type: ignore[misc]
        )
    elif isinstance(form, Expr | BaseForm):
        integrand = form
        return function(integrand)
    else:
        raise ValueError("Expecting Form, Integral or Expr.")


@overload
def map_integrand_dags(
    function: Callable[..., Expr | BaseForm],
    form: Form,
    only_integral_type: Container[str] | None = None,
    compress: bool = True,
) -> Form: ...


@overload
def map_integrand_dags(
    function: Callable[..., Expr | BaseForm],
    form: Integral,
    only_integral_type: Container[str] | None = None,
    compress: bool = True,
) -> Integral: ...


@overload
def map_integrand_dags(
    function: Callable[..., Expr | BaseForm],
    form: Expr,
    only_integral_type: Container[str] | None = None,
    compress: bool = True,
) -> Expr: ...


@overload
def map_integrand_dags(
    function: Callable[..., Expr | BaseForm],
    form: BaseForm,
    only_integral_type: Container[str] | None = None,
    compress: bool = True,
) -> BaseForm | Expr: ...


def map_integrand_dags(
    function: Callable[..., Expr | BaseForm],
    form: Expr | BaseForm | Integral,
    only_integral_type: Container[str] | None = None,
    compress: bool = True,
) -> Expr | BaseForm | Integral:
    """Map integrand dags."""
    return map_integrands(
        lambda expr: map_expr_dag(function, expr, compress), form, only_integral_type
    )
