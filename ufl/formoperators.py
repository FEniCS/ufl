"""Various high level ways to transform a complete Form into a new Form."""
# Copyright (C) 2008-2016 Martin Sandve Alnæs
#
# This file is part of UFL (https://www.fenicsproject.org)
#
# SPDX-License-Identifier:    LGPL-3.0-or-later
#
# Modified by Anders Logg, 2009
# Modified by Massimiliano Leoni, 2016
# Modified by Cecile Daversin-Catty, 2018

from collections.abc import Mapping, Sequence
from typing import Any, overload

import numpy as np

from ufl.action import Action
from ufl.adjoint import Adjoint
from ufl.algorithms import (
    compute_energy_norm,
    compute_form_action,
    compute_form_adjoint,
    compute_form_functional,
    compute_form_lhs,
    compute_form_rhs,
    expand_derivatives,
    extract_arguments,
    formsplitter,
    replace,  # noqa: F401
)
from ufl.argument import Argument, BaseArgument
from ufl.cell import AbstractCell
from ufl.checks import is_true_ufl_scalar
from ufl.coefficient import Coefficient, Cofunction
from ufl.constantvalue import as_ufl
from ufl.core.base_form_operator import BaseFormOperator
from ufl.core.expr import Expr, ufl_err_str
from ufl.core.multiindex import FixedIndex, MultiIndex
from ufl.corealg.traversal import unique_pre_traversal
from ufl.differentiation import (
    BaseFormCoordinateDerivative,
    BaseFormDerivative,
    BaseFormOperatorCoordinateDerivative,
    BaseFormOperatorDerivative,
    CoefficientDerivative,
    CoordinateDerivative,
)
from ufl.exprcontainers import ExprList, ExprMapping
from ufl.finiteelement import AbstractFiniteElement
from ufl.form import BaseForm, Form, FormSum, ZeroBaseForm, as_form
from ufl.functionspace import FunctionSpace
from ufl.geometry import SpatialCoordinate
from ufl.indexed import Indexed
from ufl.pullback import AbstractPullback, IdentityPullback, MixedPullback
from ufl.sobolevspace import SobolevSpace, smallest_common_superspace
from ufl.sorting import sorted_expr
from ufl.split_functions import split
from ufl.tensors import ListTensor, as_tensor
from ufl.variable import Variable


class _MixedElement(AbstractFiniteElement):
    """A mixed element."""

    def __init__(self, sub_elements: Sequence[AbstractFiniteElement]) -> None:
        """Initialise a mixed element."""
        for e in sub_elements:
            assert e.cell == sub_elements[0].cell
        if all(isinstance(e.pullback, IdentityPullback) for e in sub_elements):
            self._pullback: AbstractPullback = IdentityPullback()
        else:
            self._pullback = MixedPullback(self)
        self._sub_elements = sub_elements

    def __repr__(self) -> str:
        """Format as string for evaluation as Python object."""
        return f"ufl.formoperators._MixedElement({self._sub_elements!r})"

    def __str__(self) -> str:
        """Format as string for nice printing."""
        return f"<MixedElement with {len(self._sub_elements)} sub-element(s)>"

    def __hash__(self) -> int:
        """Return a hash."""
        return hash(f"{self!r}")

    def __eq__(self, other: object) -> bool:
        """Check if this element is equal to another element."""
        return type(self) is type(other) and repr(self) == repr(other)

    @property
    def sobolev_space(self) -> SobolevSpace:
        """Return the underlying Sobolev space."""
        return smallest_common_superspace(*(e.sobolev_space for e in self._sub_elements))

    @property
    def pullback(self) -> AbstractPullback:
        """Return the pullback for this element."""
        return self._pullback

    @property
    def embedded_superdegree(self) -> int | None:
        """Degree of the minimum degree Lagrange space that spans this element."""
        degrees = [e.embedded_superdegree for e in self._sub_elements]
        # A sub-element outside every Lagrange space puts the mixed element outside too.
        if any(degree is None for degree in degrees):
            return None
        return max(degree for degree in degrees if degree is not None)

    @property
    def embedded_subdegree(self) -> int:
        """Degree of the maximum degree Lagrange space that is spanned by this element."""
        return min(e.embedded_subdegree for e in self._sub_elements)

    @property
    def cell(self) -> AbstractCell:
        """Return the cell of the finite element."""
        return self._sub_elements[0].cell

    @property
    def reference_value_shape(self) -> tuple[int, ...]:
        """Return the shape of the value space on the reference cell."""
        return (sum(e.reference_value_size for e in self._sub_elements),)

    @property
    def sub_elements(self) -> Sequence[AbstractFiniteElement]:
        """Return list of sub-elements."""
        return self._sub_elements


def extract_blocks(
    form: Form, i: int | None = None, j: int | None = None, replace_argument: bool = True
) -> Form | Sequence[Form | None] | Sequence[Sequence[Form | None]] | None:
    """Extract blocks.

    Given a linear or bilinear form on a mixed space,
    extract the block corresponding to the indices ix, iy.

    Example:
       a = inner(grad(u), grad(v))*dx + div(u)*q*dx + div(v)*p*dx
       extract_blocks(a, 0, 0) -> inner(grad(u), grad(v))*dx
       extract_blocks(a) -> [inner(grad(u), grad(v))*dx, div(v)*p*dx, div(u)*q*dx, 0]
    """
    return formsplitter.extract_blocks(form, i, j, replace_argument=replace_argument)


@overload
def lhs(form: Form) -> Form: ...


@overload
def lhs(form: BaseForm) -> Expr | BaseForm: ...


def lhs(form: Expr | BaseForm) -> Expr | BaseForm:
    """Get the left hand side.

    Given a combined bilinear and linear form,
    extract the left hand side (bilinear form part).

    Example:
        a = u*v*dx + f*v*dx
        a = lhs(a) -> u*v*dx
    """
    form = as_form(form)
    form = expand_derivatives(form)
    # compute_form_lhs is declared for a Form. Another BaseForm, such as a ZeroBaseForm, is
    # passed on as it is. For a mixed function space without blocks the result is the
    # int 0. Both are left for the maintainers to decide.
    return compute_form_lhs(form)  # type: ignore[arg-type, return-value]


@overload
def rhs(form: Form) -> Form: ...


@overload
def rhs(form: BaseForm) -> Expr | BaseForm: ...


def rhs(form: Expr | BaseForm) -> Expr | BaseForm:
    """Get the right hand side.

    Given a combined bilinear and linear form,
    extract the right hand side (negated linear form part).

    Example:
        a = u*v*dx + f*v*dx
        L = rhs(a) -> -f*v*dx
    """
    form = as_form(form)
    form = expand_derivatives(form)
    # As in lhs: a BaseForm that is not a Form is passed on as it is, and for a mixed
    # function space without blocks the result is the int 0.
    return compute_form_rhs(form)  # type: ignore[arg-type, return-value]


@overload
def system(form: Form) -> tuple[Form, Form]: ...


@overload
def system(form: BaseForm) -> tuple[Expr | BaseForm, Expr | BaseForm]: ...


def system(form: BaseForm) -> tuple[Expr | BaseForm, Expr | BaseForm]:
    """Split a form into the left hand side and right hand side.

    See ``lhs`` and ``rhs``.
    """
    return lhs(form), rhs(form)


@overload
def functional(form: Form) -> Form: ...


@overload
def functional(form: BaseForm) -> Expr | BaseForm: ...


def functional(
    form: Expr | BaseForm,
) -> Expr | BaseForm:  # TODO: Does this make sense for anything other than testing?
    """Extract the functional part of form."""
    form = as_form(form)
    expanded = expand_derivatives(form)
    # Only a BaseForm has arguments to split by. Checked for the type checker.
    assert isinstance(expanded, BaseForm)
    return compute_form_functional(expanded)


@overload
def action(
    form: Form,
    coefficient: Expr | Sequence[Expr] | None = None,
    derivatives_expanded: bool | None = None,
) -> Form: ...


@overload
def action(
    form: Expr | BaseForm,
    coefficient: Expr | BaseForm,
    derivatives_expanded: bool | None = None,
) -> Expr | BaseForm: ...


def action(
    form: Expr | BaseForm,
    coefficient: Expr | BaseForm | Sequence[Expr] | None = None,
    derivatives_expanded: bool | None = None,
) -> Expr | BaseForm:
    """Get the action.

    Given a bilinear form, return a linear form
    with an additional coefficient, representing the
    action of the form on the coefficient. This can be
    used for matrix-free methods.
    For formbase objects,coefficient can be any object of the correct type,
    and this function returns an Action object.

    When `action` is being called multiple times on the same form, expanding derivatives
    become expensive -> `derivatives_expanded` enables to use caching mechanisms to avoid that.
    """
    if isinstance(form, BaseForm) and not form.arguments():
        raise ValueError("Cannot take the action of a form without arguments.")
    if isinstance(coefficient, BaseForm) and not coefficient.arguments():
        raise ValueError("Cannot take the action on a 0-form, which has no arguments.")
    is_coefficient_valid = not isinstance(coefficient, BaseForm) or (
        isinstance(coefficient, BaseFormOperator) and len(coefficient.arguments()) == 1
    )
    if isinstance(form, BaseForm) and is_coefficient_valid:
        if not derivatives_expanded:
            # For external operators differentiation may turn a Form into a FormSum,
            # and a FormSum's components may themselves simplify back into a single
            # Form (e.g. a term cancelling against a ZeroBaseForm).
            form = expand_derivatives(form)
        if isinstance(form, Form):
            return compute_form_action(form, coefficient)
    # Only a Form can do without a coefficient or take one for each part of a mixed space.
    # An Action raises a TypeError for these.
    return Action(form, coefficient)  # type: ignore[arg-type]


@overload
def energy_norm(form: Form, coefficient: Coefficient | None = None) -> Form: ...


@overload
def energy_norm(form: BaseForm, coefficient: Coefficient | None = None) -> Expr | BaseForm: ...


def energy_norm(form: Expr | BaseForm, coefficient: Coefficient | None = None) -> Expr | BaseForm:
    """Get the energy norm.

    Given a bilinear form *a* and a coefficient *f*,
    return the functional :math:`a(f,f)`.
    """
    form = as_form(form)
    expanded = expand_derivatives(form)
    # Only a BaseForm has arguments to replace. Checked for the type checker.
    assert isinstance(expanded, BaseForm)
    return compute_energy_norm(expanded, coefficient)


@overload
def adjoint(
    form: Form,
    reordered_arguments: tuple[Argument, Argument]
    | tuple[tuple[Argument, Argument], ...]
    | None = None,
    derivatives_expanded: bool | None = None,
) -> Form: ...


@overload
def adjoint(
    form: BaseForm,
    reordered_arguments: tuple[Argument, Argument]
    | tuple[tuple[Argument, Argument], ...]
    | None = None,
    derivatives_expanded: bool | None = None,
) -> BaseForm: ...


def adjoint(
    form: Expr | BaseForm,
    reordered_arguments: tuple[Argument, Argument]
    | tuple[tuple[Argument, Argument], ...]
    | None = None,
    derivatives_expanded: bool | None = None,
) -> BaseForm:
    """Get the adjoint.

    Given a combined bilinear form, compute the adjoint form by
    changing the ordering (count) of the test and trial functions, and
    taking the complex conjugate of the result.

    By default, new :py:class:`ufl.Argument` objects will be created with
    opposite ordering. However, if the adjoint form is to
    be added to other forms later, their arguments must match.
    In that case, the user must provide a tuple ``reordered_arguments=(u2,v2)``.

    If the form is a baseform instance instead of a Form object, we return an Adjoint
    object instructing the adjoint to be computed at a later point.

    When :py:func:`adjoint` is being called multiple times on the same form, expanding derivatives
    become expensive -> ``derivatives_expanded`` enables to use caching mechanisms to avoid that.
    """
    form = as_form(form)
    if isinstance(form, BaseForm):
        # Allow BaseForm objects that are not BaseForm such as Adjoint since there are cases
        # where we need to expand derivatives: e.g. to get the number of arguments
        #   => For example: Adjoint(Action(2-form, derivative(u,u)))
        if not derivatives_expanded:
            # For external operators differentiation may turn a Form into a FormSum
            form = expand_derivatives(form)
        if isinstance(form, Form):
            return compute_form_adjoint(form, reordered_arguments)
    # A base form is expected to stay one when its derivatives are expanded.
    return Adjoint(form)  # type: ignore[arg-type]


def zero_lists(shape: tuple[int, ...]) -> list[Any]:
    """Createa list of zeros of the given shape."""
    if len(shape) == 0:
        raise ValueError("Invalid shape.")
    elif len(shape) == 1:
        return [0] * shape[0]
    else:
        return [zero_lists(shape[1:]) for i in range(shape[0])]


def set_list_item(li: list[Any], i: tuple[int, ...], v: object) -> None:
    """Set an item in a nested list."""
    # Get to the innermost list
    if len(i) > 1:
        for j in i[:-1]:
            li = li[j]
    # Set item in innermost list
    li[i[-1]] = v


def default_direction_number(form: Expr | BaseForm) -> int:
    """Return the number of the default direction of a derivative of ``form``.

    The direction comes after the free arguments of ``form``. Every Action in
    ``form`` contracts the lowest argument of its right operand, and the derivative
    of that operand carries the direction, so the direction comes after that one too.
    """
    if isinstance(form, BaseForm):
        numbers = [a.number() for a in form.arguments()]
    else:
        numbers = [a.number() for a in extract_arguments(form)]
    for f in unique_pre_traversal(form):
        if isinstance(f, Action):
            _, right = f.ufl_operands
            if isinstance(right, BaseForm):
                numbers.append(right.arguments()[0].number())
    return max(numbers, default=-1) + 1


def _handle_derivative_arguments(
    form: Expr | BaseForm,
    coefficient: Expr | BaseForm | Sequence[Expr],
    argument: Any,
) -> tuple[ExprList, ExprList]:
    """Handle derivative arguments."""
    coefficients: tuple[Any, ...]
    arguments: tuple[Any, ...]
    # Wrap single coefficient in tuple for uniform treatment below
    if isinstance(coefficient, ListTensor):
        coefficients = tuple(coefficient[i] for i in np.ndindex(coefficient.ufl_shape))
    elif isinstance(coefficient, list | tuple):
        coefficients = tuple(coefficient)
    else:
        coefficients = (coefficient,)

    if argument is None:
        # Try to create argument if not provided
        if not all(
            isinstance(c, Coefficient | Cofunction | BaseFormOperator) for c in coefficients
        ):
            raise ValueError(
                "Can only create arguments automatically for non-indexed coefficients."
            )

        # Get existing arguments from form and position the new one
        # with the next argument number
        form_arguments: Sequence[BaseArgument]
        if isinstance(form, BaseForm):
            form_arguments = form.arguments()
        else:
            # To handle derivative(expression), which is at least used
            # in tests. Remove?
            form_arguments = extract_arguments(form)

        number = default_direction_number(form)

        # Don't know what to do with parts, let the user sort it out
        # in that case
        parts = set(arg.part() for arg in form_arguments)
        if len(parts - {None}) != 0:
            raise ValueError("Not expecting parts here, provide your own arguments.")
        part = None

        # Create argument and split it if in a mixed space
        function_spaces = [c.ufl_function_space() for c in coefficients]
        if len(function_spaces) == 1:
            arguments = (Argument(function_spaces[0], number, part),)
        else:
            # Create in mixed space over assumed (for now) same domain
            domains = [fs.ufl_domain() for fs in function_spaces]
            elements = [fs.ufl_element() for fs in function_spaces]
            assert all(fs.ufl_domain() == domains[0] for fs in function_spaces)
            elm = _MixedElement(elements)
            fs = FunctionSpace(domains[0], elm)
            arguments = split(Argument(fs, number, part))
    else:
        # Wrap single argument in tuple for uniform treatment below
        if isinstance(argument, list | tuple):
            arguments = tuple(argument)
        else:
            n = len(coefficients)
            if n == 1 and not isinstance(coefficient, ListTensor):
                arguments = (argument,)
            elif all(c.ufl_shape == () for c in coefficients) and np.prod(argument.ufl_shape) == n:
                arguments = tuple(argument[i] for i in np.ndindex(argument.ufl_shape))
            else:
                arguments = split(argument)

    # Build mapping from coefficient to argument
    m: dict[Any, Any] = {}
    for c, a in zip(coefficients, arguments):
        if c.ufl_shape != a.ufl_shape:
            raise ValueError("Coefficient and argument shapes do not match!")
        if isinstance(c, Coefficient | Cofunction | BaseFormOperator | SpatialCoordinate):
            m[c] = a
        else:
            if not isinstance(c, Indexed):
                raise ValueError(f"Invalid coefficient type for {ufl_err_str(c)}")
            f, i = c.ufl_operands
            if not isinstance(f, Coefficient):
                raise ValueError(f"Expecting an indexed coefficient, not {ufl_err_str(f)}")
            if not (isinstance(i, MultiIndex) and all(isinstance(j, FixedIndex) for j in i)):
                raise ValueError(f"Expecting one or more fixed indices, not {ufl_err_str(i)}")
            # All the indices are fixed, which is checked above.
            component = tuple(int(j) for j in i if isinstance(j, FixedIndex))
            if f not in m:
                m[f] = {}
            m[f][component] = a

    # Merge coefficient derivatives (arguments) based on indices
    for c, p in m.items():
        if isinstance(p, dict):
            a = zero_lists(c.ufl_shape)
            for i, g in p.items():
                set_list_item(a, i, g)
            m[c] = as_tensor(a)

    # Wrap and return generic tuples
    items = sorted(m.items(), key=lambda x: x[0].count())
    return ExprList(*[item[0] for item in items]), ExprList(*[item[1] for item in items])


@overload
def derivative(
    form: Form,
    coefficient: Expr | BaseForm | Sequence[Expr],
    argument: Expr | BaseForm | Sequence[Expr] | None = None,
    coefficient_derivatives: Mapping[Any, Expr | complex] | None = None,
) -> Form: ...


@overload
def derivative(
    form: BaseFormOperator,
    coefficient: Expr | BaseForm | Sequence[Expr],
    argument: Expr | BaseForm | Sequence[Expr] | None = None,
    coefficient_derivatives: Mapping[Any, Expr | complex] | None = None,
) -> BaseFormOperator: ...


@overload
def derivative(
    form: BaseForm,
    coefficient: Expr | BaseForm | Sequence[Expr],
    argument: Expr | BaseForm | Sequence[Expr] | None = None,
    coefficient_derivatives: Mapping[Any, Expr | complex] | None = None,
) -> BaseForm: ...


@overload
def derivative(
    form: Expr | BaseForm,
    coefficient: Expr | BaseForm | Sequence[Expr],
    argument: Expr | BaseForm | Sequence[Expr] | None = None,
    coefficient_derivatives: Mapping[Any, Expr | complex] | None = None,
) -> Expr | BaseForm: ...


def derivative(
    form: Expr | BaseForm,
    coefficient: Expr | BaseForm | Sequence[Expr],
    argument: Expr | BaseForm | Sequence[Expr] | None = None,
    coefficient_derivatives: Mapping[Any, Expr | complex] | None = None,
) -> Expr | BaseForm:
    """Compute the Gateaux derivative of *form* w.r.t. *coefficient* in direction of *argument*.

    If the argument is omitted, a new ``Argument`` is created
    in the same space as the coefficient, with argument number
    one higher than the highest one in the form.

    The resulting form has one additional ``Argument``
    in the same finite element space as the coefficient.

    A tuple of ``Coefficient`` s may be provided in place of
    a single ``Coefficient``, in which case the new ``Argument``
    argument is based on a ``MixedElement`` created from this tuple.

    An indexed ``Coefficient`` from a mixed space may be provided,
    in which case the argument should be in the corresponding
    subspace of the coefficient space.

    If provided, *coefficient_derivatives* should be a mapping from
    ``Coefficient`` instances to their derivatives w.r.t. *coefficient*.
    """
    if isinstance(form, FormSum):
        # Distribute derivative over FormSum components
        return FormSum(
            *[
                (derivative(component, coefficient, argument, coefficient_derivatives), w)
                for component, w in zip(form.components(), form.weights())
            ]
        )
    elif isinstance(form, Action):
        # Eagerly simplify spatial derivatives when Action results in a scalar.
        if not len(form.arguments()) and isinstance(coefficient, SpatialCoordinate):
            return ZeroBaseForm(())

    arguments: ExprList | tuple[BaseArgument, ...]
    coefficients, arguments = _handle_derivative_arguments(form, coefficient, argument)
    if coefficient_derivatives is None:
        cd_mapping = ExprMapping()
    else:
        cd = []
        for k in sorted_expr(coefficient_derivatives.keys()):
            cd += [as_ufl(k), as_ufl(coefficient_derivatives[k])]
        cd_mapping = ExprMapping(*cd)

    # Got a form? Apply derivatives to the integrands in turn.
    if isinstance(form, Form):
        integrals = []
        for itg in form.integrals():
            fd: Expr
            if isinstance(coefficient, SpatialCoordinate):
                fd = CoordinateDerivative(itg.integrand(), coefficients, arguments, cd_mapping)
            elif isinstance(coefficient, BaseForm) and not isinstance(
                coefficient, BaseFormOperator | Cofunction
            ):
                # A Form can depend on a Cofunction in the dual slot of an operator.
                # Make the `ZeroBaseForm` arguments
                arguments = form.arguments() + coefficient.arguments()
                return ZeroBaseForm(arguments)
            else:
                fd = CoefficientDerivative(itg.integrand(), coefficients, arguments, cd_mapping)
            integrals.append(itg.reconstruct(fd))
        return Form(integrals)

    elif isinstance(form, BaseFormOperator):
        if not isinstance(coefficient, SpatialCoordinate):
            return BaseFormOperatorDerivative(form, coefficients, arguments, cd_mapping)
        else:
            return BaseFormOperatorCoordinateDerivative(form, coefficients, arguments, cd_mapping)

    elif isinstance(form, BaseForm):
        if not isinstance(coefficient, SpatialCoordinate):
            return BaseFormDerivative(form, coefficients, arguments, cd_mapping)
        else:
            return BaseFormCoordinateDerivative(form, coefficients, arguments, cd_mapping)

    elif isinstance(form, Expr):
        # What we got was in fact an integrand
        if not isinstance(coefficient, SpatialCoordinate):
            return CoefficientDerivative(form, coefficients, arguments, cd_mapping)
        else:
            return CoordinateDerivative(form, coefficients, arguments, cd_mapping)

    raise ValueError(f"Invalid argument type {type(form)}.")


def sensitivity_rhs(a: Form, u: Coefficient, L: Form, v: Variable) -> Form:
    r"""Compute the right hand side for a sensitivity calculation system.

    The derivation behind this computation is as follows.
    Assume *a*, *L* to be bilinear and linear forms
    corresponding to the assembled linear system

    .. math::

        Ax = b.

    Where *x* is the vector of the discrete function corresponding to *u*.
    Let *v* be some scalar variable this equation depends on.
    Then we can write

    .. math::
        0 = \\frac{d}{dv}(Ax-b) = \\frac{dA}{dv} x + A \\frac{dx}{dv} -
        \\frac{db}{dv},

        A \\frac{dx}{dv} = \\frac{db}{dv} - \\frac{dA}{dv} x,

    and solve this system for :math:`\\frac{dx}{dv}`, using the same bilinear
    form *a* and matrix *A* from the original system.
    Assume the forms are written
    ::

        v = variable(v_expression)
        L = IL(v) * dx
        a = Ia(v) * dx

    where ``IL`` and ``Ia`` are integrand expressions.
    Define a ``Coefficient u`` representing the solution
    to the equations. Then we can compute :math:`\\frac{db}{dv}`
    and :math:`\\frac{dA}{dv}` from the forms
    ::

        da = diff(a, v)
        dL = diff(L, v)

    and the action of ``da`` on ``u`` by
    ::

        dau = action(da, u)

    In total, we can build the right hand side of the system
    to compute :math:`\\frac{du}{dv}` with the single line
    ::

        dL = diff(L, v) - action(diff(a, v), u)

    or, using this function,
    ::

        dL = sensitivity_rhs(a, u, L, v)
    """
    if not (
        isinstance(a, Form)
        and isinstance(u, Coefficient)
        and isinstance(L, Form)
        and isinstance(v, Variable)
    ):
        raise ValueError(
            "Expecting (a, u, L, v), (bilinear form, function, linear form and scalar variable)."
        )
    if not is_true_ufl_scalar(v):
        raise ValueError("Expecting scalar variable.")
    from ufl.operators import diff

    return diff(L, v) - action(diff(a, v), u)
