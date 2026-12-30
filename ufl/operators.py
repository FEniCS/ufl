"""Operators.

This module extends the form language with free function operators,
which are either already available as member functions on UFL objects
or defined as compound operators involving basic operations on the UFL
objects.
"""
# Copyright (C) 2008-2016 Martin Sandve Alnæs and Anders Logg
#
# This file is part of UFL (https://www.fenicsproject.org)
#
# SPDX-License-Identifier:    LGPL-3.0-or-later
#
# Modified by Kristian B. Oelgaard, 2011
# Modified by Massimiliano Leoni, 2016.

import operator
import warnings
from collections.abc import Callable, Iterable
from typing import TypeAlias, overload

import numpy as np

from ufl import sobolevspace
from ufl.algebra import Conj, Imag, Real
from ufl.averaging import CellAvg, FacetAvg
from ufl.checks import is_cellwise_constant
from ufl.coefficient import Coefficient
from ufl.conditional import (
    EQ,
    NE,
    AndCondition,
    Conditional,
    MaxValue,
    MinValue,
    NotCondition,
    OrCondition,
)
from ufl.constantvalue import ComplexValue, RealValue, Zero, as_ufl, zero
from ufl.core.expr import Expr
from ufl.core.multiindex import IndexBase
from ufl.core.terminal import FormArgument
from ufl.differentiation import Curl, Div, Grad, NablaDiv, NablaGrad, VariableDerivative
from ufl.domain import extract_domains, extract_unique_domain, find_geometric_dimension
from ufl.form import Form
from ufl.functionspace import FunctionSpace
from ufl.geometry import FacetNormal, SpatialCoordinate
from ufl.mathfunctions import (
    Acos,
    Asin,
    Atan,
    Atan2,
    BesselI,
    BesselJ,
    BesselK,
    BesselY,
    Cos,
    Cosh,
    Erf,
    Exp,
    Ln,
    Sin,
    Sinh,
    Sqrt,
    Tan,
    Tanh,
)
from ufl.tensoralgebra import (
    Cofactor,
    Cross,
    Determinant,
    Deviatoric,
    Dot,
    Inner,
    Inverse,
    Outer,
    Perp,
    Skew,
    Sym,
    Trace,
    Transposed,
)
from ufl.tensors import as_matrix, as_tensor, as_vector
from ufl.variable import Variable

# A list of expressions, nested as deeply as the rank of a tensor
_NestedExprList: TypeAlias = "list[Expr] | list[_NestedExprList]"

# --- Basic operators ---


def rank(f: Expr | complex) -> int:
    """The rank of f."""
    f = as_ufl(f)
    return len(f.ufl_shape)


def shape(f: Expr | complex) -> tuple[int, ...]:
    """The shape of f."""
    f = as_ufl(f)
    return f.ufl_shape


# --- Complex operators ---


def conj(f: Expr | complex) -> Expr:
    """The complex conjugate of f."""
    f = as_ufl(f)
    return Conj(f)


# Alias because both conj and conjugate are in numpy and we wish to be
# consistent.
conjugate = conj


def real(f: Expr | complex) -> Expr:
    """The real part of f."""
    f = as_ufl(f)
    return Real(f)


def imag(f: Expr | complex) -> Expr:
    """The imaginary part of f."""
    f = as_ufl(f)
    return Imag(f)


# --- Elementwise tensor operators ---


def elem_op_items(
    op_ind: Callable[..., Expr], indices: Iterable[int], *args: Expr
) -> _NestedExprList:
    """Elem op items."""
    sh = args[0].ufl_shape
    indices = tuple(indices)
    n = sh[len(indices)]

    def extind(ii: int) -> tuple[int, ...]:
        return indices + (ii,)

    if len(sh) == len(indices) + 1:
        return [op_ind(extind(i), *args) for i in range(n)]
    else:
        return [elem_op_items(op_ind, extind(i), *args) for i in range(n)]


def elem_op(op: Callable[..., Expr], *args: Expr | complex) -> Expr:
    """Apply element-wise operations.

    Take the element-wise application of operator op on scalar values
    from one or more tensor arguments.
    """
    ufl_args = [as_ufl(arg) for arg in args]
    sh = ufl_args[0].ufl_shape
    if not all(sh == x.ufl_shape for x in ufl_args):
        raise ValueError("Cannot take element-wise operation with different shapes.")

    if sh == ():
        return op(*ufl_args)

    def op_ind(ind: tuple[int, ...], *args: Expr) -> Expr:
        return op(*[x[ind] for x in args])

    return as_tensor(elem_op_items(op_ind, (), *ufl_args))


def elem_mult(A: Expr | complex, B: Expr | complex) -> Expr:
    """Take the elementwise multiplication of tensors A and B with the same shape."""
    return elem_op(operator.mul, A, B)


def elem_div(A: Expr | complex, B: Expr | complex) -> Expr:
    """Take the elementwise division of tensors A and B with the same shape."""
    return elem_op(operator.truediv, A, B)


def elem_pow(A: Expr | complex, B: Expr | complex) -> Expr:
    """Take the elementwise power of tensors A and B with the same shape."""
    return elem_op(operator.pow, A, B)


# --- Tensor operators ---


def transpose(A: Expr | complex) -> Expr:
    """Take the transposed of tensor A."""
    A = as_ufl(A)
    if A.ufl_shape == ():
        return A
    return Transposed(A)


@overload
def outer(a: Expr, /) -> Expr: ...


@overload
def outer(a: complex, /) -> complex: ...


@overload
def outer(a: Expr | complex, b: Expr | complex, /, *operands: Expr | complex) -> Expr: ...


def outer(*operands: Expr | complex) -> Expr | complex:
    """Take the outer product of two or more operands.

    The complex conjugate of the first argument is taken.
    """
    n = len(operands)
    if n == 1:
        return operands[0]
    elif n == 2:
        a, b = operands
    else:
        a = outer(*operands[:-1])
        b = operands[-1]
    a = as_ufl(a)
    b = as_ufl(b)
    if a.ufl_shape == () and b.ufl_shape == ():
        return Conj(a) * b
    return Outer(a, b)


def inner(a: Expr | complex, b: Expr | complex) -> Expr:
    """Take the inner product of a and b.

    The complex conjugate of the second argument is taken.
    """
    a = as_ufl(a)
    b = as_ufl(b)
    if a.ufl_shape == () and b.ufl_shape == ():
        return a * Conj(b)
    return Inner(a, b)


def dot(a: Expr | complex, b: Expr | complex) -> Expr:
    """Take the dot product of a and b.

    This won't take the complex conjugate of the second argument.
    """
    a = as_ufl(a)
    b = as_ufl(b)
    if a.ufl_shape == () and b.ufl_shape == ():
        return a * b
    return Dot(a, b)


def perp(v: Expr | complex) -> Expr:
    """Take the perp of v.

    I.e. :math:`(-v_1, +v_0)`.
    """
    v = as_ufl(v)
    if v.ufl_shape != (2,):
        raise ValueError("Expecting a 2D vector expression.")
    return Perp(v)


def cross(a: Expr | complex, b: Expr | complex) -> Expr:
    """Take the cross product of a and b."""
    a = as_ufl(a)
    b = as_ufl(b)
    return Cross(a, b)


def det(A: Expr | complex) -> Expr:
    """Take the determinant of A."""
    A = as_ufl(A)
    if A.ufl_shape == ():
        return A
    return Determinant(A)


def inv(A: Expr | complex) -> Expr:
    """Take the inverse of A."""
    A = as_ufl(A)
    if A.ufl_shape == ():
        return 1 / A
    return Inverse(A)


def cofac(A: Expr | complex) -> Expr:
    """Take the cofactor of A."""
    A = as_ufl(A)
    return Cofactor(A)


def tr(A: Expr | complex) -> Expr:
    """Take the trace of A."""
    A = as_ufl(A)
    return Trace(A)


def diag(A: Expr) -> Expr:
    """Diagonal rank-2 tensor.

    Take the diagonal part of rank 2 tensor A or make a diagonal rank 2
    tensor from a rank 1 tensor.

    Always returns a rank 2 tensor. See also diag_vector.
    """
    # TODO: Make a compound type or two for this operator

    # Get and check dimensions
    r = len(A.ufl_shape)
    if r == 1:
        (n,) = A.ufl_shape
    elif r == 2:
        m, n = A.ufl_shape
        if m != n:
            raise ValueError("Can only take diagonal of square tensors.")
    else:
        raise ValueError("Expecting rank 1 or 2 tensor.")

    # Build matrix row by row
    rows = []
    for i in range(n):
        row: list[Expr | int] = [0] * n
        row[i] = A[i] if r == 1 else A[i, i]
        rows.append(row)
    return as_matrix(rows)


def diag_vector(A: Expr) -> Expr:
    """Take the diagonal part of rank 2 tensor A and return as a vector.

    See also diag.
    """
    # TODO: Make a compound type for this operator

    # Get and check dimensions
    if len(A.ufl_shape) != 2:
        raise ValueError("Expecting rank 2 tensor.")
    m, n = A.ufl_shape
    if m != n:
        raise ValueError("Can only take diagonal of square tensors.")

    # Return diagonal vector
    return as_vector([A[i, i] for i in range(n)])


def dev(A: Expr | complex) -> Expr:
    """Take the deviatoric part of A."""
    A = as_ufl(A)
    return Deviatoric(A)


def skew(A: Expr | complex) -> Expr:
    """Take the skew symmetric part of A."""
    A = as_ufl(A)
    return Skew(A)


def sym(A: Expr) -> Expr:
    """Take the symmetric part of A."""
    A = as_ufl(A)
    return Sym(A)


# --- Differential operators


def Dx(f: Expr | complex, *i: int | IndexBase | tuple[int | IndexBase, ...]) -> Expr:
    """Take the partial derivative of f with respect to spatial variable number i.

    Equivalent to ``f.dx(*i)``.

    """
    f = as_ufl(f)
    return f.dx(*i)


def Dn(f: Expr | complex) -> Expr:
    """Take the directional derivative of f in the facet normal direction.

    The facet normal is Dn(f) := dot(grad(f), n).
    """
    f = as_ufl(f)
    if is_cellwise_constant(f):
        return Zero(f.ufl_shape, f.ufl_free_indices, f.ufl_index_dimensions)
    return dot(grad(f), FacetNormal(extract_unique_domain(f)))


@overload
def diff(f: Form, v: Variable | Coefficient | SpatialCoordinate) -> Form: ...


@overload
def diff(f: Expr | complex, v: Variable | Coefficient | SpatialCoordinate) -> Expr: ...


def diff(f: Form | Expr | complex, v: Variable | Coefficient | SpatialCoordinate) -> Form | Expr:
    """Take the derivative of f with respect to the variable v.

    If f is a form, diff is applied to each integrand.
    """
    # Apply to integrands
    if isinstance(f, Form):
        from ufl.algorithms.map_integrands import map_integrands

        return map_integrands(lambda e: diff(e, v), f)

    # Apply to expression
    f = as_ufl(f)
    if isinstance(v, SpatialCoordinate):
        return grad(f)
    elif isinstance(v, Variable | Coefficient):
        return VariableDerivative(f, v)
    else:
        raise ValueError("Expecting a Variable or SpatialCoordinate in diff.")


def grad(f: Expr | complex) -> Expr:
    """Take the gradient of f.

    This operator follows the grad convention where

    .. code-block:: python

      grad(s)[i] = s.dx(i)
      grad(v)[i, j] = v[i].dx(j)
      grad(T)[:, i] = T[:].dx(i)

    for scalar expressions s, vector expressions v,
    and arbitrary rank tensor expressions T.

    See also: :py:func:`nabla_grad`

    """
    f = as_ufl(f)
    return Grad(f)


def div(f: Expr | complex) -> Expr:
    """Take the divergence of f.

    This operator follows the div convention where

    .. code-block::

      div(v) = v[i].dx(i)
      div(T)[:] = T[:,i].dx(i)

    for vector expressions v, and
    arbitrary rank tensor expressions T.

    See also: :py:func:`nabla_div`
    """
    f = as_ufl(f)
    return Div(f)


def nabla_grad(f: Expr | complex) -> Expr:
    """Take the gradient of f.

    This operator follows the grad convention where

    .. code-block::

      nabla_grad(s)[i] = s.dx(i)
      nabla_grad(v)[i,j] = v[j].dx(i)
      nabla_grad(T)[i,:] = T[:].dx(i)

    for scalar expressions s, vector expressions v,
    and arbitrary rank tensor expressions T.

    See also: :py:func:`grad`
    """
    f = as_ufl(f)
    return NablaGrad(f)


def nabla_div(f: Expr | complex) -> Expr:
    """Take the divergence of f.

    This operator follows the div convention where

    .. code-block::

      nabla_div(v) = v[i].dx(i)
      nabla_div(T)[:] = T[i,:].dx(i)

    for vector expressions v, and
    arbitrary rank tensor expressions T.

    See also: :py:func:`div`
    """
    f = as_ufl(f)
    return NablaDiv(f)


def curl(f: Expr | complex) -> Expr:
    """Take the curl of f."""
    f = as_ufl(f)
    return Curl(f)


rot = curl


# --- DG operators ---


def jump(v: Expr | complex, n: Expr | None = None) -> Expr:
    """Take the jump of v across a facet."""
    v = as_ufl(v)
    is_constant = len(extract_domains(v)) > 0
    if is_constant:
        if n is None:
            return v("+") - v("-")
        r = len(v.ufl_shape)
        if r == 0:
            return v("+") * n("+") + v("-") * n("-")
        else:
            return dot(v("+"), n("+")) + dot(v("-"), n("-"))
    else:
        warnings.warn(
            "Returning zero from jump of expression without a domain. "
            "This may be erroneous if a dolfin.Expression is involved."
        )
        # FIXME: Is this right? If v has no domain, it doesn't depend
        # on anything spatially variable or any form arguments, and
        # thus the jump is zero. In other words, I'm assuming that "v
        # has no geometric domains" is equivalent with "v is a spatial
        # constant".  Update: This is NOT true for
        # jump(Expression("x[0]")) from dolfin.
        return Zero(v.ufl_shape, v.ufl_free_indices, v.ufl_index_dimensions)


def avg(v: Expr | complex) -> Expr:
    """Take the average of v across a facet."""
    v = as_ufl(v)
    return 0.5 * (v("+") + v("-"))


def cell_avg(f: Expr) -> Expr:
    """Take the average of v over a cell."""
    return CellAvg(f)


def facet_avg(f: Expr) -> Expr:
    """Take the average of v over a facet."""
    return FacetAvg(f)


# --- Other operators ---


def variable(e: Expr | complex) -> Variable:
    """Define a variable representing the given expression.

    See also diff().
    """
    e = as_ufl(e)
    return Variable(e)


# --- Conditional expressions ---


def conditional(condition: Expr, true_value: Expr | complex, false_value: Expr | complex) -> Expr:
    """A conditional expression.

    This takes the value of true_value
    when condition evaluates to true and false_value otherwise.
    """
    return Conditional(condition, true_value, false_value)


def eq(left: Expr | complex, right: Expr | complex) -> Expr:
    """A boolean expression (left == right) for use with conditional."""
    return EQ(left, right)


def ne(left: Expr | complex, right: Expr | complex) -> Expr:
    """A boolean expression (left != right) for use with conditional."""
    return NE(left, right)


def le(left: Expr | complex, right: Expr | complex) -> Expr:
    """A boolean expression (left <= right) for use with conditional."""
    return as_ufl(left) <= as_ufl(right)


def ge(left: Expr | complex, right: Expr | complex) -> Expr:
    """A boolean expression (left >= right) for use with conditional."""
    return as_ufl(left) >= as_ufl(right)


def lt(left: Expr | complex, right: Expr | complex) -> Expr:
    """A boolean expression (left < right) for use with conditional."""
    return as_ufl(left) < as_ufl(right)


def gt(left: Expr | complex, right: Expr | complex) -> Expr:
    """A boolean expression (left > right) for use with conditional."""
    return as_ufl(left) > as_ufl(right)


def And(left: Expr, right: Expr) -> Expr:
    """A boolean expression (left and right) for use with conditional."""
    return AndCondition(left, right)


def Or(left: Expr, right: Expr) -> Expr:
    """A boolean expression (left or right) for use with conditional."""
    return OrCondition(left, right)


def Not(condition: Expr) -> Expr:
    """A boolean expression (not condition) for use with conditional."""
    return NotCondition(condition)


def sign(x: Expr | complex) -> Expr:
    """Return the sign of x.

    This returns +1 if x is positive, -1 if x is negative, and 0 if x is 0.
    """
    # TODO: Add a Sign type for this?
    return conditional(eq(x, 0), 0, conditional(lt(x, 0), -1, +1))


def max_value(x: Expr | complex, y: Expr | complex) -> Expr:
    """Take the maximum of x and y."""
    x = as_ufl(x)
    y = as_ufl(y)
    return MaxValue(x, y)


def min_value(x: Expr | complex, y: Expr | complex) -> Expr:
    """Take the minimum of x and y."""
    x = as_ufl(x)
    y = as_ufl(y)
    return MinValue(x, y)


# --- Math functions ---


def _mathfunction(f: Expr | complex, cls: Callable[[Expr], Expr]) -> Expr | float | complex:
    """Apply a math function, giving a Python number only for a Python number."""
    r = cls(as_ufl(f))
    if isinstance(f, Expr):
        return r
    if isinstance(r, RealValue | Zero | int | float):
        return float(r)
    if isinstance(r, ComplexValue | complex):
        return complex(r)
    return r


@overload
def sqrt(f: Expr) -> Expr: ...


@overload
def sqrt(f: complex) -> float | complex: ...


def sqrt(f: Expr | complex) -> Expr | float | complex:
    """Take the square root of f."""
    return _mathfunction(f, Sqrt)


@overload
def exp(f: Expr) -> Expr: ...


@overload
def exp(f: complex) -> float | complex: ...


def exp(f: Expr | complex) -> Expr | float | complex:
    """Take the exponential of f."""
    return _mathfunction(f, Exp)


@overload
def ln(f: Expr) -> Expr: ...


@overload
def ln(f: complex) -> float | complex: ...


def ln(f: Expr | complex) -> Expr | float | complex:
    """Take the natural logarithm of f."""
    return _mathfunction(f, Ln)


@overload
def cos(f: Expr) -> Expr: ...


@overload
def cos(f: complex) -> float | complex: ...


def cos(f: Expr | complex) -> Expr | float | complex:
    """Take the cosine of f."""
    return _mathfunction(f, Cos)


@overload
def sin(f: Expr) -> Expr: ...


@overload
def sin(f: complex) -> float | complex: ...


def sin(f: Expr | complex) -> Expr | float | complex:
    """Take the sine of f."""
    return _mathfunction(f, Sin)


@overload
def tan(f: Expr) -> Expr: ...


@overload
def tan(f: complex) -> float | complex: ...


def tan(f: Expr | complex) -> Expr | float | complex:
    """Take the tangent of f."""
    return _mathfunction(f, Tan)


@overload
def cosh(f: Expr) -> Expr: ...


@overload
def cosh(f: complex) -> float | complex: ...


def cosh(f: Expr | complex) -> Expr | float | complex:
    """Take the hyperbolic cosine of f."""
    return _mathfunction(f, Cosh)


@overload
def sinh(f: Expr) -> Expr: ...


@overload
def sinh(f: complex) -> float | complex: ...


def sinh(f: Expr | complex) -> Expr | float | complex:
    """Take the hyperbolic sine of f."""
    return _mathfunction(f, Sinh)


@overload
def tanh(f: Expr) -> Expr: ...


@overload
def tanh(f: complex) -> float | complex: ...


def tanh(f: Expr | complex) -> Expr | float | complex:
    """Take the hyperbolic tangent of f."""
    return _mathfunction(f, Tanh)


@overload
def acos(f: Expr) -> Expr: ...


@overload
def acos(f: complex) -> float | complex: ...


def acos(f: Expr | complex) -> Expr | float | complex:
    """Take the inverse cosine of f."""
    return _mathfunction(f, Acos)


@overload
def asin(f: Expr) -> Expr: ...


@overload
def asin(f: complex) -> float | complex: ...


def asin(f: Expr | complex) -> Expr | float | complex:
    """Take the inverse sine of f."""
    return _mathfunction(f, Asin)


@overload
def atan(f: Expr) -> Expr: ...


@overload
def atan(f: complex) -> float | complex: ...


def atan(f: Expr | complex) -> Expr | float | complex:
    """Take the inverse tangent of f."""
    return _mathfunction(f, Atan)


@overload
def atan2(f1: Expr, f2: Expr | float) -> Expr: ...


@overload
def atan2(f1: float, f2: Expr) -> Expr: ...


@overload
def atan2(f1: float, f2: float) -> float: ...


def atan2(f1: Expr | complex, f2: Expr | complex) -> Expr | float | complex:
    """Take the inverse tangent with two the arguments f1 and f2."""
    u1 = as_ufl(f1)
    u2 = as_ufl(f2)
    if isinstance(u1, ComplexValue | complex) or isinstance(u2, ComplexValue | complex):
        raise TypeError("atan2 is incompatible with complex numbers.")
    r = Atan2(u1, u2)
    if isinstance(f1, Expr) or isinstance(f2, Expr):
        return r
    if isinstance(r, RealValue | Zero | int | float):
        return float(r)
    if isinstance(r, ComplexValue | complex):
        return complex(r)
    return r


@overload
def erf(f: Expr) -> Expr: ...


@overload
def erf(f: complex) -> float | complex: ...


def erf(f: Expr | complex) -> Expr | float | complex:
    """Take the error function of f."""
    return _mathfunction(f, Erf)


def bessel_J(nu: Expr | float, f: Expr | complex) -> Expr:
    """Cylindrical Bessel function of the first kind.

    The order ``nu`` must be a real number: a Python number or a real UFL literal.
    """
    nu = as_ufl(nu)
    f = as_ufl(f)
    return BesselJ(nu, f)


def bessel_Y(nu: Expr | float, f: Expr | complex) -> Expr:
    """Cylindrical Bessel function of the second kind.

    The order ``nu`` must be a real number: a Python number or a real UFL literal.
    """
    nu = as_ufl(nu)
    f = as_ufl(f)
    return BesselY(nu, f)


def bessel_I(nu: Expr | float, f: Expr | complex) -> Expr:
    """Regular modified cylindrical Bessel function.

    The order ``nu`` must be a real number: a Python number or a real UFL literal.
    """
    nu = as_ufl(nu)
    f = as_ufl(f)
    return BesselI(nu, f)


def bessel_K(nu: Expr | float, f: Expr | complex) -> Expr:
    """Irregular modified cylindrical Bessel function.

    The order ``nu`` must be a real number: a Python number or a real UFL literal.
    """
    nu = as_ufl(nu)
    f = as_ufl(f)
    return BesselK(nu, f)


# --- Special function for exterior_derivative


def _smallest_sub_space(f: Expr) -> FunctionSpace:
    """Return the smallest sub space of a function space that holds ``f``.

    ``f`` consists of consecutive components of a function ``w`` in ``V = V_1 x ... x V_n``.
    The factors are the spaces ``V_i`` of the sub-elements, their own factors, and ``V`` itself.
    """
    from ufl.algorithms.analysis import extract_component_element_and_domain, extract_type

    (w,) = extract_type(f, FormArgument)
    f_components = [f[i] for i in np.ndindex(f.ufl_shape)]
    w_components = [w[i] for i in np.ndindex(w.ufl_shape)]
    begin, size = w_components.index(f_components[0]), len(f_components)
    if w_components[begin : begin + size] != f_components:
        raise ValueError(f"Expecting consecutive components of {w}, not {f}.")

    V = w.ufl_function_space()
    element, domain = extract_component_element_and_domain(
        V.ufl_element(), V.ufl_domain(), begin, size
    )
    return FunctionSpace(domain, element)


def _sobolev_space(f: Expr) -> sobolevspace.SobolevSpace:
    """Return the Sobolev space of ``f``, which tells the kind of differential form ``f`` is."""
    components = [f[i] for i in np.ndindex(f.ufl_shape)]

    # 0-forms (H1, H2) and n-forms (L2) are scalar: each component of f is a form of its own
    spaces = {_smallest_sub_space(c).ufl_element().sobolev_space for c in components}
    if spaces == {sobolevspace.L2} or spaces <= {sobolevspace.H1, sobolevspace.H2}:
        return spaces.pop()

    # All other forms are vector-valued: f has to be a whole factor holding forms of one kind.
    # The last axis is that of the form, so a tensor-valued f holds one form in each row.
    V = _smallest_sub_space(f)
    if V.value_size != len(components):
        raise ValueError(f"Expecting all components of a function in {V}.")
    if len(spaces) > 1 or V.value_shape[-1:] != (find_geometric_dimension(f),):
        raise ValueError(f"Expecting differential forms of one kind, not {f}.")
    return V.ufl_element().sobolev_space


def exterior_derivative(f: Expr) -> Expr:
    """Take the exterior derivative of f.

    The exterior derivative uses the element Sobolev space to
    determine whether zero, grad, curl or div should be used.

    Note that this uses the grad and div operators,
    as opposed to nabla_grad and nabla_div.

    The exterior derivative on L2 is a Zero, which has no domain.
    An integral of this result must use a measure that has a domain,
    such as dx(mesh), or it must be added to other terms before integration.
    """
    try:
        space = _sobolev_space(f)
    except ValueError as e:
        raise ValueError(f"Unable to determine element from {f}") from e

    gdim = find_geometric_dimension(f)

    if space == sobolevspace.L2:
        return zero(f.ufl_shape)
    elif space == sobolevspace.H1 or space == sobolevspace.H2:
        if gdim == 1:
            return grad(f)[0]  # Special-case 1D vectors as scalars
        return grad(f)
    elif (
        space == sobolevspace.HCurl
        or space == sobolevspace.HGradCurl
        or space == sobolevspace.H1Curl
    ):
        return curl(f)
    elif space == sobolevspace.HDiv or space == sobolevspace.H1Div:
        return div(f)
    else:
        raise ValueError(f"Unable to determine exterior_derivative for Sobolev space {space}")
