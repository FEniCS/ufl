__authors__ = "Martin Sandve Alnæs"
__date__ = "2009-02-13 -- 2009-02-13"

import math
import sys

import numpy as np
import pytest
from utils import LagrangeElement

from ufl import (
    Argument,
    Coefficient,
    Constant,
    FunctionSpace,
    Identity,
    Mesh,
    PermutationSymbol,
    SpatialCoordinate,
    as_matrix,
    as_vector,
    atan2,
    conditional,
    cos,
    cross,
    det,
    dev,
    dot,
    eq,
    erf,
    exp,
    grad,
    i,
    indices,
    inner,
    j,
    ln,
    ne,
    outer,
    sin,
    skew,
    sqrt,
    sym,
    tan,
    tetrahedron,
    tr,
    triangle,
)
from ufl.constantvalue import ConstantValue, as_ufl
from ufl.core.expr import Expr
from ufl.differentiation import Grad
from ufl.mathfunctions import Erf
from ufl.utils.stacks import StackDict


class CustomConstant(ConstantValue):
    def __init__(self, value):
        super().__init__()
        self._value = value

    @property
    def ufl_shape(self):
        return ()

    def evaluate(self, x, mapping, component, index_values):
        return self._value

    def __repr__(self):
        return f"CustomConstant({self._value})"


def testScalars():
    s = as_ufl(123)
    e = s((5, 7))
    v = 123
    assert e == v


def testZero():
    s = as_ufl(0)
    e = s((5, 7))
    v = 0
    assert e == v


def testIdentity():
    cell = triangle
    ident = Identity(cell.topological_dimension)

    s = 123 * ident[0, 0]
    e = s((5, 7))
    v = 123
    assert e == v

    s = 123 * ident[1, 0]
    e = s((5, 7))
    v = 0
    assert e == v


def testCoords():
    cell = triangle
    domain = Mesh(LagrangeElement(cell, 1, (2,)))
    x = SpatialCoordinate(domain)
    s = x[0] + x[1]
    e = s((5, 7))
    v = 5 + 7
    assert e == pytest.approx(v)


def testFunction1():
    cell = triangle
    element = LagrangeElement(cell, 1)
    domain = Mesh(LagrangeElement(cell, 1, (2,)))
    space = FunctionSpace(domain, element)
    f = Coefficient(space)
    s = 3 * f
    e = s((5, 7), {f: 123})
    v = 3 * 123
    assert e == pytest.approx(v)


def testFunction2():
    cell = triangle
    element = LagrangeElement(cell, 1)
    domain = Mesh(LagrangeElement(cell, 1, (2,)))
    space = FunctionSpace(domain, element)
    f = Coefficient(space)

    def g(x):
        return x[0]

    s = 3 * f
    e = s((5, 7), {f: g})
    v = 3 * 5
    assert e == v


def testArgument2():
    cell = triangle
    element = LagrangeElement(cell, 1)
    domain = Mesh(LagrangeElement(cell, 1, (2,)))
    space = FunctionSpace(domain, element)
    f = Argument(space, 2)

    def g(x):
        return x[0]

    s = 3 * f
    e = s((5, 7), {f: g})
    v = 3 * 5
    assert e == v


def testAlgebra():
    cell = triangle
    domain = Mesh(LagrangeElement(cell, 1, (2,)))
    x = SpatialCoordinate(domain)
    s = 3 * (x[0] + x[1]) - 7 + x[0] ** (x[1] / 2)
    e = s((5, 7))
    v = 3 * (5.0 + 7.0) - 7 + 5.0 ** (7.0 / 2)
    assert e == v


def testConstant():
    """Test that constant division doesn't discard the complex type in the case the value is
    a numpy complex type, not a native python complex type.
    """
    _a = np.complex128(1 + 1j)
    _b = np.complex128(-3 + 2j)
    a = CustomConstant(_a)
    b = CustomConstant(_b)
    expr = a / b
    e = expr(())

    expected = complex(_a) / complex(_b)
    assert e == pytest.approx(expected)


def testIndexSum():
    cell = triangle
    domain = Mesh(LagrangeElement(cell, 1, (2,)))
    x = SpatialCoordinate(domain)
    (i,) = indices(1)
    s = x[i] * x[i]
    e = s((5, 7))
    v = 5**2 + 7**2
    assert e == pytest.approx(v)


def testIndexSum2():
    cell = triangle
    domain = Mesh(LagrangeElement(cell, 1, (2,)))
    x = SpatialCoordinate(domain)
    ident = Identity(cell.topological_dimension)
    i, j = indices(2)
    s = (x[i] * x[j]) * ident[i, j]
    e = s((5, 7))
    # v = sum_i sum_j x_i x_j delta_ij = x_0 x_0 + x_1 x_1
    v = 5**2 + 7**2
    assert e == pytest.approx(v)


def testMathFunctions():
    domain = Mesh(LagrangeElement(triangle, 1, (2,)))
    x = SpatialCoordinate(domain)[0]

    s = sin(x)
    e = s((5, 7))
    v = math.sin(5)
    assert e == v

    s = cos(x)
    e = s((5, 7))
    v = math.cos(5)
    assert e == pytest.approx(v)

    s = tan(x)
    e = s((5, 7))
    v = math.tan(5)
    assert e == pytest.approx(v)

    s = ln(x)
    e = s((5, 7))
    v = math.log(5)
    assert e == pytest.approx(v)

    s = exp(x)
    e = s((5, 7))
    v = math.exp(5)
    assert e == pytest.approx(v)

    s = sqrt(x)
    e = s((5, 7))
    v = math.sqrt(5)
    assert e == pytest.approx(v)


def test_math_functions_keep_ufl_type():
    """A UFL argument gives a UFL expression, a Python number gives a Python number."""
    for function in (sin, cos, tan, ln, exp, sqrt):
        assert isinstance(function(as_ufl(0.5)), Expr)
        assert isinstance(function(0.5), float)
    assert isinstance(atan2(as_ufl(1.0), 2.0), Expr)
    assert isinstance(atan2(1.0, 2.0), float)


def testListTensor():
    domain = Mesh(LagrangeElement(triangle, 1, (2,)))
    x, y = SpatialCoordinate(domain)

    m = as_matrix([[x, y], [-y, -x]])

    s = m[0, 0] + m[1, 0] + m[0, 1] + m[1, 1]
    e = s((5, 7))
    v = 0
    assert e == pytest.approx(v)

    s = m[0, 0] * m[1, 0] * m[0, 1] * m[1, 1]
    e = s((5, 7))
    v = 5**2 * 7**2
    assert e == pytest.approx(v)


def testComponentTensor1():
    domain = Mesh(LagrangeElement(triangle, 1, (2,)))
    x = SpatialCoordinate(domain)
    m = as_vector(x[i], i)

    s = m[0] * m[1]
    e = s((5, 7))
    v = 5 * 7
    assert e == pytest.approx(v)


def testComponentTensor2():
    domain = Mesh(LagrangeElement(triangle, 1, (2,)))
    x = SpatialCoordinate(domain)
    xx = outer(x, x)

    m = as_matrix(xx[i, j], (i, j))

    s = m[0, 0] + m[1, 0] + m[0, 1] + m[1, 1]
    e = s((5, 7))
    v = 5 * 5 + 5 * 7 + 5 * 7 + 7 * 7
    assert e == pytest.approx(v)


def testComponentTensor3():
    domain = Mesh(LagrangeElement(triangle, 1, (2,)))
    x = SpatialCoordinate(domain)
    xx = outer(x, x)

    m = as_matrix(xx[i, j], (i, j))

    s = m[0, 0] * m[1, 0] * m[0, 1] * m[1, 1]
    e = s((5, 7))
    v = 5 * 5 * 5 * 7 * 5 * 7 * 7 * 7
    assert e == pytest.approx(v)


def testCoefficient():
    V = LagrangeElement(triangle, 1)
    domain = Mesh(LagrangeElement(triangle, 1, (2,)))
    space = FunctionSpace(domain, V)
    f = Coefficient(space)
    e = f**2

    def eval_f(x):
        return x[0] * x[1] ** 2

    assert e((3, 7), {f: eval_f}) == pytest.approx((3 * 7**2) ** 2)


def testCoefficientDerivative():
    V = LagrangeElement(triangle, 1)
    domain = Mesh(LagrangeElement(triangle, 1, (2,)))
    space = FunctionSpace(domain, V)
    f = Coefficient(space)
    e = f.dx(0) ** 2 + f.dx(1) ** 2

    def eval_f(x, derivatives):
        if not derivatives:
            return eval_f.c * x[0] * x[1] ** 2
        # assume only first order derivative
        (d,) = derivatives
        if d == 0:
            return eval_f.c * x[1] ** 2
        if d == 1:
            return eval_f.c * x[0] * 2 * x[1]

    # shows how to attach data to eval_f
    eval_f.c = 5

    assert e((3, 7), {f: eval_f}) == pytest.approx((5 * 7**2) ** 2 + (5 * 3 * 2 * 7) ** 2)


def test_dot():
    domain = Mesh(LagrangeElement(triangle, 1, (2,)))
    x = SpatialCoordinate(domain)
    s = dot(x, 2 * x)
    e = s((5, 7))
    v = 2 * (5 * 5 + 7 * 7)
    assert e == pytest.approx(v)


def test_inner():
    domain = Mesh(LagrangeElement(triangle, 1, (2,)))
    x = SpatialCoordinate(domain)
    xx = as_matrix(((2 * x[0], 3 * x[0]), (2 * x[1], 3 * x[1])))
    s = inner(xx, 2 * xx)
    e = s((5, 7))
    v = 2 * ((5 * 2) ** 2 + (5 * 3) ** 2 + (7 * 2) ** 2 + (7 * 3) ** 2)
    assert e == pytest.approx(v)


def test_outer():
    domain = Mesh(LagrangeElement(triangle, 1, (2,)))
    x = SpatialCoordinate(domain)
    xx = outer(outer(x, x), as_vector((2, 3)))
    s = inner(xx, 2 * xx)
    e = s((5, 7))
    v = 2 * (5**2 + 7**2) ** 2 * (2**2 + 3**2)
    assert e == pytest.approx(v)


def test_cross():
    domain = Mesh(LagrangeElement(tetrahedron, 1, (3,)))
    x = SpatialCoordinate(domain)
    xv = (3, 5, 7)

    # Test cross product of triplets of orthogonal
    # vectors, where |a x b| = |a| |b|
    ts = [
        [as_vector((x[0], 0, 0)), as_vector((0, x[1], 0)), as_vector((0, 0, x[2]))],
        [as_vector((x[0], x[1], 0)), as_vector((x[1], -x[0], 0)), as_vector((0, 0, x[2]))],
        [as_vector((0, x[0], x[1])), as_vector((0, x[1], -x[0])), as_vector((x[2], 0, 0))],
        [as_vector((x[0], 0, x[1])), as_vector((x[1], 0, -x[0])), as_vector((0, x[2], 0))],
    ]
    for t in ts:
        for a in range(3):
            for b in range(3):
                cab = cross(t[a], t[b])
                dab = dot(cab, cab)
                eab = dab(xv)
                tna = dot(t[a], t[a])(xv)
                tnb = dot(t[b], t[b])(xv)
                vab = tna * tnb if a != b else 0
                assert eab == pytest.approx(vab)


def xtest_dev():
    domain = Mesh(LagrangeElement(triangle, 1, (2,)))
    x = SpatialCoordinate(domain)
    xv = (5, 7)
    xx = outer(x, x)
    s1 = dev(2 * xx)
    s2 = 2 * (xx - xx.T)  # FIXME
    e = inner(s1, s1)(xv)
    v = inner(s2, s2)(xv)
    assert e == pytest.approx(v)


def test_skew():
    domain = Mesh(LagrangeElement(triangle, 1, (2,)))
    x = SpatialCoordinate(domain)
    xv = (5, 7)
    xx = outer(x, x)
    s1 = skew(2 * xx)
    s2 = xx - xx.T
    e = inner(s1, s1)(xv)
    v = inner(s2, s2)(xv)
    assert e == pytest.approx(v)


def test_sym():
    domain = Mesh(LagrangeElement(triangle, 1, (2,)))
    x = SpatialCoordinate(domain)
    xv = (5, 7)
    xx = outer(x, x)
    s1 = sym(2 * xx)
    s2 = xx + xx.T
    e = inner(s1, s1)(xv)
    v = inner(s2, s2)(xv)
    assert e == pytest.approx(v)


def test_tr():
    domain = Mesh(LagrangeElement(triangle, 1, (2,)))
    x = SpatialCoordinate(domain)
    xv = (5, 7)
    xx = outer(x, x)
    s = tr(2 * xx)
    e = s(xv)
    v = 2 * sum(xv[i] ** 2 for i in (0, 1))
    assert e == pytest.approx(v)


def test_det2D():
    domain = Mesh(LagrangeElement(triangle, 1, (2,)))
    x = SpatialCoordinate(domain)
    xv = (5, 7)
    a, b = 6.5, -4
    xx = as_matrix(((x[0], x[1]), (a, b)))
    s = det(2 * xx)
    e = s(xv)
    v = 2**2 * (5 * b - 7 * a)
    assert e == pytest.approx(v)


def test_det3D():
    domain = Mesh(LagrangeElement(tetrahedron, 1, (3,)))
    x = SpatialCoordinate(domain)
    xv = (5, 7, 9)
    a, b, c = 6.5, -4, 3
    d, e, f = 2, 3, 4
    xx = as_matrix(((x[0], x[1], x[2]), (a, b, c), (d, e, f)))
    s = det(2 * xx)
    actual = s(xv)
    v = 2**3 * (xv[0] * (b * f - e * c) - xv[1] * (a * f - c * d) + xv[2] * (a * e - b * d))
    assert actual == pytest.approx(v)


def test_cofac():
    pass  # TODO


def test_inv():
    pass  # TODO


def test_erf():
    assert erf(as_ufl(0.5)) == as_ufl(math.erf(0.5))

    # There is no complex erf in Python, so it stays symbolic.
    assert isinstance(erf(as_ufl(1 + 1j)), Erf)


def test_erf_complex():
    scipy_special = pytest.importorskip("scipy.special")

    v = erf(as_ufl(1 + 1j))(())
    assert type(v) is complex
    assert v == complex(scipy_special.erf(1 + 1j))


def test_erf_complex_without_scipy(monkeypatch):
    monkeypatch.setitem(sys.modules, "scipy", None)

    with pytest.raises(ImportError, match="scipy"):
        erf(as_ufl(1 + 1j))(())


@pytest.mark.filterwarnings("ignore:Couldn't map")
@pytest.mark.parametrize("convert", [float, complex, round])
def test_convert_expression_without_value(convert):
    """Converting an expression that has no value raises, without recursing."""
    domain = Mesh(LagrangeElement(triangle, 1, (2,)))
    f = Coefficient(FunctionSpace(domain, LagrangeElement(triangle, 1)))
    for expr in (f, f + 1, sin(f)):
        with pytest.raises(TypeError):
            convert(expr)


@pytest.mark.filterwarnings("ignore:Couldn't map")
@pytest.mark.parametrize("condition", [eq, ne])
def test_equality_without_value(condition):
    """Comparing an expression that has no value raises, rather than giving an answer."""
    domain = Mesh(LagrangeElement(triangle, 1, (2,)))
    f = Coefficient(FunctionSpace(domain, LagrangeElement(triangle, 1)))
    expr = conditional(condition(f, 1), 2, 3)
    for convert in (float, complex, round):
        with pytest.raises(TypeError):
            convert(expr)
    with pytest.raises(TypeError):
        expr((0.1, 0.2))
    assert expr((0.1, 0.2), {f: 1.0}) == (2 if condition is eq else 3)


def test_convert_terminal_with_own_conversion():
    """Terminals that define a conversion are evaluated with it."""

    class RealConstant(Constant):
        def __float__(self):
            return 2.0

    class ComplexConstant(Constant):
        def __complex__(self):
            return 2.0 + 1.0j

    domain = Mesh(LagrangeElement(triangle, 1, (2,)))
    assert float(3 * RealConstant(domain)) == 6.0
    assert complex(3 * ComplexConstant(domain)) == 6.0 + 3.0j


def test_derivatives_of_operators():
    """Derivatives are expanded before evaluation, as only terminals can evaluate them."""
    domain = Mesh(LagrangeElement(triangle, 1, (2,)))
    f = Coefficient(FunctionSpace(domain, LagrangeElement(triangle, 1)))
    x = SpatialCoordinate(domain)

    def eval_f(x, derivatives=()):
        return {(): x[0] * x[1], (0,): x[1], (1,): x[0]}.get(derivatives, 1.0)

    mapping = {f: eval_f}
    point = (3.0, 7.0)
    assert grad(f * f)[0](point, mapping) == pytest.approx(2 * 21 * 7)
    assert grad(grad(f))[0, 1](point, mapping) == pytest.approx(1)
    assert grad(x[0] ** 2)[0](point) == pytest.approx(6)

    # Without the expansion
    assert Grad(f).evaluate(point, mapping, (1,), StackDict()) == pytest.approx(3)
    assert Grad(as_vector([f, f])).evaluate(point, mapping, (1, 0), StackDict()) == 7
    for expression in (f * f, as_vector([f * f, f])[0], x[0]):
        with pytest.raises(NotImplementedError, match="Expand the derivatives first"):
            Grad(expression).evaluate(point, mapping, (0,), StackDict())


def test_derivatives_of_constants_vanish():
    for constant, component in [
        (as_ufl(3), ()),
        (as_ufl(2.5), ()),
        (Identity(2), (0, 0)),
        (PermutationSymbol(2), (0, 1)),
    ]:
        assert constant.evaluate((), {}, component, StackDict()) != 0
        assert constant.evaluate((), {}, component, StackDict(), derivatives=(0,)) == 0
