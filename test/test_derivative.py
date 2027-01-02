__authors__ = "Martin Sandve Alnæs"
__date__ = "2009-02-17 -- 2009-02-17"

from itertools import chain

import pytest
from utils import FiniteElement, LagrangeElement, MixedElement, SymmetricElement

from ufl import (
    CellDiameter,
    CellVolume,
    Circumradius,
    Coefficient,
    Constant,
    FacetArea,
    FacetNormal,
    FunctionSpace,
    Identity,
    Index,
    Jacobian,
    JacobianInverse,
    Label,
    Mesh,
    SpatialCoordinate,
    TestFunction,
    TrialFunction,
    acos,
    as_matrix,
    as_tensor,
    as_vector,
    asin,
    atan,
    conditional,
    cos,
    derivative,
    diff,
    dot,
    dx,
    exp,
    grad,
    i,
    indices,
    inner,
    interval,
    j,
    k,
    ln,
    lt,
    nabla_grad,
    outer,
    quadrilateral,
    replace,
    sign,
    sin,
    split,
    sqrt,
    tan,
    tetrahedron,
    triangle,
    variable,
    zero,
)
from ufl.algorithms import compute_form_data, expand_derivatives, expand_indices, strip_variables
from ufl.algorithms.apply_algebra_lowering import apply_algebra_lowering
from ufl.algorithms.apply_derivatives import apply_derivatives
from ufl.algorithms.apply_geometry_lowering import apply_geometry_lowering
from ufl.classes import Indexed, Interpolate, MultiIndex, ReferenceGrad
from ufl.constantvalue import Zero, as_ufl
from ufl.domain import extract_unique_domain
from ufl.pullback import identity_pullback
from ufl.sobolevspace import H1, L2
from ufl.variable import Variable


def assertEqualBySampling(actual, expected):
    ad = compute_form_data(actual * dx)
    a = ad.preprocessed_form.integrals_by_type("cell")[0].integrand()
    bd = compute_form_data(expected * dx)
    b = bd.preprocessed_form.integrals_by_type("cell")[0].integrand()

    assert [ad.function_replace_map[ac] for ac in ad.reduced_coefficients] == [
        bd.function_replace_map[bc] for bc in bd.reduced_coefficients
    ]

    n = ad.num_coefficients

    def make_value(c):
        if isinstance(c, Coefficient):
            z = 0.3
            m = c.count()
        else:
            z = 0.7
            m = c.number()
        if c.ufl_shape == ():
            return z * (0.1 + 0.9 * m / n)
        elif len(c.ufl_shape) == 1:
            return tuple(z * (j + 0.1 + 0.9 * m / n) for j in range(c.ufl_shape[0]))
        else:
            raise NotImplementedError("Tensor valued expressions not supported here.")

    amapping = dict(
        (c, make_value(c))
        for c in chain(ad.original_form.coefficients(), ad.original_form.arguments())
    )
    bmapping = dict(
        (c, make_value(c))
        for c in chain(bd.original_form.coefficients(), bd.original_form.arguments())
    )
    adomain = extract_unique_domain(actual)
    bdomain = extract_unique_domain(expected)
    acell = adomain.ufl_cell()
    bcell = bdomain.ufl_cell()
    assert acell == bcell
    if adomain.geometric_dimension == 1:
        x = (0.3,)
    elif adomain.geometric_dimension == 2:
        x = (0.3, 0.4)
    elif adomain.geometric_dimension == 3:
        x = (0.3, 0.4, 0.5)
    av = a(x, amapping)
    bv = b(x, bmapping)

    if not av == bv:
        print("Tried to sample expressions to compare but failed:")
        print()
        print(str(a))
        print(av)
        print()
        print(str(b))
        print(bv)
        print()

    assert av == bv


def _test(self, f, df):
    cell = triangle
    element = LagrangeElement(cell, 1)
    domain = Mesh(LagrangeElement(cell, 1, (2,)))
    space = FunctionSpace(domain, element)

    v = TestFunction(space)
    u = TrialFunction(space)
    w = Coefficient(space)
    xv = (0.3, 0.7)
    uv = 7.0
    vv = 13.0
    wv = 11.0

    x = xv
    mapping = {v: vv, u: uv, w: wv}

    dfv1 = derivative(f(w), w, v)
    dfv2 = df(w, v)
    dfv1 = dfv1(x, mapping)
    dfv2 = dfv2(x, mapping)
    assert dfv1 == dfv2

    dfv1 = derivative(f(7 * w), w, v)
    dfv2 = 7 * df(7 * w, v)
    dfv1 = dfv1(x, mapping)
    dfv2 = dfv2(x, mapping)
    assert dfv1 == dfv2


# --- Literals


def testScalarLiteral(self):
    def f(w):
        return as_ufl(1)

    def df(w, v):
        return zero()

    _test(self, f, df)


def testIdentityLiteral(self):
    def f(w):
        return Identity(2)[i, i]

    def df(w, v):
        return zero()

    _test(self, f, df)


# --- Form arguments


def testCoefficient(self):
    def f(w):
        return w

    def df(w, v):
        return v

    _test(self, f, df)


def testArgument(self):
    def f(w):
        return TestFunction(
            FunctionSpace(
                Mesh(LagrangeElement(triangle, 1, (2,))),
                LagrangeElement(triangle, 1),
            )
        )

    def df(w, v):
        return zero()

    _test(self, f, df)


# --- Geometry


def testSpatialCoordinate(self):
    def f(w):
        return SpatialCoordinate(Mesh(LagrangeElement(triangle, 1, (2,))))[0]

    def df(w, v):
        return zero()

    _test(self, f, df)


def testFacetNormal(self):
    def f(w):
        return FacetNormal(Mesh(LagrangeElement(triangle, 1, (2,))))[0]

    def df(w, v):
        return zero()

    _test(self, f, df)


def testFacetArea(self):
    def f(w):
        return FacetArea(Mesh(LagrangeElement(triangle, 1, (2,))))

    def df(w, v):
        return zero()

    _test(self, f, df)


def testCellDiameter(self):
    def f(w):
        return CellDiameter(Mesh(LagrangeElement(triangle, 1, (2,))))

    def df(w, v):
        return zero()

    _test(self, f, df)


def testCircumradius(self):
    def f(w):
        return Circumradius(Mesh(LagrangeElement(triangle, 1, (2,))))

    def df(w, v):
        return zero()

    _test(self, f, df)


def testCellVolume(self):
    def f(w):
        return CellVolume(Mesh(LagrangeElement(triangle, 1, (2,))))

    def df(w, v):
        return zero()

    _test(self, f, df)


# --- Basic operators


def testSum(self):
    def f(w):
        return w + 1

    def df(w, v):
        return v

    _test(self, f, df)


def testProduct(self):
    def f(w):
        return 3 * w

    def df(w, v):
        return 3 * v

    _test(self, f, df)


def testPower(self):
    def f(w):
        return w**3

    def df(w, v):
        return 3 * w**2 * v

    _test(self, f, df)


def testDivision(self):
    def f(w):
        return w / 3.0

    def df(w, v):
        return v / 3.0

    _test(self, f, df)


def testDivision2(self):
    def f(w):
        return 3.0 / w

    def df(w, v):
        return -3.0 * v / w**2

    _test(self, f, df)


def testExp(self):
    def f(w):
        return exp(w)

    def df(w, v):
        return v * exp(w)

    _test(self, f, df)


def testLn(self):
    def f(w):
        return ln(w)

    def df(w, v):
        return v / w

    _test(self, f, df)


def testCos(self):
    def f(w):
        return cos(w)

    def df(w, v):
        return -v * sin(w)

    _test(self, f, df)


def testSin(self):
    def f(w):
        return sin(w)

    def df(w, v):
        return v * cos(w)

    _test(self, f, df)


def testTan(self):
    def f(w):
        return tan(w)

    def df(w, v):
        return v * 2.0 / (cos(2.0 * w) + 1.0)

    _test(self, f, df)


def testAcos(self):
    def f(w):
        return acos(w / 1000)

    def df(w, v):
        return -(v / 1000) / sqrt(1.0 - (w / 1000) ** 2)

    _test(self, f, df)


def testAsin(self):
    def f(w):
        return asin(w / 1000)

    def df(w, v):
        return (v / 1000) / sqrt(1.0 - (w / 1000) ** 2)

    _test(self, f, df)


def testAtan(self):
    def f(w):
        return atan(w)

    def df(w, v):
        return v / (1.0 + w**2)

    _test(self, f, df)


# FIXME: Add the new erf and bessel_*

# --- Abs and conditionals


def testAbs(self):
    def f(w):
        return abs(w)

    def df(w, v):
        return sign(w) * v

    _test(self, f, df)


def testConditional(self):  # This will fail without bugfix in derivative
    def cond(w):
        return lt(w, 1.0)

    def f(w):
        return conditional(cond(w), 2 * w, 3 * w)

    def df(w, v):
        return conditional(cond(w), 1, 0) * 2 * v + conditional(cond(w), 0, 1) * 3 * v

    _test(self, f, df)


# --- Tensor algebra basics


def testIndexSum(self):
    def f(w):
        # 3*w + 4*w**2 + 5*w**3
        a = as_vector((w, w**2, w**3))
        b = as_vector((3, 4, 5))
        (i,) = indices(1)
        return a[i] * b[i]

    def df(w, v):
        return 3 * v + 4 * 2 * w * v + 5 * 3 * w**2 * v

    _test(self, f, df)


def testListTensor(self):
    v = variable(as_ufl(42))
    f = as_tensor(
        (
            ((0, 0), (0, 0)),
            ((v, 2 * v), (0, 0)),
            ((v**2, 1), (2, v / 2)),
        )
    )
    assert f.ufl_shape == (3, 2, 2)
    g = as_tensor(
        (
            ((0, 0), (0, 0)),
            ((1, 2), (0, 0)),
            ((84, 0), (0, 0.5)),
        )
    )
    assert g.ufl_shape == (3, 2, 2)
    dfv = diff(f, v)
    x = None
    for a in range(3):
        for b in range(2):
            for c in range(2):
                self.assertEqual(dfv[a, b, c](x), g[a, b, c](x))


# --- Coefficient and argument input configurations


def test_single_scalar_coefficient_derivative(self):
    cell = triangle
    V = LagrangeElement(cell, 1)
    domain = Mesh(LagrangeElement(cell, 1, (2,)))
    space = FunctionSpace(domain, V)
    u = Coefficient(space)
    v = TestFunction(space)
    a = 3 * u**2
    b = derivative(a, u, v)
    self.assertEqualAfterPreprocessing(b, 3 * (u * (2 * v)))


def check_gradient_derivative(F, w, direction, values, expected):
    """Check the derivative of F at (1/3, 2/5) for the given fields."""
    actual = expand_derivatives(derivative(F, w, direction))
    assert expand_derivatives(actual) == actual
    actual = expand_derivatives(replace(actual, values))
    assert actual.integrals()[0].integrand()((1 / 3, 2 / 5)) == pytest.approx(expected)


# The expected values are grad^order(w) : grad^order(direction), worked out by hand.
@pytest.mark.parametrize(
    "order, direction, expected",
    [
        # 2*x**3 + 12*x**2*y + 4*x*y**2
        (1, lambda c, v: 2 * v, 554 / 675),
        (1, lambda c, v: v + v, 554 / 675),
        # x**3 + 6*x**2*y + 2*x*y**2 + x**2 + 4*x*y + y**2
        (1, lambda c, v: v + c, 164 / 135),
        # 2*x**4*y + 10*x**3*y**2 + 3*x**2*y**3
        (1, lambda c, v: c * v, 916 / 10125),
        # 6*x**3*y + 24*x**2*y**2 + 6*x*y**3
        (1, lambda c, v: grad(c * v)[0], 724 / 1125),
        # 8*x + 8*y
        (2, lambda c, v: 2 * v, 88 / 15),
        # 4*x**3 + 12*x**2*y + 12*x*y**2 + 8*x + 8*y
        (2, lambda c, v: (c + 2) * v, 4852 / 675),
    ],
)
def test_gradient_derivative_direction(order, direction, expected):
    domain = Mesh(LagrangeElement(triangle, 1, (2,)))
    space = FunctionSpace(domain, LagrangeElement(triangle, 2))
    w, c = Coefficient(space), Coefficient(space)
    v = TestFunction(space)
    x, y = SpatialCoordinate(domain)
    values = {w: x**2 + x * y + y**2, c: x * y, v: x**2 * y}
    g = grad(w) if order == 1 else grad(grad(w))
    check_gradient_derivative(inner(g, g) / 2 * dx, w, direction(c, v), values, expected)


@pytest.mark.parametrize(
    "variation, expected",
    [
        # 2*x**3 + 4*x*y**2 + 4*x + 4*y
        (lambda w, v: (w, 2 * v), 2174 / 675),
        # 4*x + 4*y
        (lambda w, v: (w, as_vector((2 * v[0], 0))), 44 / 15),
        (lambda w, v: (w, as_vector((derivative(2 * w, w, v)[0], 0))), 44 / 15),
        (lambda w, v: (w[0], 2 * v[0]), 44 / 15),
    ],
)
def test_vector_gradient_derivative_direction(variation, expected):
    domain = Mesh(LagrangeElement(triangle, 1, (2,)))
    space = FunctionSpace(domain, LagrangeElement(triangle, 2, (2,)))
    w, v = Coefficient(space), TestFunction(space)
    x, y = SpatialCoordinate(domain)
    values = {w: as_vector((x**2 + y, x * y)), v: as_vector((x + y**2, x**2 * y))}
    F = inner(grad(w), grad(w)) / 2 * dx
    check_gradient_derivative(F, *variation(w, v), values, expected)


@pytest.mark.parametrize(
    "component, scale",
    [
        (lambda w, N: derivative(grad(grad(w)), w, N[1])[0, 1], 1),
        (lambda w, N: derivative(grad(grad(w)), w, 2 * N[1])[0, 1], 2),
        (lambda w, N: derivative(grad(w), w, grad(2 * N)[1, 0])[1], 2),
    ],
)
def test_gradient_derivative_operator_direction(component, scale):
    domain = Mesh(LagrangeElement(triangle, 1, (2,)))
    w = Coefficient(FunctionSpace(domain, LagrangeElement(triangle, 2)))
    space = FunctionSpace(domain, LagrangeElement(triangle, 2, (2,)))
    N = Interpolate(Coefficient(space), space)
    actual = expand_derivatives(component(w, N))
    assert expand_derivatives(actual) == actual
    assert expand_indices(actual) == scale * grad(grad(N))[1, 0, 1]


@pytest.mark.parametrize(
    "direction, arity",
    [
        # A direction with derivatives, read in terms with and without gradients
        (lambda c, g, v, u: grad(c * v)[0], 1),
        # Directions that change the arity of the form
        (lambda c, g, v, u: sin(c) * g, 0),
        (lambda c, g, v, u: exp(c) * v, 1),
        (lambda c, g, v, u: v * u, 2),
    ],
)
def test_derivative_in_expression_direction(direction, arity):
    """The derivative in any direction equals the first variation with the direction inserted."""
    domain = Mesh(LagrangeElement(triangle, 1, (2,)))
    space = FunctionSpace(domain, LagrangeElement(triangle, 2))
    w, c, g = Coefficient(space), Coefficient(space), Coefficient(space)
    v, u = TestFunction(space), TrialFunction(space)
    x, y = SpatialCoordinate(domain)
    F = (w**3 / 3 + inner(grad(w), grad(w)) ** 2 / 4) * dx
    dv = direction(c, g, v, u)
    actual = expand_derivatives(derivative(F, w, dv))
    assert expand_derivatives(actual) == actual
    assert len(actual.arguments()) == arity
    expected = expand_derivatives(replace(expand_derivatives(derivative(F, w, v)), {v: dv}))
    values = {w: x**2 + x * y + y**2, c: x * y + 1, g: x - y**2, v: x**2 * y, u: y**3 + x}
    actual, expected = (expand_derivatives(replace(f, values)) for f in (actual, expected))
    point = (1 / 3, 2 / 5)
    assert actual.integrals()[0].integrand()(point) == pytest.approx(
        expected.integrals()[0].integrand()(point)
    )


def test_single_vector_coefficient_derivative(self):
    cell = triangle
    V = LagrangeElement(cell, 1, (2,))
    domain = Mesh(LagrangeElement(cell, 1, (2,)))
    space = FunctionSpace(domain, V)
    u = Coefficient(space)
    v = TestFunction(space)
    a = 3 * dot(u, u)
    actual = derivative(a, u, v)
    expected = 3 * (2 * (u[i] * v[i]))
    assertEqualBySampling(actual, expected)


@pytest.mark.parametrize("cell", [interval, triangle, tetrahedron], ids=str)
def test_multiple_coefficient_derivative(self, cell):
    dim = cell.topological_dimension
    V = LagrangeElement(cell, 1)
    W = LagrangeElement(cell, 1, (dim,))
    M = MixedElement([V, W])
    domain = Mesh(LagrangeElement(cell, 1, (dim,)))
    v_space = FunctionSpace(domain, V)
    w_space = FunctionSpace(domain, W)
    m_space = FunctionSpace(domain, M)
    uv = Coefficient(v_space)
    uw = Coefficient(w_space)
    v = TestFunction(m_space)
    vv, vw = split(v)

    a = sin(uv) * dot(uw, uw)

    actual = derivative(a, (uv, uw), split(v))
    expected = cos(uv) * vv * (uw[i] * uw[i]) + (uw[j] * vw[j]) * 2 * sin(uv)
    assertEqualBySampling(actual, expected)

    actual = derivative(a, (uv, uw), v)
    expected = cos(uv) * vv * (uw[i] * uw[i]) + (uw[j] * vw[j]) * 2 * sin(uv)
    assertEqualBySampling(actual, expected)


def test_multiple_coefficient_derivative_without_embedded_superdegree():
    """The direction of a derivative has no superdegree if one of its parts has none."""

    class RationalElement(FiniteElement):
        embedded_superdegree = None

    domain = Mesh(LagrangeElement(triangle, 1, (2,)))
    u = Coefficient(FunctionSpace(domain, LagrangeElement(triangle, 2)))
    w = Coefficient(
        FunctionSpace(domain, RationalElement("Rational", triangle, 1, (), identity_pullback, H1))
    )

    (direction,) = derivative(u * w * dx(domain), (u, w)).arguments()
    assert direction.ufl_element().embedded_superdegree is None

    (direction,) = derivative(u * u * dx(domain), (u, u)).arguments()
    assert direction.ufl_element().embedded_superdegree == 2


def test_indexed_coefficient_derivative(self):
    cell = triangle
    ident = Identity(2)
    V = LagrangeElement(cell, 1)
    W = LagrangeElement(cell, 1, (2,))
    domain = Mesh(LagrangeElement(cell, 1, (2,)))
    v_space = FunctionSpace(domain, V)
    w_space = FunctionSpace(domain, W)
    u = Coefficient(w_space)
    v = TestFunction(v_space)

    w = dot(u, nabla_grad(u))
    # a = dot(w, w)
    a = (u[i] * u[k].dx(i)) * w[k]

    actual = derivative(a, u[0], v)

    dw = v * u[k].dx(0) + u[i] * ident[0, k] * v.dx(i)
    expected = 2 * w[k] * dw

    assertEqualBySampling(actual, expected)


def test_multiple_indexed_coefficient_derivative(self):
    cell = tetrahedron
    V = LagrangeElement(cell, 1)
    V2 = MixedElement([V, V])
    W = LagrangeElement(cell, 1, (3,))
    domain = Mesh(LagrangeElement(cell, 1, (3,)))
    v2_space = FunctionSpace(domain, V2)
    w_space = FunctionSpace(domain, W)
    u = Coefficient(w_space)
    w = Coefficient(w_space)
    v = TestFunction(v2_space)
    vu, vw = split(v)

    actual = derivative(cos(u[i] * w[i]), (u[2], w[1]), (vu, vw))
    expected = -sin(u[i] * w[i]) * (vu * w[2] + u[1] * vw)

    assertEqualBySampling(actual, expected)


@pytest.mark.parametrize("cell", [interval, triangle, tetrahedron], ids=str)
def test_split_tensor_coefficient_derivative(self, cell):
    dim = cell.topological_dimension
    domain = Mesh(LagrangeElement(cell, 1, (dim,)))
    upper = [(i, j) for i in range(dim) for j in range(i, dim)]
    symmetry = {index: k for k, (i, j) in enumerate(upper) for index in [(i, j), (j, i)]}
    ncomp = len(upper)

    S = SymmetricElement(symmetry, [LagrangeElement(cell, 1)] * ncomp)
    V = LagrangeElement(cell, 1, (dim,))

    element = MixedElement([S, V])
    Z = FunctionSpace(domain, element)
    z = Coefficient(Z)
    test = TestFunction(Z)
    s, u = split(z)
    t, v = split(test)

    J = 0.5 * inner(s, s) + inner(s, nabla_grad(u))

    dJ_du = derivative(J, u, v)
    dJ_ds = derivative(J, s, t)

    actual = dJ_ds + dJ_du

    expected = (
        0.5 * inner(t, s) + 0.5 * inner(s, t) + inner(t, nabla_grad(u)) + inner(s, nabla_grad(v))
    )

    assertEqualBySampling(actual, expected)


def test_segregated_derivative_of_convection(self):
    cell = tetrahedron
    V = LagrangeElement(cell, 1)
    W = LagrangeElement(cell, 1, (3,))

    domain = Mesh(LagrangeElement(cell, 1, (3,)))
    v_space = FunctionSpace(domain, V)
    w_space = FunctionSpace(domain, W)

    u = Coefficient(w_space)
    v = Coefficient(w_space)
    du = TrialFunction(v_space)
    dv = TestFunction(v_space)

    L = dot(dot(u, nabla_grad(u)), v)

    Lv = {}
    Lvu = {}
    for a in range(3):
        Lv[a] = derivative(L, v[a], dv)
        for b in range(3):
            Lvu[a, b] = derivative(Lv[a], u[b], du)

    for a in range(3):
        for b in range(3):
            form = Lvu[a, b] * dx
            fd = compute_form_data(form)
            pf = fd.preprocessed_form
            expand_indices(pf)

    k = Index()
    for a in range(3):
        for b in range(3):
            actual = Lvu[a, b]
            expected = du * u[a].dx(b) * dv + u[k] * du.dx(k) * dv
            assertEqualBySampling(actual, expected)


# --- User provided derivatives of coefficients


def test_coefficient_derivatives(self):
    V = LagrangeElement(triangle, 1)

    domain = Mesh(LagrangeElement(triangle, 1, (2,)))
    space = FunctionSpace(domain, V)

    dv = TestFunction(space)

    f = Coefficient(space, count=0)
    g = Coefficient(space, count=1)
    df = Coefficient(space, count=2)
    dg = Coefficient(space, count=3)
    u = Coefficient(space, count=4)
    cd = {f: df, g: dg}

    integrand = inner(f, g)
    expected = (df * dv) * g + f * (dg * dv)

    F = integrand * dx
    J = derivative(F, u, dv, cd)
    fd = compute_form_data(J)
    actual = fd.preprocessed_form.integrals()[0].integrand()
    assert (actual * dx).signature() == (expected * dx).signature()
    self.assertEqual(replace(actual, fd.function_replace_map), expected)


def test_vector_coefficient_scalar_derivatives(self):
    V = LagrangeElement(triangle, 1)
    VV = FiniteElement("vector Lagrange", triangle, 1, (2,), identity_pullback, H1)

    domain = Mesh(LagrangeElement(triangle, 1, (2,)))
    v_space = FunctionSpace(domain, V)
    vv_space = FunctionSpace(domain, VV)

    dv = TestFunction(v_space)

    df = Coefficient(vv_space, count=0)
    g = Coefficient(vv_space, count=1)
    f = Coefficient(vv_space, count=2)
    u = Coefficient(v_space, count=3)
    cd = {f: df}

    integrand = inner(f, g)

    i0, i1, _i2, _i3, _i4 = [Index(count=c) for c in range(5)]
    expected = as_tensor(df[i1] * dv, (i1,))[i0] * g[i0]

    F = integrand * dx
    J = derivative(F, u, dv, cd)
    fd = compute_form_data(J)
    actual = fd.preprocessed_form.integrals()[0].integrand()
    assert (actual * dx).signature() == (expected * dx).signature()


def test_vector_coefficient_derivatives(self):
    V = LagrangeElement(triangle, 1, (2,))
    VV = LagrangeElement(triangle, 1, (2, 2))

    domain = Mesh(LagrangeElement(triangle, 1, (2,)))
    v_space = FunctionSpace(domain, V)
    vv_space = FunctionSpace(domain, VV)

    dv = TestFunction(v_space)

    df = Coefficient(vv_space, count=0)
    g = Coefficient(v_space, count=1)
    f = Coefficient(v_space, count=2)
    u = Coefficient(v_space, count=3)
    cd = {f: df}

    integrand = inner(f, g)

    i0, i1, i2, _i3, _i4 = [Index(count=c) for c in range(5)]
    expected = as_tensor(df[i2, i1] * dv[i1], (i2,))[i0] * g[i0]

    F = integrand * dx
    J = derivative(F, u, dv, cd)
    fd = compute_form_data(J)
    actual = fd.preprocessed_form.integrals()[0].integrand()
    assert (actual * dx).signature() == (expected * dx).signature()
    # self.assertEqual(replace(actual, fd.function_replace_map), expected)


def test_vector_coefficient_derivatives_of_product(self):
    V = LagrangeElement(triangle, 1, (2,))
    VV = LagrangeElement(triangle, 1, (2, 2))

    domain = Mesh(LagrangeElement(triangle, 1, (2,)))
    v_space = FunctionSpace(domain, V)
    vv_space = FunctionSpace(domain, VV)

    dv = TestFunction(v_space)

    df = Coefficient(vv_space, count=0)
    g = Coefficient(v_space, count=1)
    dg = Coefficient(vv_space, count=2)
    f = Coefficient(v_space, count=3)
    u = Coefficient(v_space, count=4)
    cd = {f: df, g: dg}

    integrand = f[i] * g[i]

    i0, i1, i2, i3, i4 = [Index(count=c) for c in range(5)]
    expected = (
        as_tensor(df[i2, i1] * dv[i1], (i2,))[i0] * g[i0]
        + f[i0] * as_tensor(dg[i4, i3] * dv[i3], (i4,))[i0]
    )

    F = integrand * dx
    J = derivative(F, u, dv, cd)
    fd = compute_form_data(J)
    actual = fd.preprocessed_form.integrals()[0].integrand()

    # Tricky case! These are equal in representation except
    # that the outermost sum/indexsum are swapped.
    # Sampling the expressions instead of comparing representations.
    x = (0, 0)
    funcs = {dv: (13, 14), f: (1, 2), g: (3, 4), df: ((5, 6), (7, 8)), dg: ((9, 10), (11, 12))}
    self.assertEqual(replace(actual, fd.function_replace_map)(x, funcs), expected(x, funcs))

    # TODO: Add tests covering more cases, in particular mixed stuff


# --- Some actual forms


def testHyperElasticity(self):
    cell = interval
    element = LagrangeElement(cell, 2)
    domain = Mesh(LagrangeElement(cell, 1, (1,)))
    space = FunctionSpace(domain, element)
    w = Coefficient(space)
    v = TestFunction(space)
    u = TrialFunction(space)
    b = Constant(domain)
    K = Constant(domain)

    dw = w.dx(0)
    dv = v.dx(0)
    du = v.dx(0)

    E = dw + dw**2 / 2
    E = variable(E)
    Q = b * E**2
    psi = K * (exp(Q) - 1)

    f = psi * dx
    F = derivative(f, w, v)
    J = derivative(F, w, u)

    form_data_f = compute_form_data(f)
    form_data_F = compute_form_data(F)
    form_data_J = compute_form_data(J)

    f = form_data_f.preprocessed_form
    F = form_data_F.preprocessed_form
    J = form_data_J.preprocessed_form

    f_expression = strip_variables(f.integrals_by_type("cell")[0].integrand())
    F_expression = strip_variables(F.integrals_by_type("cell")[0].integrand())
    J_expression = strip_variables(J.integrals_by_type("cell")[0].integrand())

    # classes = set(c.__class__ for c in post_traversal(f_expression))

    Kv = 0.2
    bv = 0.3
    dw = 0.5
    dv = 0.7
    du = 0.11
    E = dw + dw**2 / 2.0
    Q = bv * E**2
    expQ = float(exp(Q))
    psi = Kv * (expQ - 1)
    fv = psi
    Fv = 2 * Kv * bv * E * (1 + dw) * expQ * dv
    Jv = 2 * Kv * bv * expQ * dv * du * (E + (1 + dw) ** 2 * (2 * bv * E**2 + 1))

    def Nv(x, derivatives):
        assert derivatives == (0,)
        return dv

    def Nu(x, derivatives):
        assert derivatives == (0,)
        return du

    def Nw(x, derivatives):
        assert derivatives == (0,)
        return dw

    mapping = {K: Kv, b: bv, w: Nw}
    fv2 = f_expression((0,), mapping)
    self.assertAlmostEqual(fv, fv2)

    (v,) = form_data_F.original_form.arguments()
    mapping = {K: Kv, b: bv, v: Nv, w: Nw}
    Fv2 = F_expression((0,), mapping)
    self.assertAlmostEqual(Fv, Fv2)

    v, u = form_data_J.original_form.arguments()
    mapping = {K: Kv, b: bv, v: Nv, u: Nu, w: Nw}
    Jv2 = J_expression((0,), mapping)
    self.assertAlmostEqual(Jv, Jv2)


def test_mass_derived_from_functional(self):
    cell = triangle
    V = LagrangeElement(cell, 1)

    domain = Mesh(LagrangeElement(cell, 1, (2,)))
    space = FunctionSpace(domain, V)

    v = TestFunction(space)
    u = TrialFunction(space)
    w = Coefficient(space)

    f = (w**2 / 2) * dx
    L = w * v * dx
    # a = u*v*dx
    F = derivative(f, w, v)
    derivative(L, w, u)
    derivative(F, w, u)
    # TODO: assert something


# --- Interaction with replace


def test_derivative_replace_works_together(self):
    cell = triangle
    V = LagrangeElement(cell, 1)

    domain = Mesh(LagrangeElement(cell, 1, (2,)))
    space = FunctionSpace(domain, V)

    v = TestFunction(space)
    u = TrialFunction(space)
    f = Coefficient(space)
    g = Coefficient(space)

    M = cos(f) * sin(g)
    F = derivative(M, f, v)
    J = derivative(F, f, u)
    JR = replace(J, {f: g})

    F2 = -sin(f) * v * sin(g)
    J2 = -cos(f) * u * v * sin(g)
    JR2 = -cos(g) * u * v * sin(g)

    assertEqualBySampling(F, F2)
    assertEqualBySampling(J, J2)
    assertEqualBySampling(JR, JR2)


def test_index_simplification_handles_repeated_indices(self):
    mesh = Mesh(LagrangeElement(quadrilateral, 1, (2,)))
    V = FunctionSpace(mesh, FiniteElement("DQ", quadrilateral, 0, (2, 2), identity_pullback, L2))
    K = JacobianInverse(mesh)
    G = outer(Identity(2), Identity(2))
    i, j, k, L, m, n = indices(6)
    A = as_tensor(K[m, i] * K[n, j] * G[i, j, k, L], (m, n, k, L))
    i, j = indices(2)
    # Can't use A[i, i, j, j] because UFL automagically index-sums
    # repeated indices in the __getitem__ call.
    Adiag = Indexed(A, MultiIndex((i, i, j, j)))
    A = as_tensor(Adiag, (i, j))
    v = TestFunction(V)
    f = inner(A, v) * dx
    fd = compute_form_data(f, do_apply_geometry_lowering=True)
    (integral,) = fd.preprocessed_form.integrals()
    assert integral.integrand().ufl_free_indices == ()


def test_index_simplification_reference_grad(self):
    mesh = Mesh(LagrangeElement(quadrilateral, 1, (2,)))
    (i,) = indices(1)
    A = as_tensor(Indexed(Jacobian(mesh), MultiIndex((i, i))), (i,))
    expr = apply_derivatives(apply_geometry_lowering(apply_algebra_lowering(A[0])))
    assert expr == ReferenceGrad(SpatialCoordinate(mesh))[0, 0]
    assert expr.ufl_free_indices == ()
    assert expr.ufl_shape == ()


def test_zero_shape(self):
    cell = triangle
    shape = (2, 3, 4)
    P1 = FiniteElement("Lagrange", cell, 1, shape, identity_pullback, H1)
    domain = Mesh(FiniteElement("Lagrange", cell, 1, (2,), identity_pullback, H1))
    V = FunctionSpace(domain, P1)
    v = TestFunction(V)
    u = Coefficient(V)
    w = Coefficient(V)

    (i,) = indices(1)
    z = zero(shape)
    zi = z[:, i, :]
    wi = w[:, i, :]
    assert isinstance(zi, Zero)
    assert wi.ufl_shape == (shape[0], shape[-1])
    assert wi.ufl_shape == zi.ufl_shape

    a = derivative(conditional(u[0, 0, 0] < 1, zi, wi), u, v)
    assert not isinstance(a, Zero)

    assert a.ufl_shape == zi.ufl_shape
    assert a.ufl_free_indices == zi.ufl_free_indices
    assert a.ufl_index_dimensions == zi.ufl_index_dimensions

    expr = apply_derivatives(apply_geometry_lowering(apply_algebra_lowering(a)))

    assert isinstance(expr, Zero)
    assert expr.ufl_shape == a.ufl_shape
    assert expr.ufl_free_indices == a.ufl_free_indices
    assert expr.ufl_index_dimensions == a.ufl_index_dimensions


# --- Scratch space


def test_foobar(self):
    element = LagrangeElement(triangle, 1, (2,))
    domain = Mesh(LagrangeElement(triangle, 1, (2,)))
    space = FunctionSpace(domain, element)
    v = TestFunction(space)
    du = TrialFunction(space)
    U = Coefficient(space)

    def planarGrad(u):
        return as_matrix([[u[0].dx(0), 0, u[0].dx(1)], [0, 0, 0], [u[1].dx(0), 0, u[1].dx(1)]])

    def epsilon(u):
        return 0.5 * (planarGrad(u) + planarGrad(u).T)

    def NS_a(u, v):
        return inner(epsilon(u), epsilon(v))

    L = NS_a(U, v) * dx
    _ = derivative(L, U, du)
    # TODO: assert something


def test_variable_label():
    """Check that derivatives respect variable labels"""
    element = LagrangeElement(triangle, 1, ())
    domain = Mesh(LagrangeElement(triangle, 1, (2,)))
    space = FunctionSpace(domain, element)
    u = TrialFunction(space)
    F = sin(u)
    F_var = variable(F)
    C = F_var**2

    # Check that standard variable gives correct result
    ref_expr = 2.0 * F_var
    dCdF = apply_derivatives(diff(C, F_var))
    assert dCdF == ref_expr

    # Check that variable with same label gives same result
    F_var_2 = Variable(F, label=F_var.label())
    dCdF_2 = apply_derivatives(diff(C, F_var_2))
    assert dCdF_2 == ref_expr

    # Check that new variable gives 0 result
    F_var_3 = variable(F)
    dCdF_3 = apply_derivatives(diff(C, F_var_3))
    assert dCdF_3 == 0

    # Check that variable with different label gives 0 result
    F_var_4 = Variable(F, label=Label(888))
    dCdF_4 = apply_derivatives(diff(C, F_var_4))
    assert dCdF_4 == 0
