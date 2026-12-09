"""Tests of check_single_valued."""

import pytest
from utils import FiniteElement, LagrangeElement, MixedElement

from ufl import (
    CellDiameter,
    CellVolume,
    Coefficient,
    ExternalOperator,
    FacetNormal,
    FunctionSpace,
    Interpolate,
    Jacobian,
    Mesh,
    MeshSequence,
    SpatialCoordinate,
    TestFunction,
    TestFunctions,
    derivative,
    div,
    dot,
    dx,
    grad,
    inner,
    interval,
    split,
    tetrahedron,
    vertex,
)
from ufl.algorithms import check_single_valued
from ufl.pullback import identity_pullback
from ufl.sobolevspace import L2, HInf

# Entity dimension of ridges and peaks of a tetrahedral mesh
entity_dims = pytest.mark.parametrize("entity_dim", [1, 0], ids=["ridge", "peak"])


def multi_valued():
    return pytest.raises(ValueError, match="not single-valued on the integration entities")


def dg_element(cell, degree):
    return FiniteElement("Discontinuous Lagrange", cell, degree, (), identity_pullback, L2)


@entity_dims
def test_h1_function(entity_dim):
    domain = Mesh(LagrangeElement(tetrahedron, 1, (3,)))
    V = FunctionSpace(domain, LagrangeElement(tetrahedron, 1))
    u, v = Coefficient(V), TestFunction(V)
    x = SpatialCoordinate(domain)
    check_single_valued(u * v, entity_dim)
    check_single_valued(x[0] * v, entity_dim)
    check_single_valued(derivative(u**2 * dx, u, v).integrals()[0].integrand(), entity_dim)


@entity_dims
@pytest.mark.parametrize("as_argument", [False, True], ids=["coefficient", "argument"])
def test_discontinuous_function(entity_dim, as_argument):
    domain = Mesh(LagrangeElement(tetrahedron, 1, (3,)))
    V = FunctionSpace(domain, dg_element(tetrahedron, 1))
    f = TestFunction(V) if as_argument else Coefficient(V)
    with multi_valued():
        check_single_valued(f, entity_dim)


@entity_dims
@pytest.mark.parametrize(
    "derivative_of",
    [lambda u: grad(u)[0], lambda u: div(grad(u))],
    ids=["grad", "div_grad"],
)
@pytest.mark.parametrize("as_argument", [False, True], ids=["coefficient", "argument"])
def test_derivative(entity_dim, derivative_of, as_argument):
    domain = Mesh(LagrangeElement(tetrahedron, 1, (3,)))
    V = FunctionSpace(domain, LagrangeElement(tetrahedron, 1))
    u = TestFunction(V) if as_argument else Coefficient(V)
    with multi_valued():
        check_single_valued(derivative_of(u), entity_dim)


@entity_dims
@pytest.mark.parametrize(
    "quantity",
    [CellDiameter, CellVolume, lambda d: FacetNormal(d)[0], lambda d: Jacobian(d)[0, 0]],
    ids=["CellDiameter", "CellVolume", "FacetNormal", "Jacobian"],
)
def test_cell_geometry(entity_dim, quantity):
    domain = Mesh(LagrangeElement(tetrahedron, 1, (3,)))
    with multi_valued():
        check_single_valued(quantity(domain), entity_dim)


@entity_dims
def test_mixed_components(entity_dim):
    """A fixed component of a mixed function is judged by its sub-element."""
    domain = Mesh(LagrangeElement(tetrahedron, 1, (3,)))
    W = FunctionSpace(
        domain,
        MixedElement([LagrangeElement(tetrahedron, 2, (3,)), dg_element(tetrahedron, 0)]),
    )
    w = Coefficient(W)
    u, p = split(w)
    v, _ = TestFunctions(W)
    check_single_valued(inner(u, v), entity_dim)
    with multi_valued():
        check_single_valued(p * v[0], entity_dim)
    with multi_valued():
        check_single_valued(grad(u)[0, 0] * v[0], entity_dim)
    with multi_valued():
        check_single_valued(dot(w, w) * v[0], entity_dim)


@entity_dims
def test_interpolate(entity_dim):
    """An interpolation needs an H1 target space and a single-valued operand."""
    domain = Mesh(LagrangeElement(tetrahedron, 1, (3,)))
    P1 = FunctionSpace(domain, LagrangeElement(tetrahedron, 1))
    P2 = FunctionSpace(domain, LagrangeElement(tetrahedron, 2))
    DG1 = FunctionSpace(domain, dg_element(tetrahedron, 1))
    u, v = Coefficient(P1), TestFunction(P1)
    check_single_valued(Interpolate(u, P2), entity_dim)
    check_single_valued(Interpolate(v, P2), entity_dim)
    with multi_valued():
        check_single_valued(Interpolate(u, DG1), entity_dim)
    with multi_valued():
        check_single_valued(Interpolate(v, DG1), entity_dim)
    with multi_valued():
        check_single_valued(Interpolate(grad(u)[0], P1), entity_dim)


@entity_dims
def test_external_operator_derivative(entity_dim):
    """The direction of a derivative of an external operator is in its argument slots."""
    domain = Mesh(LagrangeElement(tetrahedron, 1, (3,)))
    P1 = FunctionSpace(domain, LagrangeElement(tetrahedron, 1))
    DG1 = FunctionSpace(domain, dg_element(tetrahedron, 1))
    f = Coefficient(P1)
    N = ExternalOperator(f, function_space=P1)
    check_single_valued(N, entity_dim)
    check_single_valued(
        derivative(N * dx, f, TestFunction(P1)).integrals()[0].integrand(), entity_dim
    )
    with multi_valued():
        check_single_valued(
            derivative(N * dx, f, TestFunction(DG1)).integrals()[0].integrand(), entity_dim
        )


@entity_dims
def test_real_function(entity_dim):
    """A function of a real space is constant over the domain."""
    domain = Mesh(LagrangeElement(tetrahedron, 1, (3,)))
    real = FiniteElement("Real", tetrahedron, 0, (), identity_pullback, HInf)
    check_single_valued(Coefficient(FunctionSpace(domain, real)), entity_dim)


@entity_dims
def test_mesh_sequence(entity_dim):
    """A function on a mesh sequence is judged by each component on its own mesh."""
    domain = Mesh(LagrangeElement(tetrahedron, 1, (3,)))
    sub_domain = Mesh(LagrangeElement(tetrahedron, 1, (3,)))
    meshes = MeshSequence([domain, sub_domain])
    P1 = LagrangeElement(tetrahedron, 1)
    W = FunctionSpace(
        meshes, MixedElement([P1, dg_element(tetrahedron, 0)], make_cell_sequence=True)
    )
    w = Coefficient(W)
    check_single_valued(w[0], entity_dim)
    with multi_valued():
        check_single_valued(w[1], entity_dim)
    with multi_valued():
        check_single_valued(w, entity_dim)
    W_continuous = FunctionSpace(meshes, MixedElement([P1, P1], make_cell_sequence=True))
    check_single_valued(Coefficient(W_continuous), entity_dim)


def test_partial_domain():
    """Any quantity on a partial domain is multi-valued, even an H1 function."""
    domain = Mesh(LagrangeElement(tetrahedron, 1, (3,)))
    sub_domain = Mesh(LagrangeElement(tetrahedron, 1, (3,)))
    v = TestFunction(FunctionSpace(domain, LagrangeElement(tetrahedron, 1)))
    f = Coefficient(FunctionSpace(sub_domain, LagrangeElement(tetrahedron, 1)))
    check_single_valued(f * v, 1)
    check_single_valued(v, 1, partial_domains=[sub_domain])
    with multi_valued():
        check_single_valued(f * v, 1, partial_domains=[sub_domain])
    with multi_valued():
        check_single_valued(SpatialCoordinate(sub_domain)[0] * v, 1, partial_domains=[sub_domain])


@pytest.mark.parametrize("integrand", [lambda f: f, lambda f: grad(f)[0]], ids=["function", "grad"])
def test_entity_mesh(integrand):
    """A mesh whose cells are the entities gives each entity one cell."""
    edge_domain = Mesh(LagrangeElement(interval, 1, (3,)))
    f = Coefficient(FunctionSpace(edge_domain, dg_element(interval, 1)))
    check_single_valued(integrand(f), 1)
    with multi_valued():
        check_single_valued(integrand(f), 0)


def test_lower_dimensional_mesh():
    """A vertex mesh has two cells on an edge, so it is multi-valued on ridges."""
    vertex_domain = Mesh(LagrangeElement(vertex, 1, (3,)))
    f = Coefficient(FunctionSpace(vertex_domain, LagrangeElement(vertex, 1)))
    check_single_valued(f, 0)
    with multi_valued():
        check_single_valued(f, 1)
