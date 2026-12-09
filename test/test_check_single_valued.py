"""Tests of check_single_valued."""

import pytest
from utils import FiniteElement, LagrangeElement, MixedElement

from ufl import (
    CellDiameter,
    CellVolume,
    Coefficient,
    Cofunction,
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
    triangle,
    vertex,
)
from ufl.algorithms import check_single_valued
from ufl.classes import (
    CellAvg,
    FacetArea,
    FacetJacobianDeterminant,
    MaxFacetEdgeLength,
    MinFacetEdgeLength,
    ReferenceRidgeVolume,
    RidgeJacobianDeterminant,
)
from ufl.pullback import identity_pullback
from ufl.sobolevspace import L2, DirectionalSobolevSpace, HInf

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
    check_single_valued(u * v, domain, entity_dim)
    check_single_valued(x[0] * v, domain, entity_dim)
    check_single_valued(derivative(u**2 * dx, u, v).integrals()[0].integrand(), domain, entity_dim)


@entity_dims
@pytest.mark.parametrize("as_argument", [False, True], ids=["coefficient", "argument"])
def test_discontinuous_function(entity_dim, as_argument):
    domain = Mesh(LagrangeElement(tetrahedron, 1, (3,)))
    V = FunctionSpace(domain, dg_element(tetrahedron, 1))
    f = TestFunction(V) if as_argument else Coefficient(V)
    with multi_valued():
        check_single_valued(f, domain, entity_dim)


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
        check_single_valued(derivative_of(u), domain, entity_dim)


@entity_dims
@pytest.mark.parametrize(
    "quantity",
    [CellDiameter, CellVolume, lambda d: FacetNormal(d)[0], lambda d: Jacobian(d)[0, 0]],
    ids=["CellDiameter", "CellVolume", "FacetNormal", "Jacobian"],
)
def test_cell_geometry(entity_dim, quantity):
    domain = Mesh(LagrangeElement(tetrahedron, 1, (3,)))
    with multi_valued():
        check_single_valued(quantity(domain), domain, entity_dim)


@pytest.mark.parametrize("entity_dim", [2, 1, 0], ids=["facet", "ridge", "peak"])
def test_entity_geometry(entity_dim):
    """Quantities intrinsic to an entity are single-valued on that entity only."""
    domain = Mesh(LagrangeElement(tetrahedron, 1, (3,)))
    check_single_valued(ReferenceRidgeVolume(domain), domain, entity_dim)
    for quantity, dim in [
        (FacetJacobianDeterminant, 2),
        (FacetArea, 2),
        (MinFacetEdgeLength, 2),
        (MaxFacetEdgeLength, 2),
        (RidgeJacobianDeterminant, 1),
    ]:
        if entity_dim == dim:
            check_single_valued(quantity(domain), domain, entity_dim)
        else:
            with multi_valued():
                check_single_valued(quantity(domain), domain, entity_dim)


@entity_dims
def test_coordinate_derivative(entity_dim):
    """A shape derivative is single-valued if its integrand and direction are."""
    domain = Mesh(LagrangeElement(tetrahedron, 1, (3,)))
    x = SpatialCoordinate(domain)
    u = Coefficient(FunctionSpace(domain, LagrangeElement(tetrahedron, 1)))
    V = TestFunction(FunctionSpace(domain, LagrangeElement(tetrahedron, 1, (3,))))
    dg_vector = FiniteElement("Discontinuous Lagrange", tetrahedron, 1, (3,), identity_pullback, L2)
    W = TestFunction(FunctionSpace(domain, dg_vector))
    check_single_valued(
        derivative(u * x[0] * dx, x, V).integrals()[0].integrand(), domain, entity_dim
    )
    with multi_valued():
        check_single_valued(derivative(u * dx, x, W).integrals()[0].integrand(), domain, entity_dim)
    with multi_valued():
        check_single_valued(
            derivative(grad(u)[0] * dx, x, V).integrals()[0].integrand(), domain, entity_dim
        )


@entity_dims
def test_directional_sobolev_space(entity_dim):
    """An element continuous in every direction is single-valued."""
    domain = Mesh(LagrangeElement(tetrahedron, 1, (3,)))
    for orders, continuous in [((2, 1, 1), True), ((1, 1, 0), False)]:
        element = FiniteElement(
            "Q", tetrahedron, 1, (), identity_pullback, DirectionalSobolevSpace(orders)
        )
        f = Coefficient(FunctionSpace(domain, element))
        if continuous:
            check_single_valued(f, domain, entity_dim)
        else:
            with multi_valued():
                check_single_valued(f, domain, entity_dim)


@entity_dims
def test_several_domains(entity_dim):
    """A multi-valued operator on several meshes is reported as multi-valued."""
    domain = Mesh(LagrangeElement(tetrahedron, 1, (3,)))
    other = Mesh(LagrangeElement(tetrahedron, 1, (3,)))
    u = Coefficient(FunctionSpace(domain, LagrangeElement(tetrahedron, 1)))
    g = Coefficient(FunctionSpace(other, LagrangeElement(tetrahedron, 1)))
    with multi_valued():
        check_single_valued(CellAvg(u * g), domain, entity_dim, complete_domains=[other])


def test_invalid_input():
    domain = Mesh(LagrangeElement(tetrahedron, 1, (3,)))
    u = Coefficient(FunctionSpace(domain, LagrangeElement(tetrahedron, 1)))
    with pytest.raises(TypeError, match="Expected an expression"):
        check_single_valued(u * dx, domain, 1)  # type: ignore[arg-type]
    for entity_dim in [-1, 4]:
        with pytest.raises(ValueError, match="not in"):
            check_single_valued(u, domain, entity_dim)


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
    check_single_valued(inner(u, v), domain, entity_dim)
    with multi_valued():
        check_single_valued(p * v[0], domain, entity_dim)
    with multi_valued():
        check_single_valued(grad(u)[0, 0] * v[0], domain, entity_dim)
    with multi_valued():
        check_single_valued(dot(w, w) * v[0], domain, entity_dim)


@entity_dims
def test_interpolate(entity_dim):
    """An interpolation needs an H1 target space and a single-valued operand."""
    domain = Mesh(LagrangeElement(tetrahedron, 1, (3,)))
    P1 = FunctionSpace(domain, LagrangeElement(tetrahedron, 1))
    P2 = FunctionSpace(domain, LagrangeElement(tetrahedron, 2))
    DG1 = FunctionSpace(domain, dg_element(tetrahedron, 1))
    u, v = Coefficient(P1), TestFunction(P1)
    check_single_valued(Interpolate(u, P2), domain, entity_dim)
    check_single_valued(Interpolate(v, P2), domain, entity_dim)
    with multi_valued():
        check_single_valued(Interpolate(u, DG1), domain, entity_dim)
    with multi_valued():
        check_single_valued(Interpolate(v, DG1), domain, entity_dim)
    with multi_valued():
        check_single_valued(Interpolate(grad(u)[0], P1), domain, entity_dim)
    # Contracting the dual slot gives a number, not a function
    with multi_valued():
        check_single_valued(Interpolate(u, Cofunction(P1.dual())), domain, entity_dim)


@entity_dims
def test_restriction(entity_dim):
    """A restriction of a single-valued function is single-valued."""
    domain = Mesh(LagrangeElement(tetrahedron, 1, (3,)))
    u = Coefficient(FunctionSpace(domain, LagrangeElement(tetrahedron, 1)))
    f = Coefficient(FunctionSpace(domain, dg_element(tetrahedron, 1)))
    check_single_valued(u("+"), domain, entity_dim)
    with multi_valued():
        check_single_valued(f("+"), domain, entity_dim)


@entity_dims
def test_external_operator_derivative(entity_dim):
    """The direction of a derivative of an external operator is in its argument slots."""
    domain = Mesh(LagrangeElement(tetrahedron, 1, (3,)))
    P1 = FunctionSpace(domain, LagrangeElement(tetrahedron, 1))
    DG1 = FunctionSpace(domain, dg_element(tetrahedron, 1))
    f = Coefficient(P1)
    N = ExternalOperator(f, function_space=P1)
    check_single_valued(N, domain, entity_dim)
    check_single_valued(
        derivative(N * dx, f, TestFunction(P1)).integrals()[0].integrand(), domain, entity_dim
    )
    with multi_valued():
        check_single_valued(
            derivative(N * dx, f, TestFunction(DG1)).integrals()[0].integrand(), domain, entity_dim
        )


@entity_dims
def test_real_function(entity_dim):
    """A function of a real space is constant over the domain."""
    domain = Mesh(LagrangeElement(tetrahedron, 1, (3,)))
    real = FiniteElement("Real", tetrahedron, 0, (), identity_pullback, HInf)
    check_single_valued(Coefficient(FunctionSpace(domain, real)), domain, entity_dim)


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
    check_single_valued(w[0], domain, entity_dim)
    with multi_valued():
        check_single_valued(w[1], domain, entity_dim)
    with multi_valued():
        check_single_valued(w, domain, entity_dim)
    # The second mesh is incomplete unless declared complete
    w_continuous = Coefficient(
        FunctionSpace(meshes, MixedElement([P1, P1], make_cell_sequence=True))
    )
    with multi_valued():
        check_single_valued(w_continuous, domain, entity_dim)
    check_single_valued(w_continuous, domain, entity_dim, complete_domains=[sub_domain])


def test_complete_domains():
    """Any quantity on another domain of higher dimension is multi-valued unless it is complete."""
    domain = Mesh(LagrangeElement(tetrahedron, 1, (3,)))
    sub_domain = Mesh(LagrangeElement(tetrahedron, 1, (3,)))
    P1 = FunctionSpace(domain, LagrangeElement(tetrahedron, 1))
    P1_sub = FunctionSpace(sub_domain, LagrangeElement(tetrahedron, 1))
    v, u = TestFunction(P1), Coefficient(P1)
    f = Coefficient(P1_sub)
    x_sub = SpatialCoordinate(sub_domain)
    for integrand in [
        f * v,
        x_sub[0] * v,
        Interpolate(v, P1_sub),
        u * Interpolate(u, P1_sub),
        ExternalOperator(u, function_space=P1_sub),
    ]:
        with multi_valued():
            check_single_valued(integrand, domain, 1)
        check_single_valued(integrand, domain, 1, complete_domains=[sub_domain])
    # Integrating over a submesh of a complete mesh
    with multi_valued():
        check_single_valued(u * f, sub_domain, 1)
    check_single_valued(u * f, sub_domain, 1, complete_domains=[domain])
    # A facet submesh need not have a cell on the cell an entity is evaluated in
    facet_domain = Mesh(LagrangeElement(triangle, 1, (3,)))
    h = Coefficient(FunctionSpace(facet_domain, LagrangeElement(triangle, 1)))
    with multi_valued():
        check_single_valued(h * v, domain, 1)
    check_single_valued(h * v, domain, 1, complete_domains=[facet_domain])


@pytest.mark.parametrize("integrand", [lambda f: f, lambda f: grad(f)[0]], ids=["function", "grad"])
def test_entity_mesh(integrand):
    """A mesh whose cells are the entities gives each entity one cell."""
    domain = Mesh(LagrangeElement(tetrahedron, 1, (3,)))
    edge_domain = Mesh(LagrangeElement(interval, 1, (3,)))
    f = Coefficient(FunctionSpace(edge_domain, dg_element(interval, 1)))
    check_single_valued(integrand(f), domain, 1)
    with multi_valued():
        check_single_valued(integrand(f), domain, 0)


def test_lower_dimensional_mesh():
    """A vertex mesh has two cells on an edge, so it is multi-valued on ridges."""
    domain = Mesh(LagrangeElement(tetrahedron, 1, (3,)))
    vertex_domain = Mesh(LagrangeElement(vertex, 1, (3,)))
    f = Coefficient(FunctionSpace(vertex_domain, LagrangeElement(vertex, 1)))
    check_single_valued(f, domain, 0)
    with multi_valued():
        check_single_valued(f, domain, 1)
