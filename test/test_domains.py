"""Tests of domain language and attaching domains to forms."""

from collections.abc import Callable

import pytest
import utils  # noqa: F401
from mockobjects import MockMesh
from utils import FiniteElement, LagrangeElement, RealElement

import ufl
from ufl import (
    Cell,
    Coefficient,
    Cofunction,
    Constant,
    FacetNormal,
    FunctionSpace,
    Matrix,
    Mesh,
    TestFunction,
    TrialFunction,
    action,
    dS,
    ds,
    dx,
    hexahedron,
    inner,
    interval,
    quadrilateral,
    tetrahedron,
    triangle,
)
from ufl.action import Action
from ufl.algorithms import compute_form_data, extract_arguments, extract_coefficients
from ufl.algorithms.apply_restrictions import apply_restrictions
from ufl.checks import is_scalar_constant_expression
from ufl.core.expr import Expr
from ufl.domain import extract_domains
from ufl.form import FormSum, ZeroBaseForm
from ufl.pullback import (
    IdentityPullback,  # noqa: F401
    identity_pullback,
)
from ufl.sobolevspace import H1

all_cells = (interval, triangle, tetrahedron, quadrilateral, hexahedron)


def test_construct_domains_from_cells():
    for cell in all_cells:
        d = cell.topological_dimension
        Mesh(LagrangeElement(cell, 1, (d,)))


def test_construct_domains_with_names():
    for cell in all_cells:
        d = cell.topological_dimension
        e = LagrangeElement(cell, 1, (d,))
        D2 = Mesh(e, ufl_id=2)
        D3 = Mesh(e, ufl_id=3)
        D3b = Mesh(e, ufl_id=3)
        assert D2 != D3
        assert D3 == D3b


def test_domains_sort_by_name():
    # This ordering is rather arbitrary, but at least this shows sorting is
    # working
    domains1 = [
        Mesh(
            LagrangeElement(cell, 1, (cell.topological_dimension,)),
            ufl_id=hash(cell.cellname),
        )
        for cell in all_cells
    ]
    domains2 = [
        Mesh(
            LagrangeElement(cell, 1, (cell.topological_dimension,)),
            ufl_id=hash(cell.cellname),
        )
        for cell in sorted(all_cells)
    ]
    sdomains = sorted(domains1, key=lambda D: (D.topological_dimension, D.ufl_cell(), D.ufl_id()))
    assert sdomains != domains1
    assert sdomains == domains2


def test_topdomain_creation():
    D = Mesh(LagrangeElement(interval, 1, (1,)))
    assert D.geometric_dimension == 1
    D = Mesh(LagrangeElement(triangle, 1, (2,)))
    assert D.geometric_dimension == 2
    D = Mesh(LagrangeElement(tetrahedron, 1, (3,)))
    assert D.geometric_dimension == 3


def test_cell_legacy_case():
    # Passing cell like old code does
    D = Mesh(LagrangeElement(triangle, 1, (2,)))

    V = LagrangeElement(triangle, 1)
    f = Coefficient(FunctionSpace(D, V))
    assert f.ufl_domains() == (D,)

    M = f * dx
    assert M.ufl_domains() == (D,)


def test_simple_domain_case():
    # Creating domain from just cell with label like new dolfin will do
    D = Mesh(LagrangeElement(triangle, 1, (2,)), ufl_id=3)

    V = FunctionSpace(D, LagrangeElement(D.ufl_cell(), 1))
    f = Coefficient(V)
    assert f.ufl_domains() == (D,)

    M = f * dx
    assert M.ufl_domains() == (D,)


@pytest.mark.parametrize("terminal", [Coefficient, TrialFunction])
def test_form_with_domain_free_terminal(
    terminal: Callable[[FunctionSpace], Expr],
) -> None:
    """A domain-free coefficient or argument adds no mesh to a form."""
    domain = Mesh(LagrangeElement(triangle, 1, (2,)))
    V = FunctionSpace(domain, LagrangeElement(triangle, 1))
    P = FunctionSpace(None, LagrangeElement(triangle, 0))
    parameter = terminal(P)
    form = parameter * TestFunction(V) * dx

    assert extract_domains(form) == (domain,)
    assert form.domain_numbering() == {domain: 0}
    assert isinstance(form.signature(), str)


def test_creating_domains_with_coordinate_fields():  # FIXME: Rewrite for new approach
    # Definition of higher order domain, element, coefficient, form

    # Mesh with P2 representation of coordinates
    cell = triangle
    P2 = LagrangeElement(cell, 2, (2,))
    domain = Mesh(P2)

    # Piecewise linear function space over quadratic mesh
    element = LagrangeElement(cell, 1)
    V = FunctionSpace(domain, element)

    f = Coefficient(V)
    M = f * dx
    assert f.ufl_domains() == (domain,)
    assert M.ufl_domains() == (domain,)

    # Test the gymnastics that dolfin will have to go through
    domain2 = Mesh(P2, ufl_id=domain.ufl_id())
    V2 = FunctionSpace(domain2, eval(repr(V.ufl_element())))
    f2 = Coefficient(V2, count=f.count())
    assert f == f2
    assert domain == domain2
    assert V == V2


def test_join_geometric_domains_with_nonspatial_domain() -> None:
    from ufl.domain import join_domains, join_geometric_domains

    mesh = Mesh(LagrangeElement(triangle, 1, (2,)))
    domain = ufl.NonSpatialDomain()

    assert join_domains is join_geometric_domains
    assert join_geometric_domains([domain]) == set()
    assert join_geometric_domains([mesh, domain]) == {mesh}
    assert join_geometric_domains([domain, mesh, domain]) == {mesh}


def test_join_domains():
    from ufl.domain import join_domains

    mesh7 = MockMesh(7)
    mesh8 = MockMesh(8)
    triangle = Cell("triangle")
    xa = LagrangeElement(triangle, 1, (2,))
    xb = LagrangeElement(triangle, 1, (2,))

    # Equal domains are joined
    assert 1 == len(
        join_domains(
            [
                Mesh(LagrangeElement(triangle, 1, (2,)), ufl_id=7),
                Mesh(LagrangeElement(triangle, 1, (2,)), ufl_id=7),
            ]
        )
    )
    assert 1 == len(
        join_domains(
            [
                Mesh(
                    LagrangeElement(triangle, 1, (2,)),
                    ufl_id=7,
                    cargo=mesh7,
                ),
                Mesh(
                    LagrangeElement(triangle, 1, (2,)),
                    ufl_id=7,
                    cargo=mesh7,
                ),
            ]
        )
    )
    assert 1 == len(join_domains([Mesh(xa, ufl_id=3), Mesh(xa, ufl_id=3)]))

    # Different domains are not joined
    assert 2 == len(
        join_domains(
            [
                Mesh(LagrangeElement(triangle, 1, (2,))),
                Mesh(LagrangeElement(triangle, 1, (2,))),
            ]
        )
    )
    assert 2 == len(
        join_domains(
            [
                Mesh(LagrangeElement(triangle, 1, (2,)), ufl_id=7),
                Mesh(LagrangeElement(triangle, 1, (2,)), ufl_id=8),
            ]
        )
    )
    assert 2 == len(
        join_domains(
            [
                Mesh(LagrangeElement(triangle, 1, (2,)), ufl_id=7),
                Mesh(
                    LagrangeElement(quadrilateral, 1, (2,)),
                    ufl_id=8,
                ),
            ]
        )
    )
    assert 2 == len(join_domains([Mesh(xa, ufl_id=7), Mesh(xa, ufl_id=8)]))
    assert 2 == len(join_domains([Mesh(xa), Mesh(xb)]))

    # Incompatible coordinates require labeling
    xc = Coefficient(
        FunctionSpace(
            Mesh(LagrangeElement(triangle, 1, (2,))),
            LagrangeElement(triangle, 1, (2,)),
        )
    )
    xd = Coefficient(
        FunctionSpace(
            Mesh(LagrangeElement(triangle, 1, (2,))),
            LagrangeElement(triangle, 1, (2,)),
        )
    )
    with pytest.raises(BaseException):
        join_domains([Mesh(xc), Mesh(xd)])

    # Incompatible data is checked if and only if the domains are the same
    assert 2 == len(
        join_domains(
            [
                Mesh(
                    LagrangeElement(triangle, 1, (2,)),
                    ufl_id=7,
                    cargo=mesh7,
                ),
                Mesh(
                    LagrangeElement(triangle, 1, (2,)),
                    ufl_id=8,
                    cargo=mesh8,
                ),
            ]
        )
    )
    assert 2 == len(
        join_domains(
            [
                Mesh(
                    LagrangeElement(triangle, 1, (2,)),
                    ufl_id=7,
                    cargo=mesh7,
                ),
                Mesh(
                    LagrangeElement(quadrilateral, 1, (2,)),
                    ufl_id=8,
                    cargo=mesh8,
                ),
            ]
        )
    )
    # Geometric dimensions must match
    with pytest.raises(BaseException):
        join_domains(
            [
                Mesh(LagrangeElement(triangle, 1, (2,))),
                Mesh(LagrangeElement(triangle, 1, (3,))),
            ]
        )
    with pytest.raises(BaseException):
        join_domains(
            [
                Mesh(
                    LagrangeElement(triangle, 1, (2,)),
                    ufl_id=7,
                    cargo=mesh7,
                ),
                Mesh(
                    LagrangeElement(triangle, 1, (3,)),
                    ufl_id=8,
                    cargo=mesh8,
                ),
            ]
        )
    # Cargo and mesh ids must match
    with pytest.raises(BaseException):
        Mesh(
            LagrangeElement(triangle, 1, (2,)),
            ufl_id=7,
            cargo=mesh8,
        )

    # Nones are removed
    assert 2 == len(
        join_domains(
            [
                None,
                Mesh(LagrangeElement(triangle, 1, (2,)), ufl_id=3),
                None,
                Mesh(LagrangeElement(triangle, 1, (2,)), ufl_id=3),
                None,
                Mesh(LagrangeElement(triangle, 1, (2,)), ufl_id=4),
            ]
        )
    )
    assert 2 == len(
        join_domains(
            [
                Mesh(LagrangeElement(triangle, 1, (2,)), ufl_id=7),
                None,
                Mesh(
                    LagrangeElement(quadrilateral, 1, (2,)),
                    ufl_id=8,
                ),
            ]
        )
    )
    assert None not in join_domains(
        [
            Mesh(LagrangeElement(triangle, 1, (3,)), ufl_id=7),
            None,
            Mesh(LagrangeElement(tetrahedron, 1, (3,)), ufl_id=8),
        ]
    )


def test_everywhere_integrals_with_backwards_compatibility():
    D = Mesh(LagrangeElement(triangle, 1, (2,)))

    V = FunctionSpace(D, LagrangeElement(triangle, 1))
    f = Coefficient(V)

    a = f * dx
    (ida,) = compute_form_data(a).integral_data

    # Check some integral data
    assert ida.integral_type == "cell"
    assert len(ida.subdomain_id) == 1
    assert ida.subdomain_id[0] == "otherwise"
    assert ida.metadata == {}

    # Integrands are not equal because of renumbering
    itg1 = ida.integrals[0].integrand()
    itg2 = a.integrals()[0].integrand()
    assert type(itg1) is type(itg2)
    assert itg1.ufl_element() == itg2.ufl_element()


def test_merge_sort_integral_data():
    D = Mesh(LagrangeElement(triangle, 1, (2,)))

    V = FunctionSpace(D, FiniteElement("CG", triangle, 1, (), identity_pullback, H1))

    u = Coefficient(V)
    c = Constant(D)
    a = c * dS((2, 4)) + u * dx + u * ds + 2 * u * dx(3) + 2 * c * dS + 2 * u * dx((1, 4))
    form_data = compute_form_data(a, do_append_everywhere_integrals=False).integral_data
    assert len(form_data) == 5

    # Check some integral data
    assert form_data[0].integral_type == "cell"
    assert len(form_data[0].subdomain_id) == 1
    assert form_data[0].subdomain_id[0] == "otherwise"
    assert form_data[0].metadata == {}

    assert form_data[1].integral_type == "cell"
    assert len(form_data[1].subdomain_id) == 3
    assert form_data[1].subdomain_id[0] == 1
    assert form_data[1].subdomain_id[1] == 3
    assert form_data[1].subdomain_id[2] == 4
    assert form_data[1].metadata == {}

    assert form_data[2].integral_type == "exterior_facet"
    assert len(form_data[2].subdomain_id) == 1
    assert form_data[2].subdomain_id[0] == "otherwise"
    assert form_data[2].metadata == {}

    assert form_data[3].integral_type == "interior_facet"
    assert len(form_data[3].subdomain_id) == 1
    assert form_data[3].subdomain_id[0] == "otherwise"
    assert form_data[3].metadata == {}

    assert form_data[4].integral_type == "interior_facet"
    assert len(form_data[4].subdomain_id) == 2
    assert form_data[4].subdomain_id[0] == 2
    assert form_data[4].subdomain_id[1] == 4
    assert form_data[4].metadata == {}


def test_extract_domains():
    "Test that the domains are extracted properly from a mixed-domain expression"

    # Create domains of different topological dimensions
    gdim = 2
    cell_type_0 = triangle
    cell_type_1 = interval
    dom_0 = Mesh(LagrangeElement(cell_type_0, 1, (gdim,)))
    dom_1 = Mesh(LagrangeElement(cell_type_1, 1, (gdim,)))

    # Define some finite element spaces
    k = 1
    ele_type = "Lagrange"
    ele_0 = FiniteElement(ele_type, cell_type_0, k, (), identity_pullback, H1)
    ele_1 = FiniteElement(ele_type, cell_type_1, k, (), identity_pullback, H1)

    V_0 = FunctionSpace(dom_0, ele_0)
    V_1 = FunctionSpace(dom_1, ele_1)

    # Create test and trial functions
    u = TrialFunction(V_0)
    v = TestFunction(V_1)

    # Create a mixed-domain expression
    expr = u * v

    domains = extract_domains(expr)

    assert domains[0] == dom_1
    assert domains[1] == dom_0


def test_extract_domains_base_form():
    # extract_domains previously only special-cased Form and Integral, and
    # fell back to walking expr as an Expr tree of Arguments/Coefficients
    # otherwise. That crashes on a BaseForm with no such tree (e.g. a bare
    # ZeroBaseForm, or a FormSum mixing a Form with a Cofunction).
    cell = triangle
    domain = Mesh(LagrangeElement(cell, 1, (2,)))
    element = FiniteElement("Lagrange", cell, 1, (), identity_pullback, H1)
    V = FunctionSpace(domain, element)
    u = TrialFunction(V)
    v = TestFunction(V)

    assert extract_domains(ZeroBaseForm((v,))) == (domain,)

    a = inner(u, v) * dx
    L = Cofunction(V.dual())
    residual = action(a, Coefficient(V)) - L
    assert extract_domains(residual) == (domain,)


def test_extract_domains_nested_base_form():
    # Nested BaseForm composition, e.g. Action(Action(Matrix, Coefficient),
    # Coefficient) reached through a FormSum, exercises recursion through
    # iter_expressions rather than a single level of unwrapping.
    cell = triangle
    domain = Mesh(LagrangeElement(cell, 1, (2,)))
    element = FiniteElement("Lagrange", cell, 1, (), identity_pullback, H1)
    V = FunctionSpace(domain, element)

    A = Matrix(V, V)
    f = Coefficient(V)
    g = Coefficient(V)
    h = Coefficient(V)

    outer_action = action(action(A, f), g)
    assert isinstance(outer_action, Action)
    assert isinstance(outer_action.left(), Action)

    outer_action2 = action(action(A, h), f)

    fs = FormSum((outer_action, 1.0), (outer_action2, -1.0))

    assert extract_domains(fs) == (domain,)
    assert extract_arguments(fs) == []
    assert set(extract_coefficients(fs)) == {f, g, h}


def test_no_embedded_superdegree():
    """An element outside of every Lagrange space has the embedded superdegree None."""

    class RationalElement(FiniteElement):
        embedded_superdegree = None

    def element(shape):
        return RationalElement("Rational", triangle, 1, shape, identity_pullback, H1)

    domain = Mesh(LagrangeElement(triangle, 1, (2,)))
    assert not is_scalar_constant_expression(Coefficient(FunctionSpace(domain, element(()))))

    domain = Mesh(element((2,)))
    assert not domain.is_piecewise_linear_simplex_domain()
    n = FacetNormal(domain)
    assert not n.is_cellwise_constant()
    # Not rewritten to -n("+"), as for an affine mesh
    assert apply_restrictions(n("-")) == n("-")


@pytest.mark.parametrize("shape", [(), (3,), (2, 2)])
def test_nonspatial_coefficient_on_different_meshes(shape):
    domain = ufl.NonSpatialDomain()
    assert isinstance(domain, ufl.AbstractDomain)
    assert not isinstance(domain, ufl.AbstractGeometricDomain)
    element = RealElement(ufl.vertex, shape)
    space = FunctionSpace(domain, element)
    theta = Coefficient(space)
    h = Coefficient(space)
    assert space == FunctionSpace(domain, element)
    assert space != FunctionSpace(ufl.NonSpatialDomain(), element)
    assert not extract_domains(theta)

    for cell in (interval, triangle):
        mesh = Mesh(LagrangeElement(cell, 1, (cell.topological_dimension,)))
        assert isinstance(mesh, ufl.AbstractGeometricDomain)
        u = Coefficient(FunctionSpace(mesh, LagrangeElement(cell, 1)))
        component = (0,) * len(shape)
        value = theta[component] if shape else theta
        objective = value * u * dx
        dj = ufl.algorithms.expand_derivatives(ufl.derivative(objective, theta))
        assert objective.ufl_domains() == dj.ufl_domains() == (mesh,)
        assert dj.arguments()[0].ufl_function_space() == space
        assert action(dj, h).equals((h[component] if shape else h) * u * dx)
        assert objective.signature()
        assert compute_form_data(objective).rank == 0
        assert compute_form_data(dj).rank == 1

    with pytest.raises(ValueError, match="geometric domain"):
        dx(domain)
    with pytest.raises(ValueError, match="geometric domain"):
        ufl.SpatialCoordinate(domain)
    spatial_element = LagrangeElement(triangle, 1)
    with pytest.raises(ValueError, match="without a mesh") as exc:
        FunctionSpace(domain, spatial_element)
    assert str(spatial_element) in str(exc.value)


def test_as_domain():
    from ufl.domain import as_domain

    mesh = Mesh(LagrangeElement(triangle, 1, (2,)))
    domain = ufl.NonSpatialDomain()
    V = FunctionSpace(mesh, LagrangeElement(triangle, 1))
    Q = FunctionSpace(domain, RealElement(ufl.vertex))
    assert as_domain(domain) is domain
    assert as_domain(ufl.MeshSequence((mesh, mesh))) is mesh
    assert as_domain(Coefficient(V)) is mesh
    assert as_domain(V) is mesh
    assert as_domain(Q) is domain
    assert as_domain(Coefficient(Q)) is None


def test_nonspatial_component_element():
    from ufl.algorithms.analysis import extract_component_element

    scalar = RealElement(ufl.vertex)
    vector = FiniteElement(
        "Real", ufl.vertex, 0, (2,), identity_pullback, ufl.HInf, [scalar, scalar]
    )
    Q = FunctionSpace(ufl.NonSpatialDomain(), vector)
    assert extract_component_element(vector, Q.ufl_domain(), 1) == scalar
    assert ufl.algorithms.estimate_total_polynomial_degree(Coefficient(Q)[1]) == 0


@pytest.mark.parametrize("field_first", [True, False])
def test_mixed_space_with_nonspatial_multiplier(field_first):
    mesh = Mesh(LagrangeElement(triangle, 1, (2,)))
    V = FunctionSpace(mesh, LagrangeElement(triangle, 1))
    Q = FunctionSpace(ufl.NonSpatialDomain(), RealElement(ufl.vertex))
    W = ufl.MixedFunctionSpace(V, Q) if field_first else ufl.MixedFunctionSpace(Q, V)
    field, multiplier = (0, 1) if field_first else (1, 0)
    trial, test = ufl.TrialFunctions(W), ufl.TestFunctions(W)
    u, p = trial[field], trial[multiplier]
    v, q = test[field], test[multiplier]
    # The multiplier constrains the integral of the field on the mesh.
    a = (u * v + p * v + u * q) * dx(mesh)
    for i, j in ((field, multiplier), (multiplier, field)):
        block = ufl.extract_blocks(a, i, j)
        assert block.arguments() == (test[i], trial[j])
        assert block.ufl_domains() == (mesh,)
        assert compute_form_data(block).rank == 2


def test_sum_nonspatial_forms_on_different_dimensions():
    space = FunctionSpace(ufl.NonSpatialDomain(), RealElement(ufl.vertex))
    theta = Coefficient(space)
    meshes = tuple(
        Mesh(LagrangeElement(c, 1, (c.topological_dimension,))) for c in (interval, triangle)
    )
    loss = sum(theta**2 * dx(m) for m in meshes)
    gradient = ufl.algorithms.expand_derivatives(ufl.derivative(loss, theta))
    assert loss.ufl_domains() == gradient.ufl_domains() == meshes
    assert gradient.arguments()[0].ufl_function_space() == space
    with pytest.raises(ValueError, match="different geometric dimensions"):
        (ufl.SpatialCoordinate(meshes[0])[0] * dx(meshes[1])).ufl_domains()
