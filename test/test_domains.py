"""Tests of domain language and attaching domains to forms."""

from collections.abc import Callable

import pytest
import utils  # noqa: F401
from mockobjects import MockMesh
from utils import FiniteElement, LagrangeElement, MixedElement

import ufl  # noqa: F401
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
    exterior_derivative,
    hexahedron,
    inner,
    interval,
    quadrilateral,
    split,
    tetrahedron,
    triangle,
)
from ufl.action import Action
from ufl.algorithms import compute_form_data, extract_arguments, extract_coefficients
from ufl.algorithms.apply_restrictions import apply_restrictions
from ufl.checks import is_scalar_constant_expression
from ufl.core.expr import Expr
from ufl.differentiation import ReferenceGrad
from ufl.domain import (
    AbstractDomain,
    collect_domains,
    extract_domains,
    extract_unique_domain,
    require_unique_domain,
)
from ufl.form import BaseForm, FormSum, ZeroBaseForm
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


def test_collect_domains_mixes_base_forms_and_exprs():
    """Operands are BaseForms or Exprs, their domains are joined and sorted."""
    element = LagrangeElement(triangle, 1)
    domain_a = Mesh(LagrangeElement(triangle, 1, (2,)), ufl_id=1)
    domain_b = Mesh(LagrangeElement(triangle, 1, (2,)), ufl_id=2)
    V_a = FunctionSpace(domain_a, element)
    V_b = FunctionSpace(domain_b, element)

    base_form = Matrix(V_a, V_a)
    expr = Coefficient(V_b) * Coefficient(V_a)
    assert not isinstance(expr, BaseForm)

    assert collect_domains((base_form,)) == (domain_a,)
    assert collect_domains((expr, base_form)) == (domain_a, domain_b)
    assert collect_domains(()) == ()


def test_require_unique_domain():
    mesh0, mesh1 = (Mesh(LagrangeElement(triangle, 1, (2,))) for _ in range(2))
    element = LagrangeElement(triangle, 1)
    f0, f1, free = (Coefficient(FunctionSpace(mesh, element)) for mesh in (mesh0, mesh1, None))

    assert require_unique_domain(f0) == mesh0
    assert extract_unique_domain(free) is None
    with pytest.raises(ValueError, match="with a domain"):
        require_unique_domain(free)
    with pytest.raises(ValueError, match="multiple domains"):
        require_unique_domain(f0 * f1)


def test_domain_is_required():
    """Functions that need a domain say so, when an expression has none."""
    element = LagrangeElement(triangle, 1)
    f = Coefficient(FunctionSpace(None, element))
    w = Coefficient(FunctionSpace(None, MixedElement([element, element])))
    for function, argument in [(exterior_derivative, f), (ReferenceGrad, f), (split, w)]:
        with pytest.raises(ValueError, match="with a domain"):
            function(argument)


def test_ufl_id():
    element = LagrangeElement(triangle, 1, (2,))
    first, second = Mesh(element), Mesh(element)
    assert second.ufl_id() > first.ufl_id()
    assert Mesh(element, ufl_id=second.ufl_id() + 10).ufl_id() == second.ufl_id() + 10
    assert Mesh(element).ufl_id() == second.ufl_id() + 11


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


def test_abstract_domain_queries_not_implemented():
    domain = AbstractDomain(2, 2)
    with pytest.raises(NotImplementedError):
        domain.ufl_cell()
    with pytest.raises(NotImplementedError):
        domain.ufl_coordinate_element()
    with pytest.raises(NotImplementedError):
        domain.is_piecewise_linear_simplex_domain()


def test_function_space_rejects_abstract_domain():
    with pytest.raises(ValueError, match="Expected non-abstract domain"):
        FunctionSpace(AbstractDomain(2, 2), LagrangeElement(triangle, 1))


def test_function_space_names():
    """The primal and the dual space have different hash and signature data."""
    mesh = Mesh(LagrangeElement(triangle, 1, (2,)))
    V = FunctionSpace(mesh, LagrangeElement(triangle, 1))
    for space, name in [(V, "FunctionSpace"), (V.dual(), "DualSpace")]:
        assert space._ufl_hash_data_()[0] == name
        assert space._ufl_signature_data_({mesh: 0})[0] == name
