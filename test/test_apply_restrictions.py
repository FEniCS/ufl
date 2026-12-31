import pytest
from utils import FiniteElement, LagrangeElement

from ufl import (
    Coefficient,
    FacetNormal,
    FunctionSpace,
    Mesh,
    SpatialCoordinate,
    as_tensor,
    dS,
    dx,
    grad,
    i,
    interval,
    triangle,
)
from ufl.algorithms import compute_form_data, validate_form
from ufl.algorithms.apply_restrictions import apply_restrictions
from ufl.algorithms.renumbering import renumber_indices
from ufl.core.interpolate import Interpolate
from ufl.pullback import identity_pullback
from ufl.sobolevspace import L2


def test_apply_restrictions():
    cell = triangle
    V0 = FiniteElement("Discontinuous Lagrange", cell, 0, (), identity_pullback, L2)
    V1 = LagrangeElement(cell, 1)
    V2 = LagrangeElement(cell, 2)

    domain = Mesh(LagrangeElement(cell, 1, (2,)))
    v0_space = FunctionSpace(domain, V0)
    v1_space = FunctionSpace(domain, V1)
    v2_space = FunctionSpace(domain, V2)

    f0 = Coefficient(v0_space)
    f = Coefficient(v1_space)
    g = Coefficient(v2_space)
    n = FacetNormal(domain)
    x = SpatialCoordinate(domain)

    with pytest.raises(BaseException) as _:
        apply_restrictions(f0, default_restrictions={domain: "+"})
    with pytest.raises(BaseException) as _:
        apply_restrictions(grad(f), default_restrictions={domain: "+"})
    with pytest.raises(BaseException) as _:
        apply_restrictions(n, default_restrictions={domain: "+"})

    # Continuous function gets default restriction if none
    # provided otherwise the user choice is respected
    assert apply_restrictions(f, default_restrictions={domain: "+"}) == f("+")
    assert apply_restrictions(f("-"), default_restrictions={domain: "+"}) == f("-")
    interpolation = Interpolate(f, v2_space)
    assert apply_restrictions(interpolation, default_restrictions={domain: "+"}) == interpolation(
        "+"
    )
    discontinuous_interpolation = Interpolate(f, v0_space)
    with pytest.raises(BaseException):
        apply_restrictions(discontinuous_interpolation, default_restrictions={domain: "+"})
    assert apply_restrictions(f("+"), default_restrictions={domain: "+"}) == f("+")

    # Propagation to terminals
    assert apply_restrictions((f + f0)("+"), default_restrictions={domain: "+"}) == f("+") + f0("+")

    # Propagation stops at grad
    assert apply_restrictions(grad(f)("-"), default_restrictions={domain: "+"}) == grad(f)("-")
    assert (
        apply_restrictions((grad(f) ** 2)("+"), default_restrictions={domain: "+"})
        == grad(f)("+") ** 2
    )
    assert apply_restrictions((grad(f) + grad(g))("-"), default_restrictions={domain: "+"}) == (
        grad(f)("-") + grad(g)("-")
    )

    # x is the same from both sides but computed from one of them
    assert apply_restrictions(x, default_restrictions={domain: "+"}) == x("+")

    # n on a linear mesh is opposite pointing from the other side
    assert apply_restrictions(n("+"), default_restrictions={domain: "+"}) == n("+")
    assert renumber_indices(
        apply_restrictions(n("-"), default_restrictions={domain: "+"})
    ) == renumber_indices(as_tensor(-1 * n("+")[i], i))
    # This would be nicer, but -f is translated to -1*f which is
    # translated to as_tensor(-1*f[i], i). assert
    # apply_restrictions(n('-'), default_restrictions={domain: '+'}) == -n('+')


@pytest.mark.parametrize("side", ["+", "-"])
def test_restrict_interpolation_into_facet_mesh(side):
    cells = Mesh(LagrangeElement(triangle, 1, (2,)))
    facets = Mesh(LagrangeElement(interval, 1, (2,)))
    source = FunctionSpace(cells, LagrangeElement(triangle, 2))
    target = FunctionSpace(facets, LagrangeElement(interval, 2))
    x = SpatialCoordinate(cells)
    interpolation = Interpolate(Coefficient(source) * (1 + x[1]), target)
    integrand = interpolation(side) * (1 + x[0])

    compute_form_data(integrand * dS(domain=cells), do_apply_restrictions=True)

    measure = dS(domain=cells, intersect_measures=(dx(domain=facets),))
    with pytest.raises(ValueError, match="Inconsistent restrictions"):
        compute_form_data(integrand * measure, do_apply_restrictions=True)


def test_validate_form_restricted_integrand():
    domain = Mesh(LagrangeElement(triangle, 1, (2,)))
    u = Coefficient(FunctionSpace(domain, LagrangeElement(triangle, 1)))

    validate_form(u("+") * dS)
    with pytest.raises(ValueError, match="only allowed for interior facet integrals"):
        validate_form(u("+") * dx)
    with pytest.raises(ValueError, match="must be restricted in interior facet integrals"):
        validate_form(u * dS)
