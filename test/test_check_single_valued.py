"""Tests of check_single_valued."""

import pytest
from utils import FiniteElement, LagrangeElement, MixedElement

from ufl import (
    CellDiameter,
    Coefficient,
    FacetNormal,
    FunctionSpace,
    Jacobian,
    Mesh,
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
)
from ufl.algorithms import check_single_valued
from ufl.core.interpolate import Interpolate
from ufl.pullback import identity_pullback
from ufl.sobolevspace import L2

cell = tetrahedron
domain = Mesh(LagrangeElement(cell, 1, (3,)))
edge_domain = Mesh(LagrangeElement(interval, 1, (3,)))
sub_domain = Mesh(LagrangeElement(cell, 1, (3,)))

P1 = FunctionSpace(domain, LagrangeElement(cell, 1))
P2 = FunctionSpace(domain, LagrangeElement(cell, 2))
DG0_element = FiniteElement("Discontinuous Lagrange", cell, 0, (), identity_pullback, L2)
DG1 = FunctionSpace(
    domain, FiniteElement("Discontinuous Lagrange", cell, 1, (), identity_pullback, L2)
)
DG_edge = FunctionSpace(
    edge_domain, FiniteElement("Discontinuous Lagrange", interval, 1, (), identity_pullback, L2)
)
P1_sub = FunctionSpace(sub_domain, LagrangeElement(cell, 1))
W = FunctionSpace(domain, MixedElement([LagrangeElement(cell, 2, (3,)), DG0_element]))

u, v = Coefficient(P1), TestFunction(P1)
w = Coefficient(W)
uw, pw = split(w)
vw, _ = TestFunctions(W)
x = SpatialCoordinate(domain)

single_valued = {
    "P1": lambda: u * v,
    "x": lambda: x[0] * v,
    "derivative": lambda: derivative(u**2 * dx, u, v).integrals()[0].integrand(),
    "mixed P2 part": lambda: inner(uw, vw),
    "interpolate P1 into P2": lambda: Interpolate(u, P2) * v,
    "P1 on submesh": lambda: Coefficient(P1_sub) * v,
}
multi_valued = {
    "grad(P1)": lambda: grad(u)[0] * v,
    "div(grad(P1))": lambda: div(grad(u)) * v,
    "grad of argument": lambda: grad(v)[0],
    "CellDiameter": lambda: CellDiameter(domain) * v,
    "FacetNormal": lambda: FacetNormal(domain)[0] * v,
    "Jacobian": lambda: Jacobian(domain)[0, 0] * v,
    "DG coefficient": lambda: Coefficient(DG1) * v,
    "DG argument": lambda: TestFunction(DG1),
    "mixed DG0 part": lambda: pw * vw[0],
    "grad of mixed P2 part": lambda: grad(uw)[0, 0] * vw[0],
    "whole mixed": lambda: dot(w, w) * vw[0],
    "interpolate P1 into DG1": lambda: Interpolate(u, DG1) * v,
    "interpolate grad(P1) into P1": lambda: Interpolate(grad(u)[0], P1) * v,
}


@pytest.mark.parametrize("entity_dim", [1, 0], ids=["ridge", "peak"])
@pytest.mark.parametrize("expression", single_valued.values(), ids=single_valued.keys())
def test_single_valued(expression, entity_dim):
    check_single_valued(expression(), entity_dim)


@pytest.mark.parametrize("entity_dim", [1, 0], ids=["ridge", "peak"])
@pytest.mark.parametrize("expression", multi_valued.values(), ids=multi_valued.keys())
def test_multi_valued(expression, entity_dim):
    with pytest.raises(ValueError, match="not single-valued on the integration entities"):
        check_single_valued(expression(), entity_dim)


def test_partial_domain():
    f = Coefficient(P1_sub)
    check_single_valued(f * v, 1)
    with pytest.raises(ValueError, match="not single-valued on the integration entities"):
        check_single_valued(f * v, 1, partial_domains=[sub_domain])
    with pytest.raises(ValueError, match="not single-valued on the integration entities"):
        check_single_valued(SpatialCoordinate(sub_domain)[0] * v, 1, partial_domains=[sub_domain])
    # The integration domain is not partial when another domain is
    check_single_valued(u * v, 1, partial_domains=[sub_domain])


def test_entity_mesh():
    """Functions on a mesh whose cells are the entities have one value there."""
    f = Coefficient(DG_edge)
    for expression in (f * v, grad(f)[0] * v):
        check_single_valued(expression, 1)
        with pytest.raises(ValueError, match="not single-valued on the integration entities"):
            check_single_valued(expression, 0)
