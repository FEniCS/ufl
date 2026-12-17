#
# Projection of the tangent C = 1 + u0^2 of the nonlinear Poisson
# equation onto piecewise constants.
#
from utils import FiniteElement, LagrangeElement

from ufl import (
    Coefficient,
    FunctionSpace,
    Mesh,
    TestFunction,
    TrialFunction,
    dx,
    triangle,
)
from ufl.pullback import identity_pullback
from ufl.sobolevspace import L2

cell = triangle
element = LagrangeElement(cell, 1)
DG = FiniteElement("Discontinuous Lagrange", cell, 0, (), identity_pullback, L2)
domain = Mesh(LagrangeElement(cell, 1, (2,)))
space = FunctionSpace(domain, element)
dg_space = FunctionSpace(domain, DG)

v = TestFunction(dg_space)
u = TrialFunction(dg_space)
u0 = Coefficient(space)

a = v * u * dx
L = v * (1.0 + u0**2) * dx
