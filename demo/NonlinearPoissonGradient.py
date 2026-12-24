#
# Projection of the flux sig0 = (1 + u0^2) grad(u0) of the nonlinear
# Poisson equation onto vector-valued piecewise constants.
#
from utils import FiniteElement, LagrangeElement

from ufl import (
    Coefficient,
    FunctionSpace,
    Mesh,
    TestFunction,
    TrialFunction,
    dot,
    dx,
    grad,
    triangle,
)
from ufl.pullback import identity_pullback
from ufl.sobolevspace import L2

cell = triangle
element = LagrangeElement(cell, 1)
DGv = FiniteElement("Discontinuous Lagrange", cell, 0, (2,), identity_pullback, L2)
domain = Mesh(LagrangeElement(cell, 1, (2,)))
space = FunctionSpace(domain, element)
dgv_space = FunctionSpace(domain, DGv)

v = TestFunction(dgv_space)
u = TrialFunction(dgv_space)
u0 = Coefficient(space)

a = dot(v, u) * dx
L = dot(v, (1.0 + u0**2) * grad(u0)) * dx
