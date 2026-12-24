#
# Linearised nonlinear Poisson equation, -div((1 + u^2) grad(u)) = f,
# with the tangent C = 1 + u0^2 and the flux sig0 = (1 + u0^2) grad(u0)
# given as piecewise constant coefficients.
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
    i,
    triangle,
)
from ufl.pullback import identity_pullback
from ufl.sobolevspace import L2

cell = triangle
element = LagrangeElement(cell, 1)
DG = FiniteElement("Discontinuous Lagrange", cell, 0, (), identity_pullback, L2)
DGv = FiniteElement("Discontinuous Lagrange", cell, 0, (2,), identity_pullback, L2)
domain = Mesh(LagrangeElement(cell, 1, (2,)))
space = FunctionSpace(domain, element)
dg_space = FunctionSpace(domain, DG)
dgv_space = FunctionSpace(domain, DGv)

v = TestFunction(space)
u = TrialFunction(space)
u0 = Coefficient(space)
C = Coefficient(dg_space)
sig0 = Coefficient(dgv_space)
f = Coefficient(space)

a = v.dx(i) * C * u.dx(i) * dx + v.dx(i) * 2 * u0 * u * u0.dx(i) * dx
L = v * f * dx - dot(grad(v), sig0) * dx
