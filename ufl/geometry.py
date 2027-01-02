"""Types for representing symbolic expressions for geometric quantities."""

# Copyright (C) 2008-2016 Martin Sandve Alnæs
#
# This file is part of UFL (https://www.fenicsproject.org)
#
# SPDX-License-Identifier:    LGPL-3.0-or-later

from collections.abc import Hashable, Mapping
from typing import Any

from ufl.core.expr import Expr
from ufl.core.multiindex import Index
from ufl.core.terminal import Terminal
from ufl.core.ufl_type import ufl_type
from ufl.domain import AbstractDomain, MeshSequence, as_domain
from ufl.sobolevspace import H1
from ufl.utils.stacks import StackDict

"""
Possible coordinate bootstrapping:

Xf = Xf[q]
    FacetCoordinate = quadrature point on facet (ds,dS)

X = X[q]
    CellCoordinate = quadrature point on cell (dx)

x = x[q]
    SpatialCoordinate = quadrature point from input array (interface integrals)

Xe = Xe[q]
    RidgeCoordinate = quadrature point on ridge (dr)

Jacobians of mappings between coordinates:

Jcf = dX/dXf = grad_Xf X(Xf)
    CellFacetJacobian

Jxc = dx/dX = grad_X x(X)
    Jacobian

Jxf = dx/dXf = grad_Xf x(Xf)  =  Jxc Jcf = dx/dX dX/dXf = grad_X x(X) grad_Xf X(Xf)
    FacetJacobian = Jacobian * CellFacetJacobian

Jcr = dX/dXe = grad_Xe X(Xe)
    CellRidgeJacobian

Jfe = dXf/dXe = grad_Xe Xf(Xe)
    FacetRidgeJacobian

Jxe = dx/dXe = grad_Xe x(Xe) = Jxc Jcr = dx/dX dX/dXe =  grad_X x(X) grad_Xe X(Xe)
    RidgeJacobian = Jacobian * CellRidgeJacobian
# NOTE : Jxe could also be defined from CellFacetJacobian and FacetRidgeJacobian
# Jxe(v2) =  dx/dXe = grad_Xe x(Xe) = Jxc Jcf Jfe = dx/dX dX/dXf dXf/dXe
# = grad_X x(X) grad_Xf X(Xf) grad_Xe Xf(Xe)
#    RidgeJacobian = Jacobian * CellFacetJacobian * FacetRidgeJacobian

Possible computation of X from Xf:

X = Jcf Xf + X0f
    CellCoordinate = CellFacetJacobian * FacetCoordinate + CellFacetOrigin

Possible computation of X and Xf from Xe:

X = Jcr Xe + X0e
    CellCoordinate = CellRidgeJacobian * RidgeCoordinate + CellRidgeOrigin

Xf = Jfe Xe + X0e and X = Jcf (Jfe Xe + X0e) + X0f
    FacetCoordinate = FacetRidgeJacobian * RidgeCoordinate + CellRidgeOrigin

Possible computation of x from X:

x = f(X)
    SpatialCoordinate = sum_k xdofs_k * xphi_k(X)

x = Jxc X + x0
    SpatialCoordinate = Jacobian * CellCoordinate + CellOrigin


Possible computation of x from Xf:

x = x(X(Xf))

x = Jxf Xf + x0f
    SpatialCoordinate = FacetJacobian * FacetCoordinate + FacetOrigin

Possible computation of x from Xe:

x = x(X(Xe)) = Jxe Xe + x0e
    SpatialCoordinate = RidgeJacobian * RidgeCoordinate + RidgeOrigin

Inverse relations:

X = K * (x - x0)
    CellCoordinate = JacobianInverse * (SpatialCoordinate - CellOrigin)

Xf = FK * (x - x0f)
    FacetCoordinate = FacetJacobianInverse * (SpatialCoordinate - FacetOrigin)

Xf = CFK * (X - X0f)
    FacetCoordinate = CellFacetJacobianInverse * \
        (CellCoordinate - CellFacetOrigin)

Xe = EK * (x - x0e)
    RidgeCoordinate = RidgeJacobianInverse * (SpatialCoordinate - RidgeOrigin)

Xe = CEK * (X - X0e)
    RidgeCoordinate = CellRidgeJacobianInverse * \
        (CellCoordinate - CellRidgeOrigin)
"""

# --- Expression node types


@ufl_type
class GeometricQuantity(Terminal):
    """Geometric quantity."""

    __slots__ = ("_domain",)
    name: str
    _domain: AbstractDomain

    def __init__(self, domain: Any) -> None:
        """Initialise."""
        Terminal.__init__(self)
        if isinstance(domain, MeshSequence) and len(set(domain)) > 1:
            # Can not make GeometricQuantity if multiple domains exist.
            raise TypeError(f"Can not create a GeometricQuantity on {domain}")
        self._domain = as_domain(domain)

    def ufl_domains(self) -> tuple[AbstractDomain, ...]:
        """Get the UFL domains."""
        return (self._domain,)

    def is_cellwise_constant(self) -> bool:
        """Return whether this expression is spatially constant over each cell."""
        # NB! Geometric quantities are piecewise constant by
        # default. Override if needed.
        return True

    # NB! Geometric quantities are scalar by default. Override if
    # needed.
    @property
    def ufl_shape(self) -> tuple[int, ...]:
        """Geometric quantities are scalar by default."""
        return ()

    def _ufl_signature_data_(self, renumbering: Mapping[Any, int]) -> Hashable:
        """Signature data of geometric quantities depend on the domain numbering."""
        return (type(self).__name__,) + self._domain._ufl_signature_data_(renumbering)

    def __str__(self) -> str:
        """Format as a string."""
        return type(self).name

    def __repr__(self) -> str:
        """Representation."""
        r = f"{type(self).__name__}({self._domain!r})"
        return r

    def _ufl_compute_hash_(self) -> int:
        """UFL compute hash."""
        return hash((type(self).__name__,) + self._domain._ufl_hash_data_())

    def __eq__(self, other: object) -> bool:
        """Check equality."""
        return isinstance(other, type(self)) and other._domain == self._domain


@ufl_type
class GeometricCellQuantity(GeometricQuantity):
    """Geometric cell quantity."""

    __slots__ = ()


@ufl_type
class GeometricFacetQuantity(GeometricQuantity):
    """Geometric facet quantity."""

    __slots__ = ()


@ufl_type
class GeometricRidgeQuantity(GeometricQuantity):
    """Geometric ridge quantity."""

    __slots__ = ()


# --- Coordinate represented in different coordinate systems


@ufl_type
class SpatialCoordinate(GeometricCellQuantity):
    """The coordinate in a domain.

    In the context of expression integration,
    represents the domain coordinate of each quadrature point.

    In the context of expression evaluation in a point,
    represents the value of that point.
    """

    __slots__ = ()
    name = "x"

    @property
    def ufl_shape(self) -> tuple[int, ...]:
        """Return the number of coordinates defined (i.e. the geometric dimension of the domain)."""
        g = self._domain.geometric_dimension
        return (g,)

    def is_cellwise_constant(self) -> bool:
        """Return whether this expression is spatially constant over each cell."""
        # Only case this is true is if the domain is a vertex cell.
        t = self._domain.topological_dimension
        return t == 0

    def evaluate(
        self,
        x: Any,
        mapping: Mapping[Expr, Any],
        component: tuple[int, ...],
        index_values: StackDict[Index, int],
        derivatives: tuple[int, ...] = (),
    ) -> Any:
        """Return the value of the coordinate."""
        if derivatives:
            # These are derivatives with respect to x for Grad, but with respect to the
            # reference coordinate for ReferenceGrad.
            raise NotImplementedError(
                "Cannot evaluate derivatives of SpatialCoordinate. "
                "Expand the derivatives first, for example with ufl.algorithms.expand_derivatives."
            )
        if component == ():
            if isinstance(x, tuple | list):
                return float(x[0])
            else:
                return float(x)
        else:
            return float(x[component[0]])

    def count(self) -> int:
        """Count."""
        # FIXME: Hack to make SpatialCoordinate behave like a coefficient.
        # When calling `derivative`, the count is used to sort over.
        return -1


@ufl_type
class CellCoordinate(GeometricCellQuantity):
    """The coordinate in a reference cell.

    In the context of expression integration,
    represents the reference cell coordinate of each quadrature point.

    In the context of expression evaluation in a point in a cell,
    represents that point in the reference coordinate system of the cell.
    """

    __slots__ = ()
    name = "X"

    @property
    def ufl_shape(self) -> tuple[int, ...]:
        """Get the UFL shape."""
        t = self._domain.topological_dimension
        return (t,)

    def is_cellwise_constant(self) -> bool:
        """Return whether this expression is spatially constant over each cell."""
        # Only case this is true is if the domain is a vertex cell.
        t = self._domain.topological_dimension
        return t == 0


@ufl_type
class FacetCoordinate(GeometricFacetQuantity):
    """The coordinate in a reference cell of a facet.

    In the context of expression integration over a facet,
    represents the reference facet coordinate of each quadrature point.

    In the context of expression evaluation in a point on a facet,
    represents that point in the reference coordinate system of the facet.
    """

    __slots__ = ()
    name = "Xf"

    def __init__(self, domain: Any) -> None:
        """Initialise."""
        GeometricFacetQuantity.__init__(self, domain)
        t = self._domain.topological_dimension
        if t < 2:
            raise ValueError("FacetCoordinate is only defined for topological dimensions >= 2.")

    @property
    def ufl_shape(self) -> tuple[int, ...]:
        """Get the UFL shape."""
        t = self._domain.topological_dimension
        return (t - 1,)

    def is_cellwise_constant(self) -> bool:
        """Return whether this expression is spatially constant over each cell."""
        # Only case this is true is if the domain is an interval cell
        # (with a vertex facet).
        t = self._domain.topological_dimension
        return t <= 1


@ufl_type
class RidgeCoordinate(GeometricRidgeQuantity):
    """The coordinate in a reference cell of a ridge.

    In the context of expression integration over a ridge,
    represents the reference ridge coordinate of each quadrature point.

    In the context of expression evaluation in a point on a ridge,
    represents that point in the reference coordinate system of the ridge.
    """

    __slots__ = ()
    name = "Xe"

    def __init__(self, domain: Any) -> None:
        """Initialise."""
        GeometricRidgeQuantity.__init__(self, domain)
        t = self._domain.topological_dimension
        if t < 2:
            raise ValueError("RidgeCoordinate is only defined for topological dimensions >= 2.")

    @property
    def ufl_shape(self) -> tuple[int, ...]:
        """Get the UFL shape."""
        t = self._domain.topological_dimension
        return (t - 2,)

    def is_cellwise_constant(self) -> bool:
        """Return whether this expression is spatially constant over each cell."""
        return False


# --- Origin of coordinate systems in larger coordinate systems


@ufl_type
class CellOrigin(GeometricCellQuantity):
    """The spatial coordinate corresponding to origin of a reference cell."""

    __slots__ = ()
    name = "x0"

    @property
    def ufl_shape(self) -> tuple[int, ...]:
        """Get the UFL shape."""
        g = self._domain.geometric_dimension
        return (g,)

    def is_cellwise_constant(self) -> bool:
        """Return whether this expression is spatially constant over each cell."""
        return True


@ufl_type
class FacetOrigin(GeometricFacetQuantity):
    """The spatial coordinate corresponding to origin of a reference facet."""

    __slots__ = ()
    name = "x0f"

    @property
    def ufl_shape(self) -> tuple[int, ...]:
        """Get the UFL shape."""
        g = self._domain.geometric_dimension
        return (g,)


@ufl_type
class RidgeOrigin(GeometricRidgeQuantity):
    """The spatial coordinate corresponding to origin of a reference ridge."""

    __slots__ = ()
    name = "x0e"

    @property
    def ufl_shape(self) -> tuple[int, ...]:
        """Get the UFL shape."""
        g = self._domain.geometric_dimension
        return (g,)


@ufl_type
class CellFacetOrigin(GeometricFacetQuantity):
    """The reference cell coordinate corresponding to origin of a reference facet."""

    __slots__ = ()
    name = "X0f"

    @property
    def ufl_shape(self) -> tuple[int, ...]:
        """Get the UFL shape."""
        t = self._domain.topological_dimension
        return (t,)


@ufl_type
class CellRidgeOrigin(GeometricRidgeQuantity):
    """The reference cell coordinate corresponding to origin of a reference ridge."""

    __slots__ = ()
    name = "X0e"

    @property
    def ufl_shape(self) -> tuple[int, ...]:
        """Get the UFL shape."""
        t = self._domain.topological_dimension
        return (t,)


# --- Jacobians of mappings between coordinate systems


@ufl_type
class Jacobian(GeometricCellQuantity):
    r"""The Jacobian of the mapping from reference cell to spatial coordinates.

    .. math:: J_{ij} = \\frac{dx_i}{dX_j}
    """

    __slots__ = ()
    name = "J"

    @property
    def ufl_shape(self) -> tuple[int, ...]:
        """Return the number of coordinates defined (i.e. the geometric dimension of the domain)."""
        g = self._domain.geometric_dimension
        t = self._domain.topological_dimension
        return (g, t)

    def is_cellwise_constant(self) -> bool:
        """Return whether this expression is spatially constant over each cell."""
        # Only true for a piecewise linear coordinate field in simplex cells
        return self._domain.is_piecewise_linear_simplex_domain()


@ufl_type
class FacetJacobian(GeometricFacetQuantity):
    """The Jacobian of the mapping from reference facet to spatial coordinates.

      FJ_ij = dx_i/dXf_j

    The FacetJacobian is the product of the Jacobian and CellFacetJacobian:

      FJ = dx/dXf = dx/dX dX/dXf = J * CFJ
    """

    __slots__ = ()
    name = "FJ"

    def __init__(self, domain: Any) -> None:
        """Initialise."""
        GeometricFacetQuantity.__init__(self, domain)
        t = self._domain.topological_dimension
        if t < 2:
            raise ValueError("FacetJacobian is only defined for topological dimensions >= 2.")

    @property
    def ufl_shape(self) -> tuple[int, ...]:
        """Get the UFL shape."""
        g = self._domain.geometric_dimension
        t = self._domain.topological_dimension
        return (g, t - 1)

    def is_cellwise_constant(self) -> bool:
        """Return whether this expression is spatially constant over each cell."""
        # Only true for a piecewise linear coordinate field in simplex
        # cells
        return self._domain.is_piecewise_linear_simplex_domain()


@ufl_type
class RidgeJacobian(GeometricRidgeQuantity):
    """The Jacobian of the mapping from reference ridge to spatial coordinates.

      RJ_ij = dx_i/dXe_j

    The RidgeJacobian is the product of the Jacobian and CellRidgeJacobian:

      RJ = dx/dXe = dx/dX dX/dXe = J * CRJ

    """

    __slots__ = ()
    name = "RJ"

    def __init__(self, domain: Any) -> None:
        """Initialise."""
        GeometricRidgeQuantity.__init__(self, domain)
        t = self._domain.topological_dimension
        if t < 2:
            raise ValueError("RidgeJacobian is only defined for topological dimensions >= 2.")

    @property
    def ufl_shape(self) -> tuple[int, ...]:
        """Get the UFL shape."""
        g = self._domain.geometric_dimension
        t = self._domain.topological_dimension
        return (g, t - 2)

    def is_cellwise_constant(self) -> bool:
        """Return whether this expression is spatially constant over each cell."""
        # Only true for a piecewise linear coordinate field in simplex
        # cells
        return self._domain.is_piecewise_linear_simplex_domain()


@ufl_type
class CellFacetJacobian(GeometricFacetQuantity):  # dX/dXf
    """The Jacobian of the mapping from reference facet to reference cell coordinates.

    CFJ_ij = dX_i/dXf_j
    """

    __slots__ = ()
    name = "CFJ"

    def __init__(self, domain: Any) -> None:
        """Initialise."""
        GeometricFacetQuantity.__init__(self, domain)
        t = self._domain.topological_dimension
        if t < 2:
            raise ValueError("CellFacetJacobian is only defined for topological dimensions >= 2.")

    @property
    def ufl_shape(self) -> tuple[int, ...]:
        """Get the UFL shape."""
        t = self._domain.topological_dimension
        return (t, t - 1)

    def is_cellwise_constant(self) -> bool:
        """Return whether this expression is spatially constant over each cell."""
        # This is always a constant mapping between two reference
        # coordinate systems.
        return True


@ufl_type
class CellRidgeJacobian(GeometricRidgeQuantity):  # dX/dXe
    """The Jacobian of the mapping from reference ridge to reference cell coordinates.

    CRJ_ij = dX_i/dXe_j
    """

    __slots__ = ()
    name = "CRJ"

    def __init__(self, domain: Any) -> None:
        """Initialise."""
        GeometricRidgeQuantity.__init__(self, domain)
        t = self._domain.topological_dimension
        if t < 2:
            raise ValueError("CellRidgeJacobian is only defined for topological dimensions >= 2.")

    @property
    def ufl_shape(self) -> tuple[int, ...]:
        """Get the UFL shape."""
        t = self._domain.topological_dimension
        return (t, t - 2)

    def is_cellwise_constant(self) -> bool:
        """Return whether this expression is spatially constant over each cell."""
        # This is always a constant mapping between two reference
        # coordinate systems.
        return True


@ufl_type
class FacetRidgeJacobian(GeometricRidgeQuantity):  # dXf/dXe
    """The Jacobian of the mapping from reference ridge to reference facet coordinates.

    FRJ_ij = dXf_i/dXe_j
    """

    __slots__ = ()
    name = "FRJ"

    def __init__(self, domain: Any) -> None:
        """Initialise."""
        GeometricRidgeQuantity.__init__(self, domain)
        t = self._domain.topological_dimension
        if t < 2:
            raise ValueError("FacetRidgeJacobian is only defined for topological dimensions >= 2.")

    @property
    def ufl_shape(self) -> tuple[int, ...]:
        """Get the UFL shape."""
        t = self._domain.topological_dimension
        return (t - 1, t - 2)

    def is_cellwise_constant(self) -> bool:
        """Return whether this expression is spatially constant over each cell."""
        # This is always a constant mapping between two reference
        # coordinate systems.
        return True


@ufl_type
class ReferenceCellEdgeVectors(GeometricCellQuantity):
    """The vectors between reference cell vertices for each edge in cell."""

    __slots__ = ()
    name = "RCEV"

    def __init__(self, domain: Any) -> None:
        """Initialise."""
        GeometricCellQuantity.__init__(self, domain)
        t = self._domain.topological_dimension
        if t < 1:
            raise ValueError("CellEdgeVectors is only defined for topological dimensions >= 1.")

    @property
    def ufl_shape(self) -> tuple[int, ...]:
        """Get the UFL shape."""
        cell = self._domain.ufl_cell()
        ne = cell.num_edges
        t = cell.topological_dimension
        return (ne, t)

    def is_cellwise_constant(self) -> bool:
        """Return whether this expression is spatially constant over each cell."""
        # This is always constant for a given cell type
        return True


@ufl_type
class ReferenceFacetEdgeVectors(GeometricFacetQuantity):
    """The vectors between reference cell vertices for each edge in current facet."""

    __slots__ = ()
    name = "RFEV"

    def __init__(self, domain: Any) -> None:
        """Initialise."""
        GeometricFacetQuantity.__init__(self, domain)
        t = self._domain.topological_dimension
        if t < 3:
            raise ValueError("FacetEdgeVectors is only defined for topological dimensions >= 3.")

    @property
    def ufl_shape(self) -> tuple[int, ...]:
        """Get the UFL shape."""
        cell = self._domain.ufl_cell()
        facet_types = cell.facet_types

        # Raise exception for cells with more than one facet type e.g. prisms
        if len(facet_types) > 1:
            raise Exception(f"Cell type {cell} not supported.")

        nfe = facet_types[0].num_edges
        t = cell.topological_dimension
        return (nfe, t)

    def is_cellwise_constant(self) -> bool:
        """Return whether this expression is spatially constant over each cell."""
        # This is always constant for a given cell type
        return True


@ufl_type
class CellVertices(GeometricCellQuantity):
    """Physical cell vertices."""

    __slots__ = ()
    name = "CV"

    def __init__(self, domain: Any) -> None:
        """Initialise."""
        GeometricCellQuantity.__init__(self, domain)

    @property
    def ufl_shape(self) -> tuple[int, ...]:
        """Get the UFL shape."""
        domain = self._domain
        cell = domain.ufl_cell()
        nv = cell.num_vertices
        g = domain.geometric_dimension
        return (nv, g)

    def is_cellwise_constant(self) -> bool:
        """Return whether this expression is spatially constant over each cell."""
        # This is always constant for a given cell type
        return True


@ufl_type
class CellEdgeVectors(GeometricCellQuantity):
    """The vectors between physical cell vertices for each edge in cell."""

    __slots__ = ()
    name = "CEV"

    def __init__(self, domain: Any) -> None:
        """Initialise."""
        GeometricCellQuantity.__init__(self, domain)
        t = self._domain.topological_dimension
        if t < 1:
            raise ValueError("CellEdgeVectors is only defined for topological dimensions >= 1.")

    @property
    def ufl_shape(self) -> tuple[int, ...]:
        """Get the UFL shape."""
        domain = self._domain
        cell = domain.ufl_cell()
        ne = cell.num_edges
        g = domain.geometric_dimension
        return (ne, g)

    def is_cellwise_constant(self) -> bool:
        """Return whether this expression is spatially constant over each cell."""
        # This is always constant for a given cell type
        return True


@ufl_type
class FacetEdgeVectors(GeometricFacetQuantity):
    """The vectors between physical cell vertices for each edge in current facet."""

    __slots__ = ()
    name = "FEV"

    def __init__(self, domain: Any) -> None:
        """Initialise."""
        GeometricFacetQuantity.__init__(self, domain)
        t = self._domain.topological_dimension
        if t < 3:
            raise ValueError("FacetEdgeVectors is only defined for topological dimensions >= 3.")

    @property
    def ufl_shape(self) -> tuple[int, ...]:
        """Get the UFL shape."""
        domain = self._domain
        cell = domain.ufl_cell()
        facet_types = cell.facet_types

        # Raise exception for cells with more than one facet type e.g. prisms
        if len(facet_types) > 1:
            raise Exception(f"Cell type {cell} not supported.")

        nfe = facet_types[0].num_edges
        g = domain.geometric_dimension
        return (nfe, g)

    def is_cellwise_constant(self) -> bool:
        """Return whether this expression is spatially constant over each cell."""
        # This is always constant for a given cell type
        return True


# --- Determinants (signed or pseudo) of geometry mapping Jacobians


@ufl_type
class JacobianDeterminant(GeometricCellQuantity):
    """The determinant of the Jacobian.

    Represents the signed determinant of a square Jacobian or the
    pseudo-determinant of a non-square Jacobian.
    """

    __slots__ = ()
    name = "detJ"

    def is_cellwise_constant(self) -> bool:
        """Return whether this expression is spatially constant over each cell."""
        # Only true for a piecewise linear coordinate field in simplex
        # cells
        return self._domain.is_piecewise_linear_simplex_domain()


@ufl_type
class FacetJacobianDeterminant(GeometricFacetQuantity):
    """The pseudo-determinant of the FacetJacobian."""

    __slots__ = ()
    name = "detFJ"

    def is_cellwise_constant(self) -> bool:
        """Return whether this expression is spatially constant over each cell."""
        # Only true for a piecewise linear coordinate field in simplex cells
        return self._domain.is_piecewise_linear_simplex_domain()


@ufl_type
class RidgeJacobianDeterminant(GeometricRidgeQuantity):
    """The pseudo-determinant of the RidgeJacobian."""

    __slots__ = ()
    name = "detRJ"

    def is_cellwise_constant(self) -> bool:
        """Return whether this expression is spatially constant over each cell."""
        # Only true for a piecewise linear coordinate field in simplex cells
        return self._domain.is_piecewise_linear_simplex_domain()


@ufl_type
class CellFacetJacobianDeterminant(GeometricFacetQuantity):
    """The pseudo-determinant of the CellFacetJacobian."""

    __slots__ = ()
    name = "detCFJ"

    def is_cellwise_constant(self) -> bool:
        """Return whether this expression is spatially constant over each cell."""
        # Only true for a piecewise linear coordinate field in simplex
        # cells
        return self._domain.is_piecewise_linear_simplex_domain()


@ufl_type
class CellRidgeJacobianDeterminant(GeometricRidgeQuantity):
    """The pseudo-determinant of the CellRidgeJacobian."""

    __slots__ = ()
    name = "detCRJ"

    def is_cellwise_constant(self) -> bool:
        """Return whether this expression is spatially constant over each cell."""
        # Only true for a piecewise linear coordinate field in simplex
        # cells
        return self._domain.is_piecewise_linear_simplex_domain()


# --- Inverses (signed or pseudo) of geometry mapping Jacobians


@ufl_type
class JacobianInverse(GeometricCellQuantity):
    """The inverse of the Jacobian.

    Represents the inverse of a square Jacobian or the pseudo-inverse of
    a non-square Jacobian.
    """

    __slots__ = ()
    name = "K"

    @property
    def ufl_shape(self) -> tuple[int, ...]:
        """Return the number of coordinates defined (i.e. the geometric dimension of the domain)."""
        g = self._domain.geometric_dimension
        t = self._domain.topological_dimension
        return (t, g)

    def is_cellwise_constant(self) -> bool:
        """Return whether this expression is spatially constant over each cell."""
        # Only true for a piecewise linear coordinate field in simplex
        # cells
        return self._domain.is_piecewise_linear_simplex_domain()


@ufl_type
class FacetJacobianInverse(GeometricFacetQuantity):
    """The pseudo-inverse of the FacetJacobian."""

    __slots__ = ()
    name = "FK"

    def __init__(self, domain: Any) -> None:
        """Initialise."""
        GeometricFacetQuantity.__init__(self, domain)
        t = self._domain.topological_dimension
        if t < 2:
            raise ValueError(
                "FacetJacobianInverse is only defined for topological dimensions >= 2."
            )

    @property
    def ufl_shape(self) -> tuple[int, ...]:
        """Get the UFL shape."""
        g = self._domain.geometric_dimension
        t = self._domain.topological_dimension
        return (t - 1, g)

    def is_cellwise_constant(self) -> bool:
        """Return whether this expression is spatially constant over each cell."""
        # Only true for a piecewise linear coordinate field in simplex
        # cells
        return self._domain.is_piecewise_linear_simplex_domain()


@ufl_type
class RidgeJacobianInverse(GeometricRidgeQuantity):
    """The pseudo-inverse of the RidgeJacobian."""

    __slots__ = ()
    name = "EK"

    def __init__(self, domain: Any) -> None:
        """Initialise."""
        GeometricRidgeQuantity.__init__(self, domain)
        t = self._domain.topological_dimension
        if t < 2:
            raise ValueError(
                "RidgeJacobianInverse is only defined for topological dimensions >= 2."
            )

    @property
    def ufl_shape(self) -> tuple[int, ...]:
        """Get the UFL shape."""
        g = self._domain.geometric_dimension
        t = self._domain.topological_dimension
        return (t - 2, g)

    def is_cellwise_constant(self) -> bool:
        """Return whether this expression is spatially constant over each cell."""
        # Only true for a piecewise linear coordinate field in simplex
        # cells
        return self._domain.is_piecewise_linear_simplex_domain()


@ufl_type
class CellFacetJacobianInverse(GeometricFacetQuantity):
    """The pseudo-inverse of the CellFacetJacobian."""

    __slots__ = ()
    name = "CFK"

    def __init__(self, domain: Any) -> None:
        """Initialise."""
        GeometricFacetQuantity.__init__(self, domain)
        t = self._domain.topological_dimension
        if t < 2:
            raise ValueError(
                "CellFacetJacobianInverse is only defined for topological dimensions >= 2."
            )

    @property
    def ufl_shape(self) -> tuple[int, ...]:
        """Get the UFL shape."""
        t = self._domain.topological_dimension
        return (t - 1, t)

    def is_cellwise_constant(self) -> bool:
        """Return whether this expression is spatially constant over each cell."""
        # Only true for a piecewise linear coordinate field in simplex cells
        return self._domain.is_piecewise_linear_simplex_domain()


@ufl_type
class CellRidgeJacobianInverse(GeometricRidgeQuantity):
    """The pseudo-inverse of the RidgeFacetJacobian."""

    __slots__ = ()
    name = "CEK"

    def __init__(self, domain: Any) -> None:
        """Initialise."""
        GeometricRidgeQuantity.__init__(self, domain)
        t = self._domain.topological_dimension
        if t < 2:
            raise ValueError(
                "CellRidgeJacobianInverse is only defined for topological dimensions >= 2."
            )

    @property
    def ufl_shape(self) -> tuple[int, ...]:
        """Get the UFL shape."""
        t = self._domain.topological_dimension
        return (t - 2, t)

    def is_cellwise_constant(self) -> bool:
        """Return whether this expression is spatially constant over each cell."""
        # Only true for a piecewise linear coordinate field in simplex cells
        return self._domain.is_piecewise_linear_simplex_domain()


# --- Types representing normal or tangent vectors


@ufl_type
class FacetNormal(GeometricFacetQuantity):
    """The outwards pointing normal vector of the current facet."""

    __slots__ = ()
    name = "n"

    @property
    def ufl_shape(self) -> tuple[int, ...]:
        """Return the number of coordinates defined (i.e. the geometric dimension of the domain)."""
        g = self._domain.geometric_dimension
        return (g,)

    def is_cellwise_constant(self) -> bool:
        """Return whether this expression is spatially constant over each cell."""
        # For product cells, this is only true for some but not all
        # facets. Seems like too much work to fix right now.  Only
        # true for a piecewise linear coordinate field with simplex
        # _facets_.
        ce = self._domain.ufl_coordinate_element()
        degree = ce.embedded_superdegree
        is_piecewise_linear = degree is not None and degree <= 1 and ce in H1
        return is_piecewise_linear and self._domain.ufl_cell().has_simplex_facets


@ufl_type
class CellNormal(GeometricCellQuantity):
    """The upwards pointing normal vector of the current manifold cell."""

    __slots__ = ()
    name = "cell_normal"

    @property
    def ufl_shape(self) -> tuple[int, ...]:
        """Return the number of coordinates defined (i.e. the geometric dimension of the domain)."""
        g = self._domain.geometric_dimension
        # t = self._domain.topological_dimension
        # return (g-t,g) # TODO: Should it be CellNormals? For interval in 3D we have two!
        return (g,)

    def is_cellwise_constant(self) -> bool:
        """Return whether this expression is spatially constant over each cell."""
        # Only true for a piecewise linear coordinate field in simplex cells
        return self._domain.is_piecewise_linear_simplex_domain()


@ufl_type
class ReferenceNormal(GeometricFacetQuantity):
    """The outwards pointing normal vector of the current facet on the reference cell."""

    __slots__ = ()
    name = "reference_normal"

    @property
    def ufl_shape(self) -> tuple[int, ...]:
        """Get the UFL shape."""
        t = self._domain.topological_dimension
        return (t,)


# --- Types representing measures of the cell and entities of the cell,
# typically used for stabilisation terms

# TODO: Clean up this set of types? Document!


@ufl_type
class ReferenceCellVolume(GeometricCellQuantity):
    """The volume of the reference cell."""

    __slots__ = ()
    name = "reference_cell_volume"


@ufl_type
class ReferenceFacetVolume(GeometricFacetQuantity):
    """The volume of the reference cell of the current facet."""

    __slots__ = ()
    name = "reference_facet_volume"


@ufl_type
class ReferenceRidgeVolume(GeometricRidgeQuantity):
    """The volume of the reference cell of the current ridge."""

    __slots__ = ()
    name = "reference_ridge_volume"


@ufl_type
class CellVolume(GeometricCellQuantity):
    """The volume of the cell."""

    __slots__ = ()
    name = "volume"


@ufl_type
class Circumradius(GeometricCellQuantity):
    """The circumradius of the cell."""

    __slots__ = ()
    name = "circumradius"


@ufl_type
class CellDiameter(GeometricCellQuantity):
    """The diameter of the cell, i.e., maximal distance of two points in the cell."""

    __slots__ = ()
    name = "diameter"


@ufl_type
# FIXME: Should this be allowed for interval domain?
class FacetArea(GeometricFacetQuantity):
    """The area of the facet."""

    __slots__ = ()
    name = "facetarea"


@ufl_type
class MinCellEdgeLength(GeometricCellQuantity):
    """The minimum edge length of the cell."""

    __slots__ = ()
    name = "mincelledgelength"


@ufl_type
class MaxCellEdgeLength(GeometricCellQuantity):
    """The maximum edge length of the cell."""

    __slots__ = ()
    name = "maxcelledgelength"


@ufl_type
class MinFacetEdgeLength(GeometricFacetQuantity):
    """The minimum edge length of the facet."""

    __slots__ = ()
    name = "minfacetedgelength"


@ufl_type
class MaxFacetEdgeLength(GeometricFacetQuantity):
    """The maximum edge length of the facet."""

    __slots__ = ()
    name = "maxfacetedgelength"


# --- Types representing other stuff


@ufl_type
class CellOrientation(GeometricCellQuantity):
    """The orientation (+1/-1) of the current cell.

    For non-manifold cells (tdim == gdim), this equals the sign
    of the Jacobian determinant, i.e. +1 if the physical cell is
    oriented the same way as the reference cell and -1 otherwise.

    For manifold cells of tdim==gdim-1 this is input data belonging
    to the mesh, used to distinguish between the sides of the manifold.
    """

    __slots__ = ()
    name = "cell_orientation"


@ufl_type
class FacetOrientation(GeometricFacetQuantity):
    """The orientation (+1/-1) of the current facet relative to the reference cell."""

    __slots__ = ()
    name = "facet_orientation"


# This doesn't quite fit anywhere. Make a special set of symbolic
# terminal types instead?
@ufl_type
class QuadratureWeight(GeometricQuantity):
    """The current quadrature weight.

    Only used inside a quadrature context.
    """

    __slots__ = ()
    name = "weight"

    def is_cellwise_constant(self) -> bool:
        """Return whether this expression is spatially constant over each cell."""
        # The weight usually varies with the quadrature points
        return False
