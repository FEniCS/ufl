"""Check that an expression is single-valued on lower-dimensional mesh entities.

A mesh entity of dimension lower than the cells, such as a ridge or a
peak, is shared by several cells. An expression is single-valued on the
entity if every cell attached to it gives the same value there.
"""

# Copyright (C) 2026 Jørgen S. Dokken
#
# This file is part of UFL (https://www.fenicsproject.org)
#
# SPDX-License-Identifier:    LGPL-3.0-or-later

from __future__ import annotations

from collections.abc import Iterable
from functools import singledispatchmethod
from typing import cast

import ufl.classes
from ufl.algorithms.analysis import extract_component_element_and_domain
from ufl.algorithms.apply_algebra_lowering import apply_algebra_lowering
from ufl.algorithms.apply_derivatives import apply_derivatives
from ufl.corealg.dag_traverser import DAGTraverser
from ufl.domain import (
    AbstractDomain,
    AbstractGeometricDomain,
    Mesh,
    MeshSequence,
    extract_domains,
    extract_unique_domain,
)
from ufl.sobolevspace import H1
from ufl.utils.indexflattening import flatten_multiindex, shape_to_strides
from ufl.utils.sequences import product


class SingleValuedChecker(DAGTraverser):
    """Raise if an expression is multi-valued on mesh entities.

    The rules follow
    :class:`~ufl.algorithms.apply_restrictions.RestrictionPropagator`,
    reading a quantity that must be restricted as one that is multi-valued:

    - single-valued: constants, functions in H1, and the spatial
      coordinate of a mesh with H1 coordinates;
    - multi-valued: derivatives, cell and facet geometry, cell and facet
      averages, and functions not in H1.

    The Jacobian determinant of a facet or ridge, and the area and edge
    lengths of a facet, are intrinsic to the entity, so they are
    single-valued on the facets or ridges respectively. A coordinate
    derivative is single-valued if its integrand and direction are: a
    function in H1 moves with the mesh, and the derivative of the scaling
    of an entity measure is a tangential derivative of the direction.

    Arguments follow the rule for coefficients. A fixed component of a
    function is judged by the sub-element holding it, on its own mesh for
    a function on a mesh sequence. An interpolation or other base form
    operator is single-valued if its element is in H1 and its operands
    and argument slots are single-valued, as it may be evaluated cell by
    cell.

    A quantity is judged on the domain it is defined on, which for a base
    form operator is the domain of its function space. Any quantity on a
    mesh of lower dimension than the entities, which an entity meets in
    several cells, on a whole mesh sequence or on several meshes is
    multi-valued. Any quantity on a mesh of the same dimension as the
    entities is single-valued where defined, since each entity is one of
    its cells. Any quantity on a mesh of higher dimension than the entities
    is multi-valued unless the mesh is complete: it may lack the cell an
    entity is evaluated in.

    The expression must have its algebra lowered and derivatives applied.
    """

    def __init__(self, entity_dim: int, complete_domains: Iterable[AbstractDomain]):
        """Initialise.

        Args:
            entity_dim: Topological dimension of the entities.
            complete_domains: Domains with a cell on every cell around each
                entity, such as the integration domain.
        """
        super().__init__()
        self._entity_dim = entity_dim
        self._complete_domains = tuple(complete_domains)

    def _check(self, o: ufl.classes.Expr, single_valued: bool) -> None:
        """Raise unless ``o``, on the domain it is defined on, is single-valued.

        Args:
            o: The expression.
            single_valued: Whether ``o`` is single-valued on its domain.
        """
        domains = extract_domains(o, expand_mesh_sequence=False)
        if len(domains) > 1:
            self._check_on(o, False, None)
        else:
            self._check_on(o, single_valued, domains[0] if domains else None)

    def _check_on(
        self, o: ufl.classes.Expr, single_valued: bool, domain: AbstractDomain | None
    ) -> None:
        """Raise unless ``o``, on ``domain``, is single-valued.

        Args:
            o: The expression.
            single_valued: Whether ``o`` is single-valued on ``domain``.
            domain: The domain of ``o``, or None if it has none.
        """
        if not isinstance(domain, AbstractGeometricDomain):
            domain = None
        if isinstance(domain, MeshSequence):
            # Only a coefficient or argument on a mesh sequence, or a fixed
            # component of one, is judged by its components on their own
            # meshes, see their handlers
            single_valued = False
        elif domain is not None and domain.topological_dimension == self._entity_dim:
            # Each entity is one cell of a mesh of its own dimension
            return
        elif domain is not None and domain.topological_dimension < self._entity_dim:
            # A lower-dimensional mesh has several cells on an entity
            single_valued = False
        elif domain is not None and domain not in self._complete_domains:
            # May lack the cell an entity is evaluated in
            single_valued = False
        if single_valued:
            return
        raise ValueError(
            f"{o} is not single-valued on the integration entities: its value depends on "
            "the cell it is evaluated in."
        )

    @singledispatchmethod
    def process(self, o: ufl.classes.Expr) -> None:
        """Process an expression."""
        return super().process(o)

    @process.register(ufl.classes.Operator)
    @DAGTraverser.postorder
    def _(self, o: ufl.classes.Operator, *operands: ufl.classes.Expr) -> None:
        return None

    @process.register(ufl.classes.Terminal)
    def _(self, o: ufl.classes.Terminal) -> None:
        self._check(o, False)

    @process.register(ufl.classes.MultiIndex)
    @process.register(ufl.classes.Label)
    @process.register(ufl.classes.ConstantValue)
    @process.register(ufl.classes.Constant)
    @process.register(ufl.classes.QuadratureWeight)
    @process.register(ufl.classes.ReferenceCellVolume)
    @process.register(ufl.classes.ReferenceFacetVolume)
    @process.register(ufl.classes.ReferenceRidgeVolume)
    def _(self, o: ufl.classes.Terminal) -> None:
        return None

    @process.register(ufl.classes.FacetJacobianDeterminant)
    @process.register(ufl.classes.FacetArea)
    @process.register(ufl.classes.MinFacetEdgeLength)
    @process.register(ufl.classes.MaxFacetEdgeLength)
    @process.register(ufl.classes.RidgeJacobianDeterminant)
    def _(self, o: ufl.classes.GeometricQuantity) -> None:
        codim = 2 if isinstance(o, ufl.classes.RidgeJacobianDeterminant) else 1
        domain = cast(Mesh, extract_unique_domain(o))
        self._check(o, domain.topological_dimension - codim == self._entity_dim)

    @process.register(ufl.classes.Derivative)
    def _(self, o: ufl.classes.Derivative) -> None:
        # Other derivatives are removed by apply_derivatives
        self._check(o, False)

    @process.register(ufl.classes.CoordinateDerivative)
    @DAGTraverser.postorder
    def _(self, o: ufl.classes.CoordinateDerivative, *operands: ufl.classes.Expr) -> None:
        return None

    @process.register(ufl.classes.SpatialCoordinate)
    def _(self, o: ufl.classes.SpatialCoordinate) -> None:
        domain = cast(Mesh, extract_unique_domain(o))
        self._check(o, domain.ufl_coordinate_element().sobolev_space <= H1)

    @process.register(ufl.classes.Grad)
    @process.register(ufl.classes.ReferenceGrad)
    @process.register(ufl.classes.CellAvg)
    @process.register(ufl.classes.FacetAvg)
    @process.register(ufl.classes.GeometricCellQuantity)
    @process.register(ufl.classes.GeometricFacetQuantity)
    def _(self, o: ufl.classes.Expr) -> None:
        self._check(o, False)

    @process.register(ufl.classes.Coefficient)
    @process.register(ufl.classes.Argument)
    def _(self, o: ufl.classes.Coefficient | ufl.classes.Argument) -> None:
        domain = extract_unique_domain(o, expand_mesh_sequence=False)
        if not isinstance(domain, MeshSequence):
            self._check_on(o, o.ufl_element().sobolev_space <= H1, domain)
            return
        # Each component on the mesh of its sub-element
        for component in range(product(o.ufl_shape)):
            element, mesh = extract_component_element_and_domain(o.ufl_element(), domain, component)
            self._check_on(o, element.sobolev_space <= H1, mesh)

    @process.register(ufl.classes.BaseFormOperator)
    def _(self, o: ufl.classes.BaseFormOperator) -> None:
        element = o.ufl_element()
        if element is None:
            # Not a function: the dual slot is contracted
            self._check_on(o, False, None)
        else:
            domain = o.ufl_function_space().ufl_domain()
            self._check_on(o, element.sobolev_space <= H1, domain)
        # The arguments of a derivative are in the argument slots after the
        # dual slot, which holds no value
        _, *slots = o.argument_slots()
        for operand in dict.fromkeys((*o.ufl_operands, *slots)):
            if isinstance(operand, ufl.classes.Expr):
                self(operand)

    @process.register(ufl.classes.Indexed)
    def _(self, o: ufl.classes.Indexed) -> None:
        f, multi_index = o.ufl_operands
        if isinstance(f, ufl.classes.Coefficient | ufl.classes.Argument) and all(
            isinstance(i, ufl.classes.FixedIndex) for i in multi_index
        ):
            component = flatten_multiindex(
                [int(i) for i in multi_index], shape_to_strides(f.ufl_shape)
            )
            domain = extract_unique_domain(f, expand_mesh_sequence=False)
            element, mesh = extract_component_element_and_domain(f.ufl_element(), domain, component)
            self._check_on(o, element.sobolev_space <= H1, mesh)
        else:
            for operand in o.ufl_operands:
                self(operand)


def check_single_valued(
    expression: ufl.classes.Expr,
    integration_domain: AbstractGeometricDomain,
    entity_dim: int,
    complete_domains: Iterable[AbstractDomain] = (),
) -> None:
    """Check that an expression is single-valued on mesh entities.

    Use this for an integral over entities, e.g. ridges or peaks, that is
    evaluated from one arbitrary cell attached to each entity: the
    integral is then well defined only if its integrand is single-valued.
    Check the integrand as written, before it is processed: mapping it
    onto the reference cell introduces geometry, which is multi-valued.

    Args:
        expression: Expression to check, e.g. an integrand.
        integration_domain: The domain whose entities are integrated over.
        entity_dim: Topological dimension of the entities.
        complete_domains: Domains other than the integration domain with
            a cell on every cell around each entity, such as a mesh the
            integration domain is a submesh of. Any quantity on another
            domain of higher topological dimension than the entities is
            multi-valued, since the domain may lack the cell an entity is
            evaluated in.

    Raises:
        TypeError: If the expression is not an expression.
        ValueError: If ``entity_dim`` is not a dimension of an entity of
            the integration domain, or the expression is not
            single-valued on the entities.
    """
    if not isinstance(expression, ufl.classes.Expr):
        raise TypeError(f"Expected an expression, not {type(expression).__name__}.")
    tdim = integration_domain.topological_dimension
    if not 0 <= entity_dim <= tdim:
        raise ValueError(f"Entity dimension {entity_dim} is not in [0, {tdim}].")
    expression = apply_derivatives(apply_algebra_lowering(expression))
    SingleValuedChecker(entity_dim, (integration_domain, *complete_domains))(expression)
