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
from ufl.algorithms.analysis import extract_component_element
from ufl.algorithms.apply_algebra_lowering import apply_algebra_lowering
from ufl.algorithms.apply_derivatives import apply_derivatives
from ufl.corealg.dag_traverser import DAGTraverser
from ufl.domain import AbstractDomain, Mesh, extract_unique_domain
from ufl.sobolevspace import H1
from ufl.utils.indexflattening import flatten_multiindex, shape_to_strides


class SingleValuedChecker(DAGTraverser):
    """Raise if an expression is multi-valued on mesh entities.

    The rules follow
    :class:`~ufl.algorithms.apply_restrictions.RestrictionPropagator`,
    reading a quantity that must be restricted as one that is multi-valued:

    - single-valued: constants, functions in H1, and the spatial
      coordinate of a mesh with H1 coordinates;
    - multi-valued: derivatives, cell and facet geometry, cell and facet
      averages, and functions not in H1.

    Arguments follow the rule for coefficients. A fixed component of a
    function is judged by the sub-element holding it. An interpolation
    or other base form operator is single-valued if its function space
    is H1 and its operands are single-valued, as it may be evaluated
    cell by cell.

    Any quantity on a mesh of the same topological dimension as the
    entities is single-valued, since each entity is one of its cells.
    Any quantity on a mesh of lower dimension, which an entity meets in
    several cells, or on a partial domain is multi-valued.

    The expression must have its algebra lowered and derivatives applied.
    """

    def __init__(self, entity_dim: int, partial_domains: Iterable[AbstractDomain] = ()):
        """Initialise.

        Args:
            entity_dim: Topological dimension of the entities.
            partial_domains: Domains with cells attached to only some of
                the cells around an entity, such as a submesh of the
                integration domain with the same topological dimension.
        """
        super().__init__()
        self._entity_dim = entity_dim
        self._partial_domains = tuple(partial_domains)

    def _check(self, o: ufl.classes.Expr, single_valued: bool) -> None:
        """Raise unless ``o`` is single-valued."""
        domain = extract_unique_domain(o)
        # Each entity is one cell of a mesh of its own dimension
        if domain is not None and domain.topological_dimension == self._entity_dim:
            return
        # A lower-dimensional mesh has several cells on an entity
        if domain is not None and domain.topological_dimension < self._entity_dim:
            single_valued = False
        if single_valued and domain not in self._partial_domains:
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
    def _(self, o: ufl.classes.Operator, *operands) -> None:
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
    def _(self, o: ufl.classes.Terminal) -> None:
        return None

    @process.register(ufl.classes.SpatialCoordinate)
    def _(self, o: ufl.classes.SpatialCoordinate) -> None:
        domain = cast(Mesh, extract_unique_domain(o))
        self._check(o, domain.ufl_coordinate_element() in H1)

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
        self._check(o, o.ufl_element() in H1)

    @process.register(ufl.classes.BaseFormOperator)
    def _(self, o: ufl.classes.BaseFormOperator) -> None:
        self._check(o, o.ufl_function_space().ufl_element() in H1)
        for operand in o.ufl_operands:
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
            domain = cast(AbstractDomain, extract_unique_domain(f, expand_mesh_sequence=False))
            element = extract_component_element(f.ufl_element(), domain, component)
            self._check(o, element in H1)
        else:
            for operand in o.ufl_operands:
                self(operand)


def check_single_valued(
    expression: ufl.classes.Expr,
    entity_dim: int,
    partial_domains: Iterable[AbstractDomain] = (),
) -> None:
    """Check that an expression is single-valued on mesh entities.

    Use this for an integral over entities, e.g. ridges or peaks, that is
    evaluated from one arbitrary cell attached to each entity: the
    integral is then well defined only if its integrand is single-valued.

    Args:
        expression: Expression to check, e.g. an integrand.
        entity_dim: Topological dimension of the entities.
        partial_domains: Domains with cells attached to only some of the
            cells around an entity, such as a submesh of the integration
            domain with the same topological dimension. Any quantity on
            them is multi-valued.

    Raises:
        ValueError: If the expression is not single-valued on the
            entities.
    """
    expression = apply_derivatives(apply_algebra_lowering(expression))
    SingleValuedChecker(entity_dim, partial_domains)(expression)
