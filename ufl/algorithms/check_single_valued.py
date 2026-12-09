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
from ufl.domain import AbstractDomain, Mesh, MeshSequence, extract_unique_domain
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

    Arguments follow the rule for coefficients. A fixed component of a
    function is judged by the sub-element holding it, on its own mesh for
    a function on a mesh sequence. An interpolation or other base form
    operator is single-valued if its element is in H1 and its operands
    and argument slots are single-valued, as it may be evaluated cell by
    cell.

    Any quantity on a mesh of the same topological dimension as the
    entities is single-valued, since each entity is one of its cells.
    Any quantity on a mesh of lower dimension, which an entity meets in
    several cells, on a partial domain, or on a whole mesh sequence is
    multi-valued.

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

    def _check(
        self, o: ufl.classes.Expr, single_valued: bool, domain: AbstractDomain | None = None
    ) -> None:
        """Raise unless ``o`` is single-valued.

        Args:
            o: The expression.
            single_valued: Whether ``o`` is single-valued on its domain.
            domain: The domain of ``o``, by default the one it is defined on.
        """
        if domain is None:
            domain = extract_unique_domain(o, expand_mesh_sequence=False)
        if isinstance(domain, MeshSequence):
            # Judged by its components where it can be, see the handlers
            single_valued = False
        elif domain is not None and domain.topological_dimension == self._entity_dim:
            # Each entity is one cell of a mesh of its own dimension
            return
        elif domain is not None and domain.topological_dimension < self._entity_dim:
            # A lower-dimensional mesh has several cells on an entity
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
        domain = extract_unique_domain(o, expand_mesh_sequence=False)
        if not isinstance(domain, MeshSequence):
            self._check(o, o.ufl_element() in H1, domain)
            return
        # Each component on the mesh of its sub-element
        for component in range(product(o.ufl_shape)):
            element, mesh = extract_component_element_and_domain(o.ufl_element(), domain, component)
            self._check(o, element in H1, mesh)

    @process.register(ufl.classes.BaseFormOperator)
    def _(self, o: ufl.classes.BaseFormOperator) -> None:
        element = o.ufl_element()
        self._check(o, element is not None and element in H1)
        # The arguments of a derivative are in the argument slots after the
        # dual slot, which holds no value
        _, *slots = o.argument_slots()
        for operand in (*o.ufl_operands, *slots):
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
            self._check(o, element in H1, mesh)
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
