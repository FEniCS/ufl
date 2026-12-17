"""This module defines expression transformation utilities.

These utilities are for expanding free indices in expressions to explicit fixed indices only.
"""

# Copyright (C) 2008-2016 Martin Sandve Alnæs
#
# This file is part of UFL (https://www.fenicsproject.org)
#
# SPDX-License-Identifier:    LGPL-3.0-or-later
#
# Modified by Anders Logg, 2009.

from functools import singledispatchmethod

from ufl.algorithms.map_integrands import map_integrands
from ufl.classes import (
    Argument,
    Coefficient,
    ComponentTensor,
    Conditional,
    Division,
    Expr,
    Grad,
    Indexed,
    IndexSum,
    ListTensor,
    MultiIndex,
    ScalarValue,
    Terminal,
    Variable,
    Zero,
)
from ufl.core.multiindex import FixedIndex, Index
from ufl.corealg.dag_traverser import DAGTraverser
from ufl.form import BaseForm

Component = tuple[int, ...]
"""Fixed component of the expression being expanded."""

IndexValues = tuple[tuple[int, int], ...]
"""Sorted pairs ``(index count, value)`` assigned to the free indices."""


class IndexExpander(DAGTraverser):
    """Expand free indices to fixed indices.

    Every node is processed with the component it is indexed by and the values of its
    free indices, which are passed as the keyword arguments ``component`` and
    ``index_values``. Only the values of the free indices of a node are passed to it, so
    that the results of equal subexpressions with equal index values are reused.

    Call an instance as ``expander(e, component=(), index_values=())`` to expand an
    expression ``e`` without free indices.
    """

    def _expand(self, o: Expr, component: Component, index_values: IndexValues) -> Expr:
        """Expand ``o`` with the values of its own free indices, in canonical order."""
        free_indices = o.ufl_free_indices
        index_values = tuple(sorted((i, v) for i, v in index_values if i in free_indices))
        return self(o, component=component, index_values=index_values)

    def _expand_operands(self, o: Expr, component: Component, index_values: IndexValues) -> Expr:
        """Expand the operands of ``o`` with the same component."""
        ops = [self._expand(op, component, index_values) for op in o.ufl_operands]
        return self.reconstruct_if_changed(o, *ops)

    @staticmethod
    def _multi_index_values(ii: MultiIndex, index_values: IndexValues) -> Component:
        """Return the values of a multi-index."""
        values = dict(index_values)
        comp = []
        for i in ii:
            if isinstance(i, FixedIndex):
                comp.append(int(i))
            elif isinstance(i, Index):
                if i.count() not in values:
                    raise ValueError(f"Free index {i} has no value assigned.")
                comp.append(values[i.count()])
        return tuple(comp)

    @staticmethod
    def _check_fully_indexed(x: Expr, component: Component, index_values: IndexValues) -> None:
        """Check that the component has the rank of ``x`` and every free index has a value."""
        if len(x.ufl_shape) != len(component):
            raise ValueError("Component size mismatch.")
        s = set(x.ufl_free_indices) - {i for i, _ in index_values}
        if s:
            raise ValueError(f"Free index set mismatch, these indices have no value assigned: {s}.")

    @singledispatchmethod
    def process(self, o: Expr, *, component: Component, index_values: IndexValues) -> Expr:
        """Expand the indices of ``o``."""
        return super().process(o, component=component, index_values=index_values)

    @process.register(Expr)
    def _(self, o: Expr, *, component: Component, index_values: IndexValues) -> Expr:
        """Expand the operands of an operator with the same component."""
        return self._expand_operands(o, component, index_values)

    @process.register(Terminal)
    def _(self, o: Terminal, *, component: Component, index_values: IndexValues) -> Expr:
        """Index a terminal by the component."""
        if o.ufl_shape:
            if len(o.ufl_shape) != len(component):
                raise ValueError("Component size mismatch.")
            return o[component]
        return o

    @process.register(Argument)
    @process.register(Coefficient)
    def _(
        self, o: Argument | Coefficient, *, component: Component, index_values: IndexValues
    ) -> Expr:
        """Index a form argument by the component, mapped through the symmetry."""
        rank = len(o.ufl_shape)
        if rank == 0:
            return o
        if rank != len(component):
            raise ValueError("Component size mismatch.")

        # Map it through an eventual symmetry mapping
        components = o.ufl_function_space().components
        if len(components) > 1:
            component = min(i for i, j in components.items() if j == components[component])
            if rank != len(component):
                raise ValueError("Component size mismatch after symmetry mapping.")
        return o[component]

    @process.register(Zero)
    def _(self, o: Zero, *, component: Component, index_values: IndexValues) -> Expr:
        """Return a scalar zero."""
        self._check_fully_indexed(o, component, index_values)
        return Zero()

    @process.register(ScalarValue)
    def _(self, o: ScalarValue, *, component: Component, index_values: IndexValues) -> Expr:
        """Return the scalar value without free indices."""
        self._check_fully_indexed(o, component, index_values)
        return o._ufl_class_(o.value())

    @process.register(Conditional)
    def _(self, o: Conditional, *, component: Component, index_values: IndexValues) -> Expr:
        """Expand a conditional, whose condition is scalar."""
        c, t, f = o.ufl_operands
        if c.ufl_shape != ():
            raise ValueError("Not expecting tensor in condition.")
        return self.reconstruct_if_changed(
            o,
            self._expand(c, (), index_values),
            self._expand(t, component, index_values),
            self._expand(f, component, index_values),
        )

    @process.register(Division)
    def _(self, o: Division, *, component: Component, index_values: IndexValues) -> Expr:
        """Expand a scalar division."""
        a, b = o.ufl_operands
        if a.ufl_shape != ():
            raise ValueError("Not expecting tensor in division.")
        if component != ():
            raise ValueError("Not expecting component in division.")
        if b.ufl_shape != ():
            raise ValueError("Not expecting division by tensor.")
        return self._expand_operands(o, component, index_values)

    @process.register(IndexSum)
    def _(self, o: IndexSum, *, component: Component, index_values: IndexValues) -> Expr:
        """Sum the summand over the values of the summation index."""
        summand, (index,) = o.ufl_operands
        terms = [
            self._expand(summand, component, (*index_values, (index.count(), v)))
            for v in range(o.dimension())
        ]
        return sum(terms[1:], terms[0])

    @process.register(Indexed)
    def _(self, o: Indexed, *, component: Component, index_values: IndexValues) -> Expr:
        """Expand the indexed expression with the component of the multi-index."""
        A, ii = o.ufl_operands
        assert isinstance(ii, MultiIndex)
        return self._expand(A, self._multi_index_values(ii, index_values), index_values)

    @process.register(ComponentTensor)
    def _(self, o: ComponentTensor, *, component: Component, index_values: IndexValues) -> Expr:
        """Expand the scalar expression with indices equal to the component."""
        expression, indices = o.ufl_operands
        if expression.ufl_shape != ():
            raise ValueError("Expecting scalar base expression.")
        if len(indices) != len(component):
            raise ValueError("Index/component mismatch.")
        assigned = tuple((i.count(), v) for i, v in zip(indices, component))
        return self._expand(expression, (), (*index_values, *assigned))

    @process.register(ListTensor)
    def _(self, o: ListTensor, *, component: Component, index_values: IndexValues) -> Expr:
        """Expand the subtensor picked by the first component."""
        c0, *c1 = component
        return self._expand(o.ufl_operands[c0], tuple(c1), index_values)

    @process.register(Grad)
    def _(self, o: Grad, *, component: Component, index_values: IndexValues) -> Expr:
        """Index a derivative of a terminal by the component."""
        (f,) = o.ufl_operands
        if not isinstance(f, Terminal | Grad):
            raise ValueError("Expecting expand_derivatives to have been applied.")
        # No need to visit child as long as it is on the form [Grad]([Grad](terminal))
        return o[component]

    @process.register(Variable)
    def _(self, o: Variable, *, component: Component, index_values: IndexValues) -> Expr:
        """Expand the expression of a variable.

        A component of a variable is not the variable, so the variable is stripped.
        """
        expression, _ = o.ufl_operands
        return self._expand(expression, component, index_values)


def expand_indices(e: Expr | BaseForm) -> Expr | BaseForm:
    """Expand free indices to fixed indices in an expression or in the integrands of a form."""
    expander = IndexExpander()
    return map_integrands(lambda expr: expander(expr, component=(), index_values=()), e)
