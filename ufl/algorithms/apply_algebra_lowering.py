"""Algorithm for expanding compound expressions."""

# Copyright (C) 2008-2016 Martin Sandve Alnæs and Anders Logg
#
# This file is part of UFL (https://www.fenicsproject.org)
#
# SPDX-License-Identifier:    LGPL-3.0-or-later
#
# Modified by Anders Logg, 2009-2010

from functools import singledispatchmethod
from typing import overload

import ufl.classes
from ufl.algorithms.map_integrands import map_integrands
from ufl.classes import Conj, Grad, Product
from ufl.compound_expressions import cofactor_expr, determinant_expr, deviatoric_expr, inverse_expr
from ufl.core.base_form_operator import BaseFormOperator
from ufl.core.multiindex import Index, indices
from ufl.corealg.dag_traverser import DAGTraverser
from ufl.differentiation import BaseFormOperatorDerivative
from ufl.form import Form
from ufl.tensors import as_matrix, as_tensor, as_vector


class LowerCompoundAlgebra(DAGTraverser[ufl.classes.Expr | ufl.classes.BaseForm]):
    """Expands high level compound operators to equivalent representations using basic operators."""

    @singledispatchmethod
    def process(
        self, o: ufl.classes.Expr | ufl.classes.BaseForm
    ) -> ufl.classes.Expr | ufl.classes.BaseForm:
        """Process ``o``."""
        return super().process(o)

    @process.register
    def _(
        self, o: ufl.classes.Expr | ufl.classes.BaseForm
    ) -> ufl.classes.Expr | ufl.classes.BaseForm:
        return self.reuse_if_untouched(o)

    @process.register
    def _(self, o: Form) -> Form:
        """Lower tensor algebra in the integrands of a nested Form."""
        return map_integrands(self, o)

    @process.register
    def _(self, o: BaseFormOperator) -> BaseFormOperator:
        """Lower tensor algebra in an operator's operands and argument slots."""
        operands = tuple(self(op) for op in o.ufl_operands)
        slots = tuple(self(slot) for slot in o.argument_slots())
        if operands == o.ufl_operands and slots == o.argument_slots():
            return o
        return o._ufl_expr_reconstruct_(*operands, argument_slots=slots)

    @process.register
    def _(self, o: BaseFormOperatorDerivative) -> ufl.classes.Expr:
        """Traverse the operands that define an operator derivative."""
        return self.reuse_if_untouched(o)

    # ------------ Compound tensor operators

    @process.register
    @DAGTraverser.postorder
    def _(self, o: ufl.classes.Trace, A: ufl.classes.Expr) -> ufl.classes.Expr:
        """Lower a trace."""
        i = Index()
        return A[i, i]

    @process.register
    @DAGTraverser.postorder
    def _(self, o: ufl.classes.Transposed, A: ufl.classes.Expr) -> ufl.classes.Expr:
        """Lower a transposed."""
        i, j = indices(2)
        return as_tensor(A[i, j], (j, i))

    @process.register
    @DAGTraverser.postorder
    def _(self, o: ufl.classes.Deviatoric, A: ufl.classes.Expr) -> ufl.classes.Expr:
        """Lower a deviatoric."""
        return deviatoric_expr(A)

    @process.register
    @DAGTraverser.postorder
    def _(self, o: ufl.classes.Skew, A: ufl.classes.Expr) -> ufl.classes.Expr:
        """Lower a skew."""
        i, j = indices(2)
        return as_matrix((A[i, j] - A[j, i]) / 2, (i, j))

    @process.register
    @DAGTraverser.postorder
    def _(self, o: ufl.classes.Sym, A: ufl.classes.Expr) -> ufl.classes.Expr:
        """Lower a sym."""
        i, j = indices(2)
        return as_matrix((A[i, j] + A[j, i]) / 2, (i, j))

    @process.register
    @DAGTraverser.postorder
    def _(self, o: ufl.classes.Cross, a: ufl.classes.Expr, b: ufl.classes.Expr) -> ufl.classes.Expr:
        """Lower a cross."""

        def c(i: int, j: int) -> ufl.classes.Expr:
            return Product(a[i], b[j]) - Product(a[j], b[i])

        return as_vector((c(1, 2), c(2, 0), c(0, 1)))

    @process.register
    @DAGTraverser.postorder
    def _(self, o: ufl.classes.Perp, a: ufl.classes.Expr) -> ufl.classes.Expr:
        """Lower a perp."""
        return as_vector([-a[1], a[0]])

    @process.register
    @DAGTraverser.postorder
    def _(self, o: ufl.classes.Dot, a: ufl.classes.Expr, b: ufl.classes.Expr) -> ufl.classes.Expr:
        """Lower a dot."""
        ai = indices(len(a.ufl_shape) - 1)
        bi = indices(len(b.ufl_shape) - 1)
        k = (Index(),)
        # Creates a single IndexSum over a Product
        s = a[ai + k] * b[k + bi]
        return as_tensor(s, ai + bi)

    @process.register
    @DAGTraverser.postorder
    def _(self, o: ufl.classes.Inner, a: ufl.classes.Expr, b: ufl.classes.Expr) -> ufl.classes.Expr:
        """Lower an inner."""
        ash = a.ufl_shape
        bsh = b.ufl_shape
        if ash != bsh:
            raise ValueError("Nonmatching shapes.")
        ii = indices(len(ash))
        # Creates multiple IndexSums over a Product
        s = a[ii] * Conj(b[ii])
        return s

    @process.register
    @DAGTraverser.postorder
    def _(self, o: ufl.classes.Outer, a: ufl.classes.Expr, b: ufl.classes.Expr) -> ufl.classes.Expr:
        """Lower an outer."""
        ii = indices(len(a.ufl_shape))
        jj = indices(len(b.ufl_shape))
        # Create a Product with no shared indices
        s = Conj(a[ii]) * b[jj]
        return as_tensor(s, ii + jj)

    @process.register
    @DAGTraverser.postorder
    def _(self, o: ufl.classes.Determinant, A: ufl.classes.Expr) -> ufl.classes.Expr:
        """Lower a determinant."""
        return determinant_expr(A)

    @process.register
    @DAGTraverser.postorder
    def _(self, o: ufl.classes.Cofactor, A: ufl.classes.Expr) -> ufl.classes.Expr:
        """Lower a cofactor."""
        return cofactor_expr(A)

    @process.register
    @DAGTraverser.postorder
    def _(self, o: ufl.classes.Inverse, A: ufl.classes.Expr) -> ufl.classes.Expr:
        """Lower an inverse."""
        return inverse_expr(A)

    # ------------ Compound differential operators

    @process.register
    @DAGTraverser.postorder
    def _(self, o: ufl.classes.Div, a: ufl.classes.Expr) -> ufl.classes.Expr:
        """Lower a div."""
        i = Index()
        return a[..., i].dx(i)

    @process.register
    @DAGTraverser.postorder
    def _(self, o: ufl.classes.NablaDiv, a: ufl.classes.Expr) -> ufl.classes.Expr:
        """Lower a nabla_div."""
        i = Index()
        return a[i, ...].dx(i)

    @process.register
    @DAGTraverser.postorder
    def _(self, o: ufl.classes.NablaGrad, a: ufl.classes.Expr) -> ufl.classes.Expr:
        """Lower a nabla_grad."""
        sh = a.ufl_shape
        if sh == ():
            return Grad(a)
        else:
            j = Index()
            ii = tuple(indices(len(sh)))
            return as_tensor(a[ii].dx(j), (j,) + ii)

    @process.register
    @DAGTraverser.postorder
    def _(self, o: ufl.classes.Curl, a: ufl.classes.Expr) -> ufl.classes.Expr:
        """Lower a curl."""

        # o = curl a = "[a.dx(1), -a.dx(0)]"            if a.ufl_shape == ()
        # o = curl a = "cross(nabla, (a0, a1, 0))[2]" if a.ufl_shape == (2,)
        # o = curl a = "cross(nabla, a)"              if a.ufl_shape == (3,)
        def c(i: int, j: int) -> ufl.classes.Expr:
            """A component of curl."""
            return a[j].dx(i) - a[i].dx(j)

        sh = a.ufl_shape
        if sh == ():
            return as_vector((a.dx(1), -a.dx(0)))
        if sh == (2,):
            return c(0, 1)
        if sh == (3,):
            return as_vector((c(1, 2), c(2, 0), c(0, 1)))
        raise ValueError(f"Invalid shape {sh} of curl argument.")


@overload
def apply_algebra_lowering(expr: Form, preserve_types: tuple[type, ...] = ()) -> Form: ...


@overload
def apply_algebra_lowering(
    expr: ufl.classes.Expr, preserve_types: tuple[type, ...] = ()
) -> ufl.classes.Expr: ...


@overload
def apply_algebra_lowering(
    expr: ufl.classes.BaseForm, preserve_types: tuple[type, ...] = ()
) -> ufl.classes.BaseForm | ufl.classes.Expr: ...


def apply_algebra_lowering(
    expr: ufl.classes.Expr | ufl.classes.BaseForm, preserve_types: tuple[type, ...] = ()
) -> ufl.classes.Expr | ufl.classes.BaseForm:
    """Expand tensor algebra into index notation.

    Args:
        expr: The expression whose compound operators are to be lowered.
        preserve_types: Types whose operators are preserved while their operands are lowered.
            Subclasses of these types are also preserved.

    Returns:
        The expression with compound tensor operators lowered.
    """
    return map_integrands(LowerCompoundAlgebra(preserve_types=preserve_types), expr)
