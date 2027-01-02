"""Remove conj, real, and imag nodes from a form."""

from functools import singledispatchmethod
from typing import overload

from ufl.algorithms.map_integrands import map_integrands
from ufl.classes import BaseForm, ComplexValue, Conj, Expr, Form, Imag, Integral, Real, Terminal
from ufl.corealg.dag_traverser import DAGTraverser


class ComplexNodeRemoval(DAGTraverser[Expr]):
    """Replaces complex operator nodes with their children."""

    @singledispatchmethod
    def process(self, o: Expr) -> Expr:
        """Process an expression node."""
        return super().process(o)

    @process.register
    @DAGTraverser.postorder
    def _(self, o: Expr, *ops: Expr) -> Expr:
        """Reuse an expression if none of its operands changed."""
        if all(a is b for a, b in zip(o.ufl_operands, ops)):
            return o
        return o._ufl_expr_reconstruct_(*ops)

    @process.register
    def _(self, t: Terminal) -> Terminal:
        """Apply to a terminal."""
        if isinstance(t, ComplexValue):
            raise ValueError("Unexpected complex value in real expression.")
        return t

    @process.register
    @DAGTraverser.postorder
    def _(self, o: Conj, a: Expr) -> Expr:
        """Apply to conj."""
        return a

    @process.register
    @DAGTraverser.postorder
    def _(self, o: Real, a: Expr) -> Expr:
        """Apply to real."""
        return a

    @process.register
    @DAGTraverser.postorder
    def _(self, o: Imag, a: Expr) -> Expr:
        """Apply to imag."""
        raise ValueError("Unexpected imag in real expression.")


@overload
def remove_complex_nodes(expr: Form) -> Form: ...


@overload
def remove_complex_nodes(expr: Integral) -> Integral: ...


@overload
def remove_complex_nodes(expr: Expr) -> Expr: ...


@overload
def remove_complex_nodes(expr: BaseForm) -> BaseForm | Expr: ...


def remove_complex_nodes(expr: Expr | BaseForm | Integral) -> Expr | BaseForm | Integral:
    """Replaces complex operator nodes with their children.

    This is called during compute_form_data if the compiler wishes to
    compile real-valued forms. In essence this strips all trace of
    complex support from the preprocessed form.
    """
    return map_integrands(ComplexNodeRemoval(), expr)
