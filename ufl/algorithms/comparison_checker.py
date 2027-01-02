"""Algorithm to check for 'comparison' nodes in a form when the user is in 'complex mode'."""

from functools import singledispatchmethod
from typing import Any, overload

from ufl.algebra import Abs, Imag, Power, Real
from ufl.algorithms.ad import expand_derivatives
from ufl.algorithms.map_integrands import map_integrands
from ufl.argument import Argument
from ufl.conditional import GE, GT, LE, LT, MaxValue, MinValue
from ufl.constantvalue import RealValue, Zero
from ufl.core.expr import Expr
from ufl.core.multiindex import MultiIndex
from ufl.core.terminal import Terminal
from ufl.corealg.dag_traverser import DAGTraverser
from ufl.corealg.traversal import traverse_unique_terminals
from ufl.form import BaseForm, Form
from ufl.geometry import GeometricQuantity
from ufl.indexed import Indexed
from ufl.integral import Integral
from ufl.mathfunctions import Sqrt
from ufl.variable import Label


def _can_evaluate(t: Terminal) -> bool:
    """Return whether a terminal can be evaluated without a mapping."""
    return (
        isinstance(t, Label)  # Not evaluated
        or type(t).evaluate is not Terminal.evaluate
        or hasattr(t, "ufl_evaluate")
        or t._ufl_converted_value_() is not None
    )


class CheckComparisons(DAGTraverser[Expr]):
    """Raises an error if comparisons are done with complex quantities.

    If quantities are real, adds the Real operator to the compared quantities.

    Terminals that are real are RealValue, Zero, and Argument
    (even in complex FEM, the basis functions are real)
    Operations that produce reals are Abs, Real, Imag.
    Scalar terminals default to complex, and Sqrt, Pow (defensively) imply complex.
    Indexing metadata does not affect scalar type propagation.
    Otherwise, operators preserve the type of their operands.
    """

    def __init__(self, **kwargs: Any) -> None:
        """Initialise."""
        super().__init__(**kwargs)
        self.nodetype: dict[Expr, str] = {}

    @singledispatchmethod
    def process(self, o: Expr, **kwargs: Any) -> Expr:
        """Process an expression node."""
        return super().process(o, **kwargs)

    @process.register
    @DAGTraverser.postorder
    def _(self, o: Expr, *operands: Expr, **kwargs: Any) -> Expr:
        """Defaults expressions to complex unless they only act on real quantities.

        Overridden for specific operators. Rebuilds objects if necessary.
        """
        types = {self.nodetype[operand] for operand in operands}

        if types:
            t = "complex" if "complex" in types else "real"
        else:
            t = "complex"

        result = self.reconstruct_if_changed(o, *operands)
        self.nodetype[result] = t
        return result

    @process.register
    @DAGTraverser.postorder
    def _(self, o: LT | GT | LE | GE, *operands: Expr, **kwargs: Any) -> Expr:
        """Compare."""
        types = {self.nodetype[operand] for operand in operands}

        if "complex" in types:
            raise ComplexComparisonError("Ordering undefined for complex values.")
        else:
            result = o._ufl_expr_reconstruct_(*map(Real, operands))
            self.nodetype[result] = "bool"
            return result

    @process.register
    @DAGTraverser.postorder
    def _(self, o: MaxValue | MinValue, *operands: Expr, **kwargs: Any) -> Expr:
        """Apply to max_value."""
        types = {self.nodetype[operand] for operand in operands}

        if "complex" in types:
            name = "max" if isinstance(o, MaxValue) else "min"
            raise ComplexComparisonError(f"You can't compare complex numbers with {name}.")
        else:
            result = o._ufl_expr_reconstruct_(*map(Real, operands))
            self.nodetype[result] = "bool"
            return result

    @process.register
    @DAGTraverser.postorder
    def _(self, o: Real | Imag, *operands: Expr, **kwargs: Any) -> Expr:
        """Apply to real."""
        result = self.reconstruct_if_changed(o, *operands)
        self.nodetype[result] = "real"
        return result

    @process.register
    @DAGTraverser.postorder
    def _(self, o: Sqrt, *operands: Expr, **kwargs: Any) -> Expr:
        """Apply to sqrt."""
        result = self.reconstruct_if_changed(o, *operands)
        self.nodetype[result] = "complex"
        return result

    @process.register
    @DAGTraverser.postorder
    def _(self, o: Power, base: Expr, exponent: Expr, **kwargs: Any) -> Expr:
        """Apply to power."""
        result = self.reconstruct_if_changed(o, base, exponent)
        self.nodetype[result] = "complex"

        # The result is real for a real base and an integer exponent. Only an
        # exponent whose terminals all have a value can be checked. Derivatives
        # are expanded first, since this can remove terminals without a value.
        if self.nodetype[base] == "real":
            try:
                expanded = expand_derivatives(exponent)
            except Exception:
                return result
            if all(_can_evaluate(t) for t in traverse_unique_terminals(expanded)):
                try:
                    value = float(exponent)
                    if int(value) == value:
                        self.nodetype[result] = "real"
                except TypeError:
                    pass

        return result

    @process.register
    @DAGTraverser.postorder
    def _(self, o: Abs, *operands: Expr, **kwargs: Any) -> Expr:
        """Apply to abs."""
        result = self.reconstruct_if_changed(o, *operands)
        self.nodetype[result] = "real"
        return result

    @process.register
    def _(self, term: Terminal, **kwargs: Any) -> Terminal:
        """Apply to terminal."""
        # default terminals to complex, except the ones we *know* are real
        if isinstance(term, RealValue | Zero | Argument | GeometricQuantity):
            self.nodetype[term] = "real"
        else:
            self.nodetype[term] = "complex"
        return term

    @process.register
    def _(self, index: MultiIndex, **kwargs: Any) -> MultiIndex:
        """Ignore indexing metadata when determining scalar type."""
        self.nodetype[index] = "real"
        return index

    @process.register
    @DAGTraverser.postorder
    def _(self, o: Indexed, expr: Expr, multiindex: MultiIndex, **kwargs: Any) -> Expr:
        """Apply to indexed."""
        result = self.reconstruct_if_changed(o, expr, multiindex)
        self.nodetype[result] = self.nodetype[expr]
        return result


@overload
def do_comparison_check(form: Form) -> Form: ...


@overload
def do_comparison_check(form: Integral) -> Integral: ...


@overload
def do_comparison_check(form: Expr) -> Expr: ...


@overload
def do_comparison_check(form: BaseForm) -> BaseForm | Expr: ...


def do_comparison_check(form: Expr | BaseForm | Integral) -> Expr | BaseForm | Integral:
    """Raises an error if invalid comparison nodes exist."""
    return map_integrands(CheckComparisons(), form)


class ComplexComparisonError(BaseException):
    """Complex compariseon exception."""
