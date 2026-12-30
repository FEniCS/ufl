"""This module defines the Interpolate class."""

# Copyright (C) 2021 Nacime Bouziani
#
# This file is part of UFL (https://www.fenicsproject.org)
#
# SPDX-License-Identifier:    LGPL-3.0-or-later
#
# Modified by Nacime Bouziani, 2021-2022

import hashlib
from collections import defaultdict
from typing import Any, Self

from ufl.argument import Argument, BaseArgument, Coargument
from ufl.coefficient import Cofunction
from ufl.constantvalue import as_ufl
from ufl.core.base_form_operator import BaseFormOperator, _split_dual_slot_arguments
from ufl.core.expr import Expr
from ufl.core.ufl_type import ufl_type
from ufl.domain import AbstractDomain
from ufl.duals import is_dual
from ufl.form import BaseForm
from ufl.functionspace import AbstractFunctionSpace
from ufl.utils.counted import Counted


@ufl_type
class Interpolate(BaseFormOperator):
    """Symbolic representation of the interpolation operator."""

    _subdomain_data: dict[AbstractDomain | None, dict[str, list[Any]]] | None
    _terminal_numbering: dict[BaseArgument | Counted, int] | None
    _signature: str | None

    def __init__(self, expr: Expr | complex, v: AbstractFunctionSpace | BaseForm) -> None:
        """Initialise.

        Args:
            expr: a UFL expression to interpolate.
            v: the FunctionSpace to interpolate into or the Coargument
                defined on the dual of the FunctionSpace to interpolate into.
        """
        from ufl.algorithms import extract_arguments

        expr = as_ufl(expr)

        if isinstance(expr, BaseForm):
            coarguments = [a for a in expr.arguments() if isinstance(a, Coargument)]
            if len(coarguments) != 1:
                raise ValueError("Expecting a primal expression to interpolate.")
            expr_args = [a for a in expr.arguments() if not isinstance(a, Coargument)]
        else:
            expr_args = extract_arguments(expr)
        expr_arg_numbers = {arg.number() for arg in expr_args}

        if isinstance(v, AbstractFunctionSpace):
            if is_dual(v):
                raise ValueError("Expecting a primal function space.")
            # Take the lowest free number, so that an expression linear in
            # several arguments stays representable.
            n = min(set(range(len(expr_arg_numbers) + 1)) - expr_arg_numbers)
            # On a dual space this makes a Coargument, which a type checker cannot see
            v = Argument(v.dual(), n)  # type: ignore[assignment]
        elif not isinstance(v, BaseForm):
            raise ValueError("Expecting the second argument to be FunctionSpace or BaseForm.")
        assert isinstance(v, BaseForm)
        contracted, free = _split_dual_slot_arguments(v, expr_args)
        if contracted is None:
            raise ValueError(
                "Expecting the second argument to have a primal Argument, "
                "which the interpolated expression replaces."
            )
        dual_arg_numbers = {arg.number() for arg in free}

        # Check valid argument numbering
        if expr_arg_numbers & dual_arg_numbers:
            raise ValueError("Same argument numbers in first and second operands to interpolate.")

        # Reversed order convention
        argument_slots = (v, expr)
        # Get the primal space (V** = V)
        function_space = contracted.ufl_function_space()
        self._function_space = function_space

        # Set the operand as `expr` for DAG traversal purpose.
        operand = expr
        BaseFormOperator.__init__(
            self, operand, function_space=function_space, argument_slots=argument_slots
        )
        self._cache: dict[Any, Any] = {}
        self._signature = None
        self._subdomain_data = None
        self._terminal_numbering = None

    def _analyze_form_arguments(self) -> None:
        """Analyze arguments and coefficients in the interpolation."""
        from ufl.algorithms.analysis import extract_coefficients

        super()._analyze_form_arguments()
        self._coefficients = tuple(extract_coefficients(self))

    def subdomain_data(self) -> dict[AbstractDomain | None, dict[str, list[Any]]]:
        """Return cell-iteration subdomain data for the target domain."""
        if self._subdomain_data is None:
            domain = self._function_space.ufl_domain()
            self._subdomain_data = {domain: {"cell": [None]}}
        return self._subdomain_data

    def terminal_numbering(self) -> dict[BaseArgument | Counted, int]:
        """Return a contiguous numbering for counted interpolation objects."""
        from ufl.algorithms.analysis import extract_type
        from ufl.utils.counted import Counted
        from ufl.utils.sorting import sorted_by_count

        if self._terminal_numbering is None:
            exprs_by_type = defaultdict(set)
            for counted_expr in extract_type(self, Counted):
                exprs_by_type[counted_expr._counted_class].add(counted_expr)

            numbering: dict[BaseArgument | Counted, int] = {
                expression: i for i, expression in enumerate(self.arguments())
            }
            numbering.update({expression: i for i, expression in enumerate(self.coefficients())})
            for expressions in exprs_by_type.values():
                for i, expression in enumerate(sorted_by_count(expressions)):
                    numbering.setdefault(expression, i)
            self._terminal_numbering = numbering
        return self._terminal_numbering

    def signature(self) -> str:
        """Return a numbering-independent signature for compiler caches."""
        from ufl.algorithms.signature import compute_expression_signature
        from ufl.form import Form, FormSum

        if self._signature is None:
            renumbering: dict[Any, int] = {domain: i for i, domain in enumerate(self.ufl_domains())}
            renumbering.update(self.terminal_numbering())

            def signature(slot: Expr | BaseForm) -> object:
                if isinstance(slot, Interpolate):
                    return "Interpolate", slot.signature()
                if isinstance(slot, Form):
                    return "Form", slot.signature()
                if isinstance(slot, FormSum):
                    return "FormSum", tuple(
                        (signature(component), signature(as_ufl(weight)))
                        for component, weight in zip(slot.components(), slot.weights())
                    )
                if isinstance(slot, Coargument | Cofunction):
                    kind = type(slot).__name__
                    slot = Argument(slot.ufl_function_space().dual(), 0)
                    renumbering[slot] = 0
                    return kind, compute_expression_signature(slot, renumbering)
                if isinstance(slot, BaseForm):
                    return type(slot).__name__, tuple(
                        signature(operand) for operand in slot.ufl_operands
                    )
                return compute_expression_signature(slot, renumbering)

            signatures = (
                repr(self.ufl_element()),
                *(signature(slot) for slot in self.argument_slots()),
            )
            self._signature = hashlib.sha512(str(signatures).encode("utf-8")).hexdigest()
        return self._signature

    def _ufl_expr_reconstruct_(  # type: ignore[override]
        self,
        expr: Expr,
        v: AbstractFunctionSpace | BaseForm | None = None,
        argument_slots: tuple[Any, ...] | None = None,
        **add_kwargs: Any,
    ) -> Self:
        """Return a new object of the same type with new operands."""
        from ufl.algorithms.analysis import extract_type

        if argument_slots is not None:
            v, expr = argument_slots
        vstar = self.argument_slots()[0]
        v = v or vstar
        if v == vstar and isinstance(v, Coargument):
            numbers = {a.number() for a in extract_type(expr, Argument, True)}
            if v.number() in numbers:
                # A Coargument that clashes with a new Argument of expr is bound,
                # so it takes the lowest number that expr leaves free.
                v = v.reconstruct(number=min(set(range(len(numbers) + 1)) - numbers))
        return type(self)(expr, v, **add_kwargs)

    def __repr__(self) -> str:
        """Default repr string construction for Interpolate."""
        r = "Interpolate("
        r += ", ".join(repr(arg) for arg in reversed(self.argument_slots()))
        r += f"; {self.ufl_function_space()!r})"
        return r

    def __str__(self) -> str:
        """Default str string construction for Interpolate."""
        s = "Interpolate("
        s += ", ".join(str(arg) for arg in reversed(self.argument_slots()))
        s += f"; {self.ufl_function_space()})"
        return s


# Helper function
def interpolate(expr: Expr | complex, v: AbstractFunctionSpace | BaseForm) -> Interpolate:
    """Create symbolic representation of the interpolation operator.

    Args:
        expr:
            a UFL expression to interpolate.
        v:
            the FunctionSpace to interpolate into or the Coargument
            defined on the dual of the FunctionSpace to interpolate into.

    """
    return Interpolate(expr, v)
