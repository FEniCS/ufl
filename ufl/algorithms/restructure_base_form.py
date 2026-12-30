"""Restructure BaseForms so that each operand can be assembled independently."""

# Copyright (C) 2026 Pablo Brubeck
#
# This file is part of UFL (https://www.fenicsproject.org)
#
# SPDX-License-Identifier:    LGPL-3.0-or-later

from collections import defaultdict
from collections.abc import Iterable
from functools import singledispatchmethod
from math import inf
from typing import Any

from ufl.action import Action
from ufl.adjoint import Adjoint
from ufl.algebra import Conj, Division, Product, Sum
from ufl.algorithms.ad import expand_coefficient_derivatives
from ufl.algorithms.analysis import extract_type
from ufl.algorithms.map_integrands import map_integrands
from ufl.algorithms.replace import replace
from ufl.algorithms.traversal import iter_expressions
from ufl.argument import Argument, Coargument
from ufl.checks import _base_form_operator_types, _is_scaling_constant
from ufl.constantvalue import Zero
from ufl.core.base_form_operator import (
    BaseFormOperator,
    _number_contracted_argument,
    _split_dual_slot_arguments,
)
from ufl.core.expr import Expr
from ufl.core.ufl_type import registry
from ufl.corealg.dag_traverser import DAGTraverser
from ufl.corealg.traversal import cutoff_unique_post_traversal, unique_pre_traversal
from ufl.differentiation import (
    BaseFormDerivative,
    BaseFormOperatorDerivative,
    CoefficientDerivative,
)
from ufl.duals import is_primal
from ufl.form import BaseForm, Form, FormSum
from ufl.formoperators import default_direction_number, derivative


def _rank(o: Expr | BaseForm) -> int:
    """Return the form rank, treating coefficient expressions as rank one."""
    return len(o.arguments()) if isinstance(o, BaseForm) else 1


class BaseFormRestructurer(DAGTraverser[Expr | BaseForm]):
    """Split operator compositions, associate Actions and compose their operands.

    ``Action(A, x)`` is the product ``A x``. A rank-one left operand enters through the
    antilinear slot, so ``Action(x, A)`` is the row ``x^H A``, whose Adjoint is the column
    ``A^H x``. The operands of an Action are restructured first, and the first rule that
    matches applies. An Action numbers its free arguments as its operands do, whereas a
    Form or operator composed with an operand numbers them from zero. Rank and function
    spaces are preserved. Association follows the ordered free arguments: contract into
    the factor that supplies the argument consumed by the outer Action. The matrix identities
    below assume that the free arguments follow the order of the factors.

    Here ``N`` is an operator, ``v*`` its Coargument and ``uhat`` an Argument in a primal
    slot, numbered as subscripted. ``x`` has rank one, ``L`` is a rank one BaseForm and
    ``w`` a rank one expression. ``A`` and ``B`` have rank two, except that the left
    operand of a chain can have a higher rank. ``F`` is a Form, ``c`` and ``d`` are
    weights and ``y + z`` is an expression Sum. Composing comes before distributing,
    so an operand composes with a sum whole. A product or sum of rank-two operands stays as it
    is, since its assembly cost depends on information unavailable here.

    =================================  ===================================================
    Expression                         Result
    =================================  ===================================================
    ``Action(Adjoint(A), x)``          ``Adjoint(Action(x, A))``
    ``Action(x, Adjoint(A))``          ``Action(A, x)``
    ``Action(x, Action(A, B))``        ``Action(Action(x, A), B)``
    ``Action(Action(A, B), x)``        ``Action(A, Action(B, x))``
    ``Action(c * A + d * B, x)``       ``c * Action(A, x) + d * Action(B, x)``
    ``Action(x, c * A + d * B)``       ``c * Action(x, A) + d * Action(x, B)``
    ``Action(L, N(u; v_0*, uhat_1))``  ``N(u; L, uhat_0)``
    ``Action(w, N(u; v_1*, uhat_0))``  ``N(u; v_0*, w)``
    ``Action(N(u; v_1*, uhat_0), L)``  ``N(u; L, uhat_0)``
    ``Action(N(u; v_0*, uhat_1), w)``  ``N(u; v_0*, w)``
    ``Action(F(v_0, v_1), w)``         ``F(v_0, w)``
    ``Action(w, F(v_0, v_1))``         ``conj(F(w, v_0))``
    ``Action(F(v_0, v_1), N)``         ``F(v_0, N)``
    ``Action(N, F(v_0, v_1))``         ``conj(F(N, v_1))``
    ``Action(y + z, A)``               ``Action(y, A) + Action(z, A)``
    ``Action(A, y + z)``               ``Action(A, y) + Action(A, z)``
    =================================  ===================================================

    The rules for operators follow, where ``B`` has rank two, ``A`` is a Form or has rank
    above one and ``w_i`` is an Argument numbered ``i``. An operator with one rank-two
    primal slot ``B`` is split first. A Form and an expression compose only if each operator
    in the expression has rank at most ``max_composed_rank``. Otherwise a rank-one Form
    stays in the dual slot of the operator, the Action of a Form of higher rank is kept,
    and an operator in the integrand of a Form moves out into an Action.
    The primal-slot split shown below assumes that the Coargument of ``B`` is first.
    If it is last, reverse the Action operands to contract the same output.

    ============================  ===============================================
    Expression                    Result
    ============================  ===============================================
    ``N(u; v*, B)``               ``Action(N(u; v*, uhat), B)``
    ``N(u; A, w_0)``              ``Action(N(u; vhat, w_0), A)``
    ``N(u; A, w_1)``              ``Action(A, N(u; vhat, w_1))``
    ``Adjoint(N(u; v_0*, w_1))``  ``N(u; v_1*, w_0)``
    ``Adjoint(F(x, v_0))``        ``F(x, v_0)``
    ============================  ===============================================
    """

    def __init__(self, max_composed_rank: int = 1, **kwargs: Any) -> None:
        """Initialise.

        Args:
            max_composed_rank: The highest rank of an operator that composes with a Form.
            kwargs: Passed to the DAGTraverser.
        """
        super().__init__(**kwargs)
        self.max_composed_rank = max_composed_rank

    def composable(self, operand: Expr | BaseForm) -> bool:
        """Return whether an operand may compose with a Form.

        An expression composes if each operator in it has rank at most ``max_composed_rank``.
        """
        if not isinstance(operand, Expr):
            return True
        operators = extract_type(operand, BaseFormOperator)
        return all(_rank(N) <= self.max_composed_rank for N in operators)

    def compose(self, left: Expr | BaseForm, right: Expr | BaseForm) -> Expr | BaseForm:
        """Return ``left(right)`` if ``left`` is a Form, else ``right(left)``.

        The Form takes the other operand into its last or first argument, as
        ``Action(left, right)`` contracts. A function ``left`` leaves the linear slot of
        ``right`` free, so it gives ``conj(right(left))`` to keep the test argument
        antilinear. Free arguments are renumbered from zero, and each bound Coargument
        takes the lowest number its operator leaves free. The Action of an operator
        that is not composable is kept.
        """
        if not (self.composable(left) and self.composable(right)):
            return Action(left, right)

        left_free = left.arguments()[:-1] if isinstance(left, BaseForm) else ()
        right_free = right.arguments()[1:] if isinstance(right, BaseForm) else ()
        # An Action keeps the numbers of its free arguments, which need not
        # follow their positions, so renumber them in the order of their numbers.
        free = sorted((*left_free, *right_free), key=lambda a: a.number())
        mapping = {a: a.reconstruct(number=i) for i, a in enumerate(free)}
        used: defaultdict[Coargument, set[int]] = defaultdict(set)
        for operand in (left, right):
            for e in iter_expressions(operand):
                for N in unique_pre_traversal(e):
                    if not isinstance(N, BaseFormOperator):
                        continue
                    vstar, *slots = N.argument_slots()
                    if not isinstance(vstar, Coargument):
                        continue
                    for slot in (*N.ufl_operands, *slots):
                        arguments = extract_type(slot, Argument, True)
                        used[vstar].update(mapping.get(a, a).number() for a in arguments)
        for vstar, numbers in used.items():
            mapping[vstar] = vstar.reconstruct(number=min(set(range(len(numbers) + 1)) - numbers))

        if isinstance(left, Form):
            return replace(left, {**mapping, left.arguments()[-1]: replace(right, mapping)})
        if isinstance(right, Form):
            composed = replace(right, {**mapping, right.arguments()[0]: replace(left, mapping)})
            if not isinstance(left, BaseForm):
                return map_integrands(Conj, composed)
            if isinstance(left, BaseFormOperator) and _rank(left) == 1:
                if is_primal(left.ufl_function_space()):
                    return map_integrands(Conj, composed)
            return composed
        raise ValueError("Expecting a Form operand.")

    def column_sum(self, rows: Iterable[BaseForm], weights: Iterable[Expr | complex]) -> BaseForm:
        """Return the column conj(c) A^H x + conj(d) B^H x of the sum of rows c x^H A + d x^H B.

        Composing a row with its left operand gives the column, so such a row stays as it is.
        """
        columns = [r if r.arguments()[0].number() == 0 else self(Adjoint(r)) for r in rows]
        # FormSum expects BaseForm components. The declared type of a restructured Adjoint
        # also allows an expression that is not a form, which is not ruled out here.
        return FormSum(*zip(columns, map(Conj, weights)))  # type: ignore[arg-type]

    @singledispatchmethod
    def process(self, o: Expr | BaseForm) -> Expr | BaseForm:
        """Process ``o``."""
        return super().process(o)

    @process.register
    def _(self, o: BaseForm) -> BaseForm:
        """Leave terminal BaseForms unchanged."""
        return o

    @process.register
    def _(self, o: Form) -> Expr | BaseForm:
        """Move an operator that does not compose with a Form out of its integrand.

        Take the first operator ``N(u; v*, w)`` that occurs outside all other operators, and
        split ``F`` into ``replace(F, {N: 0}) + Action(dF/dN[Nhat], N(u; vhat, w))``. Put
        ``N`` on the left of the Action instead if its primal slots use the lowest argument
        number. Then restructure both terms again, to move out the other operators.

        The split is exact because ``F`` is linear in an operator with an Argument in a
        primal slot. The Action puts ``N`` back in the place of the Argument ``Nhat``.

        Return ``F`` unchanged if its integrands contain unexpanded derivatives, since the
        operators to move out appear only after ``restructure_base_form`` expands them.
        """
        if extract_type(o, CoefficientDerivative):
            return o
        cutoff_types = _base_form_operator_types(len(registry))
        # Collect the outermost operators, with a traversal that stops at each operator.
        outermost = {
            e
            for itg in iter_expressions(o)
            for e in cutoff_unique_post_traversal(itg, cutoff_types)
        }
        # Find the first operator to move out. Skip one with a Cofunction or a Form in its dual
        # slot, since no function space then holds an Argument for it. Skip one without slot
        # arguments, since the Form need not be linear in it.
        N = next(
            (
                op
                for op in o.base_form_operators()
                if op in outermost
                and not self.composable(op)
                and isinstance(op.argument_slots()[0], Coargument)
                and len(op.arguments()) > 1
            ),
            None,
        )
        if N is None:
            return o
        vstar, *slots = N.argument_slots()
        slot_arguments = [a for a in N.arguments() if a != vstar]
        slot_numbers = [a.number() for a in slot_arguments]
        other_numbers = [a.number() for a in o.arguments() if a.number() not in slot_numbers]
        operator_first = min(slot_numbers) < min(other_numbers, default=inf)
        if operator_first:
            Nhat_number, vhat_number = 0, 1 + max(slot_numbers)
        else:
            Nhat_number, vhat_number = 1 + max(other_numbers, default=-1), 0
        # Reconstruct both sides of the output pairing to preserve their argument classes.
        _, output_argument = vstar.arguments()
        Nhat = output_argument.reconstruct(number=Nhat_number)
        vhat = vstar.reconstruct(number=vhat_number)
        dF = expand_coefficient_derivatives(derivative(o, N, Nhat))
        dN = N._ufl_expr_reconstruct_(*N.ufl_operands, argument_slots=(vhat, *slots))
        action = self(Action(dN, dF) if operator_first else Action(dF, dN))
        # Restructure the remainder and dF/dN[Nhat], to move out the other operators,
        # including those that occurred only inside N.
        remainder = replace(o, {N: Zero(N.ufl_shape)})
        if remainder.empty():
            return action
        return action + self(remainder)

    def expression(self, o: Expr, *operands: Expr | BaseForm) -> Expr:
        """Reconstruct ``o`` from its restructured operands, keeping its 0-form operators.

        A 0-form operator is a number, which may restructure into a Form. Only a linear
        combination of forms is a form, so any other expression keeps its operator.
        """
        kept = tuple(op if isinstance(op, Expr) else c for op, c in zip(operands, o.ufl_operands))
        if kept == o.ufl_operands:
            return o
        return o._ufl_expr_reconstruct_(*kept)

    @process.register
    @DAGTraverser.postorder
    def _(self, o: Expr, *operands: Expr | BaseForm) -> Expr:
        """Traverse expressions in operator operands and argument slots."""
        return self.expression(o, *operands)

    @process.register
    @DAGTraverser.postorder
    def _(self, o: Sum, a: Expr | BaseForm, b: Expr | BaseForm) -> Expr | BaseForm:
        """Add two forms into a FormSum, such as two restructured 0-form operators."""
        if isinstance(a, BaseForm) and isinstance(b, BaseForm):
            if not (isinstance(a, Expr) and isinstance(b, Expr)):
                return FormSum((a, 1), (b, 1))
        return self.expression(o, a, b)

    @process.register
    @DAGTraverser.postorder
    def _(self, o: Product, a: Expr | BaseForm, b: Expr | BaseForm) -> Expr | BaseForm:
        """Scale a form by a constant into a FormSum."""
        if not isinstance(a, Expr) and _is_scaling_constant(b):
            return FormSum((a, b))
        if not isinstance(b, Expr) and _is_scaling_constant(a):
            return FormSum((b, a))
        return self.expression(o, a, b)

    @process.register
    @DAGTraverser.postorder
    def _(self, o: Division, a: Expr | BaseForm, b: Expr) -> Expr | BaseForm:
        """Scale a form by the reciprocal of a constant into a FormSum."""
        if not isinstance(a, Expr) and _is_scaling_constant(b):
            return FormSum((a, 1 / b))
        return self.expression(o, a, b)

    @process.register
    @DAGTraverser.postorder
    def _(self, o: FormSum, *components: BaseForm) -> BaseForm:
        """Traverse the components of a FormSum."""
        is_row = _rank(o) == 1 and o.arguments()[0].number() > 0
        if is_row and any(c.arguments()[0].number() == 0 for c in components):
            return self.column_sum(components, o.weights())
        return FormSum(*zip(components, o.weights()))

    @process.register
    def _(self, o: BaseFormDerivative | BaseFormOperatorDerivative) -> Expr | BaseForm:
        """Restructure the operand of a derivative and renumber its direction to match."""
        operand, coefficients, directions, coefficient_derivatives = o.ufl_operands
        restructured = self(operand)
        if restructured == operand:
            return o
        # A direction numbered as a default one stays right after the free arguments.
        first = default_direction_number(operand)
        shift = default_direction_number(restructured) - first
        mapping = {
            a: a.reconstruct(number=a.number() + shift)
            for a in extract_type(directions, Argument)
            if a.number() >= first
        }
        cd = coefficient_derivatives.ufl_operands
        return derivative(
            restructured,
            coefficients.ufl_operands,
            tuple(replace(v, mapping) for v in directions.ufl_operands),
            dict(zip(cd[::2], cd[1::2])),
        )

    @process.register
    def _(self, o: BaseFormOperator) -> Expr | BaseForm:
        """Split compositions in argument slots into Actions."""
        operands = tuple(self(op) for op in o.ufl_operands)
        argument_slots = tuple(self(slot) for slot in o.argument_slots())
        if operands != o.ufl_operands or argument_slots != o.argument_slots():
            o = o._ufl_expr_reconstruct_(*operands, argument_slots=argument_slots)
        vstar, *slots = o.argument_slots()
        rank_two_slots = [i for i, slot in enumerate(slots) if _rank(slot) == 2]
        if len(rank_two_slots) == 1:
            # A base form operator is linear in its other argument slots, so for
            # any linear map B: N(u; v*, B) splits into an Action that contracts
            # uhat with the Coargument of B. Put B on the left if its Coargument
            # is last, as after taking an adjoint. An Action contracts one argument,
            # so an operator with more than one such slot is not split.
            (i,) = rank_two_slots
            B = slots[i]
            # The Coargument of B is contracted by the Action, so
            # only the other argument of B stays free.
            (vstar_B,) = (a for a in B.arguments() if isinstance(a, Coargument))
            (uhat_B,) = (a for a in B.arguments() if a != vstar_B)
            others = [a.number() for a in o.arguments() if a != uhat_B]
            operator_first = B.arguments()[0] == vstar_B
            uhat_number = (
                max(others, default=-1) + 1 if operator_first else min(others, default=1) - 1
            )
            space = vstar_B.ufl_function_space().dual()
            uhat = uhat_B.reconstruct(function_space=space, number=uhat_number)
            Nhat = o._ufl_expr_reconstruct_(
                *o.ufl_operands, argument_slots=(vstar, *slots[:i], uhat, *slots[i + 1 :])
            )
            return self(Action(Nhat, B) if operator_first else Action(B, Nhat))

        if isinstance(vstar, Coargument):
            return o

        if not isinstance(vstar, Form) and _rank(vstar) == 1:
            # This dual-slot form is assembled independently. Its sole argument is bound
            # in the dual slot, so number it from zero even after splitting an adjoint.
            A = _number_contracted_argument(o, vstar, ())
            if A != vstar:
                return self(o._ufl_expr_reconstruct_(*o.ufl_operands, argument_slots=(A, *slots)))

        if isinstance(vstar, Form) or len(vstar.arguments()) > 1:
            # A base form operator is linear in its dual slot, so N(u; A) splits into
            # Action(N(u; vhat), A) if the primal slots use number 0, and otherwise
            # into Action(A, N(u; vhat)). Each contracts the contracted argument of A.
            # Number that argument after the free arguments of A, so that A, which is
            # assembled on its own, is numbered from zero.
            slot_arguments = [a for s in slots for a in extract_type(s, Argument, True)]
            _, free = _split_dual_slot_arguments(vstar, slot_arguments)
            A = _number_contracted_argument(o, vstar, free)
            # Renumbering an argument of the dual slot gives a BaseForm, with the argument
            # that the operator contracts. Checked for the type checker.
            assert isinstance(A, BaseForm)
            contracted, _ = _split_dual_slot_arguments(A, slot_arguments)
            assert contracted is not None
            slot_numbers = [a.number() for a in slot_arguments]
            operator_first = 0 in slot_numbers
            space = contracted.ufl_function_space().dual()
            vhat_number = 1 + max(slot_numbers) if operator_first else 0
            vhat = contracted.reconstruct(function_space=space, number=vhat_number)
            Nhat = o._ufl_expr_reconstruct_(*o.ufl_operands, argument_slots=(vhat, *slots))
            if isinstance(A, Form):
                if _rank(A) == 1 and not self.composable(Nhat):
                    # A rank-one Form stays in the dual slot of an operator it does not
                    # compose with.
                    return o
                return self.compose(Nhat, A) if operator_first else self.compose(A, Nhat)
            return self(Action(Nhat, A) if operator_first else Action(A, Nhat))
        return o

    @process.register
    @DAGTraverser.postorder
    def _(self, o: Adjoint, form: BaseForm) -> Expr | BaseForm:
        """Swap argument numbers for the Adjoint of a base form operator."""
        is_row = _rank(form) == 1 and form.arguments()[0].number() > 0
        if is_row:
            if isinstance(form, FormSum):
                return self.column_sum(form.components(), form.weights())
            return Adjoint(form)
        if _rank(form) == 1:
            # form is already a column vector.
            return form
        if isinstance(form, BaseFormOperator):
            # Adjoint(N(u; v_0*, w_1)) -> N(u; v_1*, w_0)
            first, last = form.arguments()
            swapped = replace(
                form,
                {
                    first: first.reconstruct(number=last.number()),
                    last: last.reconstruct(number=first.number()),
                },
            )
            return self(swapped)
        return Adjoint(form)

    @process.register
    @DAGTraverser.postorder
    def _(self, o: Action, left: Expr | BaseForm, right: Expr | BaseForm) -> Expr | BaseForm:
        """Restructure an Action after processing its operands."""
        left_is_rank_one = _rank(left) == 1
        right_is_rank_one = _rank(right) == 1

        # Contract rank-one operands first, so that every Action in a chain gives another
        # rank-one operand. Associate across rank-two operands only: for higher ranks,
        # the argument that an Action contracts depends on its position in the chain.
        if isinstance(left, Adjoint) and _rank(left.form()) == 2 and right_is_rank_one:
            # A^H x = (x^H A)^H
            return self(Adjoint(Action(right, left.form())))
        if isinstance(right, Adjoint) and _rank(right.form()) == 2 and left_is_rank_one:
            # (A^H)^H x = A x
            return self(Action(right.form(), left))
        if left_is_rank_one and isinstance(right, Action) and _rank(right.left()) == 2:
            A = right.left()
            # An operand of rank two is a BaseForm. Checked for the type checker.
            assert isinstance(A, BaseForm)
            if right.arguments()[0] == A.arguments()[0]:
                # x^H (A B) = (x^H A) B if A has the lowest free argument
                # Action(x, Action(A, B)) = Action(Action(x, A), B)
                return self(Action(Action(left, right.left()), right.right()))
            if _rank(right.right()) == 2:
                # x^H (A B) = A (B x) if B has the lowest free argument
                # Action(x, Action(A, B)) = Action(A, Action(B, x))
                return self(Action(right.left(), Action(right.right(), left)))
        if (
            right_is_rank_one
            and isinstance(left, Action)
            and _rank(left.left()) > 1
            and _rank(left.right()) == 2
        ):
            B = left.right()
            # An operand of rank two is a BaseForm. Checked for the type checker.
            assert isinstance(B, BaseForm)
            if left.arguments()[-1] == B.arguments()[-1]:
                # (A B) x = A (B x) if B has the highest free argument
                # Action(Action(A, B), x) = Action(A, Action(B, x))
                return self(Action(left.left(), Action(left.right(), right)))
            if _rank(left.left()) == 2:
                # (A B) x = (x^H A) B if A has the highest free argument
                # Action(Action(A, B), x) = Action(Action(x, A), B)
                return self(Action(Action(right, left.left()), left.right()))

        # Distribute over a FormSum only to avoid assembling a sum of rank above one.
        if isinstance(left, FormSum) and _rank(left) > 1 and right_is_rank_one:
            # (c A + d B) x = c A x + d B x
            # FormSum expects BaseForm components. The declared type of a restructured Action
            # also allows an expression that is not a form, which is not ruled out here.
            return FormSum(
                *((self(Action(A, right)), c) for A, c in zip(left.components(), left.weights()))  # type: ignore[arg-type]
            )
        if isinstance(right, FormSum) and _rank(right) > 1 and left_is_rank_one:
            # x^H (c A + d B) = c x^H A + d x^H B
            rows = [Action(left, A) for A in right.components()]
            return self(FormSum(*zip(rows, right.weights())))

        # An operator is linear in its argument slots. The dual slot takes any
        # rank-one BaseForm, while a primal slot takes only an expression.
        if isinstance(right, BaseFormOperator) and left_is_rank_one:
            contracts_dual_slot = right.argument_slots()[0] == right.arguments()[0]
            if isinstance(left, Expr) or contracts_dual_slot:
                contracted, *free = right.arguments()
                mapping = {a: a.reconstruct(number=i) for i, a in enumerate(free)}
                return self(replace(right, {contracted: left, **mapping}))
        if isinstance(left, BaseFormOperator) and right_is_rank_one:
            contracts_dual_slot = left.argument_slots()[0] == left.arguments()[-1]
            if isinstance(right, Expr) or contracts_dual_slot:
                return self(replace(left, {left.arguments()[-1]: right}))

        # A Form composes with a composable expression, or operator through its dual slot.
        if isinstance(left, Form) and isinstance(right, BaseFormOperator):
            if right.argument_slots()[0] == right.arguments()[0]:
                return self.compose(left, right)
        elif isinstance(left, Form) and isinstance(right, Expr) and self.composable(right):
            return self.compose(left, right)
        if isinstance(right, Form) and isinstance(left, BaseFormOperator):
            if left.argument_slots()[0] == left.arguments()[-1]:
                return self.compose(left, right)
        elif isinstance(right, Form) and isinstance(left, Expr) and self.composable(left):
            return self.compose(left, right)

        # An expression Sum cannot be assembled independently, unlike a FormSum.
        # FormSum expects BaseForm components. The declared type of a restructured Action
        # also allows an expression that is not a form, which is not ruled out here.
        if isinstance(left, Sum):
            return FormSum(*((self(Action(w, right)), 1) for w in left.ufl_operands))  # type: ignore[arg-type]
        if isinstance(right, Sum):
            return FormSum(*((self(Action(left, w)), 1) for w in right.ufl_operands))  # type: ignore[arg-type]
        return Action(left, right)


def restructure_base_form(form: Expr | BaseForm, max_composed_rank: int = 1) -> Expr | BaseForm:
    """Expand coefficient derivatives and restructure a BaseForm for independent assembly.

    Leave Forms without base form operators unchanged for the form compiler.
    Preserve spatial derivatives, move operators of rank above ``max_composed_rank``
    out of integrands into Actions, split compositions in argument slots into
    Actions, associate rank-one contractions first, compose Forms and operators
    with Action operands, and distribute over the remaining expression Sums.

    Args:
        form: The expression or BaseForm to restructure.
        max_composed_rank: The highest rank of an operator that composes with a Form.
            A rank-one Form stays in the dual slot of an operator of higher rank.

    Returns:
        The restructured BaseForm.
    """
    if isinstance(form, Form) and not form.base_form_operators():
        return form
    restructurer = BaseFormRestructurer(max_composed_rank)
    # Restructure before expanding derivatives too, so that each derivative
    # numbers its direction after the free arguments of its restructured operand.
    return restructurer(expand_coefficient_derivatives(restructurer(form)))
