"""Base form operator.

This module defines the BaseFormOperator class, which is the base class
for objects that can be seen as forms and as operators such as
ExternalOperator or Interpolate.
"""

# Copyright (C) 2019 Nacime Bouziani
#
# This file is part of UFL (https://www.fenicsproject.org)
#
# SPDX-License-Identifier:    LGPL-3.0-or-later
#
# Modified by Nacime Bouziani, 2021-2022

from collections import OrderedDict
from collections.abc import Iterable, Sequence
from typing import Any

from ufl.argument import Argument, BaseArgument, Coargument
from ufl.coefficient import BaseCoefficient
from ufl.constantvalue import as_ufl
from ufl.core.expr import Expr
from ufl.core.operator import Operator
from ufl.core.ufl_type import ufl_type
from ufl.domain import AbstractDomain, collect_domains
from ufl.finiteelement import AbstractFiniteElement
from ufl.form import BaseForm
from ufl.functionspace import AbstractFunctionSpace
from ufl.utils.counted import Counted

__all__ = ["BaseFormOperator"]


def _split_dual_slot_arguments(
    dual_arg: BaseForm, slot_args: Iterable[BaseArgument]
) -> tuple[BaseArgument | None, tuple[BaseArgument, ...]]:
    """Return the contracted argument and the free arguments of a dual slot.

    If both the primal slots and the slot use number 0, the output replaces Argument 0
    of the slot, so the operator is the left operand of an Action. Otherwise the slot
    is the left operand and contracts its highest-numbered primal argument. The other
    arguments stay free.
    """
    arguments: tuple[BaseArgument, ...] = dual_arg.arguments()
    form_arguments = [a for a in arguments if not isinstance(a, Coargument)]
    if not form_arguments:
        return None, arguments
    zero_in_both = form_arguments[0].number() == 0 and any(a.number() == 0 for a in slot_args)
    contracted = form_arguments[0 if zero_in_both else -1]
    return contracted, tuple(a for a in arguments if a != contracted)


def _number_contracted_argument(
    N: "BaseFormOperator", A: BaseForm, others: Iterable[BaseArgument]
) -> BaseForm | Expr:
    """Return ``A`` with its contracted argument numbered as a dual slot of ``N`` contracts it.

    The contracted argument is bound in the dual slot, so its number is free. Number it
    before differentiating ``A``, since the derivative can bind other arguments.
    """
    from ufl.algorithms.analysis import extract_type
    from ufl.algorithms.replace import replace

    vstar, *slots = N.argument_slots()
    slot_args = [a for slot in slots for a in extract_type(slot, Argument, True)]
    contracted, _ = _split_dual_slot_arguments(vstar, slot_args)
    if contracted is None:
        # A Coargument or a Cofunction in the dual slot contracts no argument of A.
        return A
    if any(a.number() == 0 for a in slot_args):
        number = 0
    else:
        number = 1 + max((a.number() for a in others), default=-1)
    return replace(A, {contracted: contracted.reconstruct(number=number)})


# A BaseFormOperator is both an expression and a BaseForm, whose interfaces differ:
# the arithmetic operators of Expr return an Expr and those of BaseForm a BaseForm
# (mypy names the first one inherited from both, __neg__), and Expr.__eq__ returns a
# bool where BaseForm.__eq__ builds an Equation. The ignores on the class and on
# __eq__ mark these conflicts.
@ufl_type
class BaseFormOperator(Operator, BaseForm, Counted):  # type: ignore[misc]
    """Base form operator ``N(u; v*, uhat)``.

    ``N`` is nonlinear in its operands ``u`` and linear in its argument slots: the
    dual slot ``v*``, paired with the output of ``N``, and the primal slots ``uhat``,
    which hold the directions of differentiation.

    With a Form ``A`` in the dual slot, ``N(u; A)`` is ``A`` composed with ``N``, which
    is an Action: ``Action(N, A)`` if the primal slots of ``N`` and ``A`` both contain
    an Argument numbered 0, otherwise ``Action(A, N)``.

    For a 2-form ``A(v_0, v_1)``, with Arguments numbered 0 and 1:

    =========================  =======================  ================  ================
    Argument in a primal slot  ``N(u; A, uhat)``        Equal Action      Arguments
    =========================  =======================  ================  ================
    none                       ``A(v_0, N(u))``         ``Action(A, N)``  ``(v_0,)``
    ``w_1``                    ``A(v_0, N(u; w_1))``    ``Action(A, N)``  ``(v_0, w_1)``
    ``w_0``                    ``A(N(u; w_0), v_1)``    ``Action(N, A)``  ``(w_0, v_1)``
    =========================  =======================  ================  ================

    Here ``N`` in the Action is ``N(u; v*, uhat)``, and the output of ``N`` must be in
    the function space of the Argument it replaces. With ``w_1``, the result is a linear
    map from ``w_1`` to the dual of ``v_0``. With ``w_0``, it is a linear map from ``v_1``
    to the dual of ``w_0``. Interpolate has ``u == uhat``, so ``Interpolate(e, A)`` is
    ``N(e; A, e)``.

    The arithmetic of the operator follows its value. With a free output, the operator
    is a function, and it is an expression. If the dual slot contracts the output,
    the operator is a form in its free arguments, which forms can add and constants
    can scale. A 0-form operator ``I0`` is a number, so it is an expression, as in
    ``I0 * u``, ``I0**2`` or ``I0 - 1``. Adding ``I0`` to a Form gives a ``FormSum``.
    """

    ufl_operands: tuple[Expr, ...]

    def __init__(
        self,
        *operands: Expr | complex,
        function_space: AbstractFunctionSpace,
        derivatives: tuple[int, ...] | None = None,
        argument_slots: Iterable[BaseForm | Expr | complex] = (),
    ) -> None:
        """Initialise.

        Args:
            operands:
                The expressions that the operator acts on. The operator can be
                nonlinear in them.
            function_space:
                The FunctionSpace or MixedFunctionSpace of the operator output.
            derivatives:
                The derivative multi-index: the number of times that the
                operator is differentiated with respect to each operand. Use
                ``None`` when the operator is fully determined by its argument slots.
            argument_slots:
                The slots in which the operator is linear, given as
                ``(dual_slot, *primal_slots)``. The dual slot is paired with the
                operator output, and it can be one of these:

                - A Coargument on the dual of ``function_space``. The output
                  stays free, so the operator is a function in
                  ``function_space``.
                - A Cofunction on the dual of ``function_space``, which
                  contracts the output to the number ``<c, N(u)>``.
                - A Form with an Argument on ``function_space``. The output
                  takes the place of that Argument, as in an Action. If the
                  primal slots and the form both use number 0, that is Argument
                  0, as in ``Action(N(u), F)``. Otherwise it is the
                  highest-numbered one, as in ``Action(F, N(u))``. The other
                  Arguments of the form stay free.

                Each primal slot is an expression of an Argument, or of a
                Coefficient after an action.
                If ``argument_slots`` is empty, the dual slot is a new Coargument
                with number 0 on the dual of ``function_space``.
        """
        from ufl.algorithms.analysis import extract_type  # Avoid cyclic import

        BaseForm.__init__(self)
        ufl_operands = tuple(as_ufl(operand) for operand in operands)
        slots: tuple[Expr | BaseForm, ...] = tuple(as_ufl(slot) for slot in argument_slots)
        Operator.__init__(self, ufl_operands)
        Counted.__init__(self, counted_class=BaseFormOperator)

        # -- Function space -- #
        if not isinstance(function_space, AbstractFunctionSpace):
            raise ValueError("Expecting a FunctionSpace or FiniteElement.")
        self._function_space = function_space
        # The space that the operator maps into, whatever its argument slots
        self.target_space = function_space

        self.derivatives = derivatives

        # -- Argument slots -- #
        if len(slots) == 0:
            # Make v*
            v_star = Argument(function_space.dual(), 0)
            slots = (v_star,)

        dual_slot = slots[0]
        if not isinstance(dual_slot, BaseForm):
            raise ValueError("The dual slot must be a BaseForm.")

        self._argument_slots = slots

        slot_args = [
            a for slot in slots[1:] for a in extract_type(slot, Argument, base_form_op_as_expr=True)
        ]
        contracted, _ = _split_dual_slot_arguments(dual_slot, slot_args)
        # The contracted argument may be on a plain UFL space when the supplied
        # space is a subclass, as in DOLFINx.
        if (
            contracted is not None
            and contracted.ufl_function_space().dual() != function_space.dual()
        ):
            raise ValueError("The contracted argument in the dual slot must be on function_space.")

        # Internal variables for caching coefficient and domain data
        self._coefficients = None
        self._domains = None

    # BaseFormOperators don't have free indices.
    @property
    def ufl_free_indices(self) -> tuple[int, ...]:
        """A base form operator has no free indices."""
        return ()

    @property
    def ufl_index_dimensions(self) -> tuple[int, ...]:
        """A base form operator has no free indices."""
        return ()

    def argument_slots(self) -> tuple[Any, ...]:
        """Returns a tuple of expressions containing argument and coefficient based expressions.

        We get an argument uhat when we take the Gateaux derivative in
        the direction uhat: d/du N(u; v*) = dNdu(u; uhat, v*) where uhat
        is a ufl.Argument and v* a ufl.Coargument Applying the action
        replace the last argument by coefficient: action(dNdu(u; uhat,
        v*), w) = dNdu(u; w, v*) where du is a ufl.Coefficient.
        """
        return self._argument_slots

    def _analyze_domains(self) -> None:
        """Analyze domains in the operands and the argument slots."""
        self._domains = collect_domains((*self.ufl_operands, *self.argument_slots()))

    def ufl_domains(self) -> tuple[AbstractDomain, ...]:
        """Return all domains found in the operands and the argument slots."""
        if self._domains is None:
            self._analyze_domains()
        assert self._domains is not None
        return self._domains

    def coefficients(self) -> tuple[BaseCoefficient, ...]:
        """Return all BaseCoefficient objects found in base form operator."""
        if self._coefficients is None:
            self._analyze_form_arguments()
        assert self._coefficients is not None
        return self._coefficients

    def _analyze_form_arguments(self) -> None:
        """Analyze which Argument and Coefficient objects can be found in the base form."""
        from ufl.algorithms.analysis import extract_coefficients, extract_type

        arguments: Sequence[Expr | BaseArgument]
        dual_arg, *arguments = self.argument_slots()
        slot_args = tuple(
            a for arg in arguments for a in extract_type(arg, Argument, base_form_op_as_expr=True)
        )
        _, dual_args = _split_dual_slot_arguments(dual_arg, slot_args)
        arguments = dual_args + slot_args
        coefficients = tuple(c for op in self.ufl_operands for c in extract_coefficients(op))
        # Define canonical numbering of arguments and coefficients
        # 1) Need concept of order since we may have arguments with the same number
        #    because of form composition:
        #    Example: Let u \in V1 and N \in V2 and F = N(u; v*) * dx, then
        #    `derivative(F, u)` will contain dNdu(u; uhat, v*) with v* = Argument(0, V2)
        #    and uhat = Argument(0, V1) (since F.arguments() = ())
        # 2) Having sorted arguments also makes BaseFormOperator compatible with other
        #    BaseForm objects for which the highest-numbered argument always comes last.
        self._arguments = tuple(sorted(OrderedDict.fromkeys(arguments), key=lambda x: x.number()))
        self._coefficients = tuple(sorted(set(coefficients), key=lambda x: x.count()))

    def count(self) -> int:
        """Return the count associated to the base form operator."""
        return self._count

    @property
    def ufl_shape(self) -> tuple[int, ...]:
        """Return the value shape of the reported function space, or () for a scalar."""
        function_space = self.ufl_function_space()
        # Not every AbstractFunctionSpace has a value shape, but the space of an argument has one
        return function_space.value_shape if function_space is not None else ()  # type: ignore[attr-defined]

    def ufl_function_space(self) -> AbstractFunctionSpace | None:
        """Return the function space associated with the operator's free arguments.

        With more than one free argument, return the operator's target space.
        With one free argument, return the dual of its function space, which is the
        space of the assembled Function or Cofunction.
        With no free arguments, return ``None``.
        Use ``target_space`` for the target whatever the free arguments.
        """
        arguments: tuple[BaseArgument, ...] = self.arguments()
        if len(arguments) > 1:
            return self.target_space
        elif len(arguments) == 1:
            return arguments[0].ufl_function_space().dual()
        else:
            return None

    def ufl_element(self) -> AbstractFiniteElement | None:
        """Return the element of the reported function space, or None for a scalar."""
        function_space = self.ufl_function_space()
        return function_space.ufl_element() if function_space is not None else None

    def _ufl_expr_reconstruct_(
        self,
        *operands: Any,
        function_space: AbstractFunctionSpace | None = None,
        derivatives: tuple[int, ...] | None = None,
        argument_slots: tuple[Any, ...] | None = None,
    ) -> "BaseFormOperator":
        """Return a new object of the same type with new operands."""
        return type(self)(
            *operands,
            function_space=function_space or self._function_space,
            derivatives=derivatives or self.derivatives,
            argument_slots=argument_slots or self.argument_slots(),
        )

    def __repr__(self) -> str:
        """Default repr string construction for base form operators."""
        r = f"{type(self).__name__}("
        r += ", ".join(repr(op) for op in self.ufl_operands)
        r += f"; {self.ufl_function_space()!r}; "
        r += ", ".join(repr(arg) for arg in self.argument_slots())
        r += f"; derivatives={self.derivatives!r})"
        return r

    def _ufl_compute_hash_(self) -> int:
        """Hash code for use in dicts."""
        hashdata = (
            self._ufl_typecode_,
            tuple(hash(op) for op in self.ufl_operands),
            tuple(hash(arg) for arg in self._argument_slots),
            self.derivatives,
            hash(self._function_space),
        )
        return hash(hashdata)

    def __eq__(self, other: object) -> bool:  # type: ignore[override]
        """Check for structural equality, over the same data as the hash."""
        if self is other:
            return True
        return (
            type(self) is type(other)
            and hash(self) == hash(other)
            and self.ufl_operands == other.ufl_operands
            and self._argument_slots == other._argument_slots
            and self.derivatives == other.derivatives
            and self._function_space == other._function_space
        )

    def equals(self, other: object) -> bool:
        """Check for equality. Unlike for a form, ``==`` is not delayed for an operator."""
        return bool(self == other)

    @property
    def _contracts_output(self) -> bool:
        """Whether the dual slot contracts the output, instead of leaving it free."""
        dual_slot_arguments = self.argument_slots()[0].arguments()
        return not any(isinstance(a, Coargument) for a in dual_slot_arguments)

    @property
    def _parent_type(self) -> type[BaseForm] | type[Operator]:
        """Is this an expression or a form?

        The operator is an expression if its dual slot leaves the output free, or if
        it has no arguments and is a number. Otherwise the dual slot contracts the
        output and leaves a form in the free arguments.
        """
        if self.arguments() and self._contracts_output:
            return BaseForm
        return Operator

    def __add__(self, other: Any) -> Any:
        """Add."""
        return self._parent_type.__add__(self, other)

    def __radd__(self, other: Any) -> Any:
        """Add."""
        return self._parent_type.__radd__(self, other)

    def __sub__(self, other: Any) -> Any:
        """Subtract."""
        return self._parent_type.__sub__(self, other)

    def __rsub__(self, other: Any) -> Any:
        """Subtract."""
        return self._parent_type.__rsub__(self, other)

    def __mul__(self, other: Any) -> Any:
        """Multiply."""
        return self._parent_type.__mul__(self, other)

    def __rmul__(self, other: Any) -> Any:
        """Multiply."""
        return self._parent_type.__rmul__(self, other)

    def __truediv__(self, other: Any) -> Any:
        """Divide."""
        return self._parent_type.__truediv__(self, other)

    def __rtruediv__(self, other: Any) -> Expr:
        """Divide by the operator, unless it is a form."""
        if self._parent_type is BaseForm:
            return NotImplemented
        return Operator.__rtruediv__(self, other)
