"""Utilities for transforming complete Forms into new related Forms."""

# Copyright (C) 2008-2025 Martin Sandve Alnæs
#
# This file is part of UFL (https://www.fenicsproject.org)
#
# SPDX-License-Identifier:    LGPL-3.0-or-later
#
# Modified by Anders Logg, 2008-2009.
# Modified by Garth N. Wells, 2010.
# Modified by Marie E. Rognes, 2010.
# Modified by Jørgen S. Dokken, 2025.

import logging
from collections.abc import Iterable, Sequence
from functools import singledispatchmethod
from typing import Any, overload

from ufl.algorithms.formsplitter import extract_blocks

# Other algorithms:
from ufl.algorithms.map_integrands import map_integrands
from ufl.algorithms.replace import replace
from ufl.argument import BaseArgument
from ufl.classes import (
    Argument,
    BaseForm,
    CellAvg,
    Coefficient,
    ComponentTensor,
    Conditional,
    Conj,
    Division,
    Dot,
    Expr,
    FacetAvg,
    Form,
    Grad,
    Imag,
    Indexed,
    IndexSum,
    Inner,
    ListTensor,
    NegativeRestricted,
    Outer,
    PositiveRestricted,
    Product,
    Real,
    Sum,
    Variable,
    Zero,
    ZeroBaseForm,
)
from ufl.core.expr import ufl_err_str
from ufl.corealg.dag_traverser import DAGTraverser

logger = logging.getLogger("ufl")


# FIXME: Don't use this below, it makes partextracter more expensive than necessary
def _expr_has_terminal_types(expr: Expr, ufl_types: type | tuple[type, ...]) -> bool:
    """Check if an expression has terminal types."""
    input = [expr]
    while input:
        e = input.pop()
        ops = e.ufl_operands
        if ops:
            input.extend(ops)
        elif isinstance(e, ufl_types):
            return True
    return False


def zero_expr(e: Expr) -> Zero:
    """Create a zero expression."""
    return Zero(e.ufl_shape, e.ufl_free_indices, e.ufl_index_dimensions)


Part = tuple[Expr, frozenset[Argument]]
"""The part of an expression and the Arguments that it provides."""


class PartExtracter(DAGTraverser[Part]):
    """PartExtracter extracts those parts of a form that contain the given argument(s)."""

    def __init__(self, arguments: Iterable[BaseArgument]) -> None:
        """Initialise."""
        # The results are (part, provides) pairs built afresh for each node;
        # interning them with the result cache would save no memory.
        super().__init__(compress=False)
        self._want = frozenset(arguments)

    @singledispatchmethod
    def process(self, o: Expr) -> Part:
        """Extract the part of ``o`` that provides the wanted Arguments."""
        return super().process(o)

    @process.register
    def _(self, o: Expr) -> Part:
        """Extract the part of a nonlinear operator or a terminal.

        A nonlinear operator does not accept any Arguments among its children.
        """
        if _expr_has_terminal_types(o, Argument):
            raise ValueError(f"Found Argument in {ufl_err_str(o)}, this is an invalid expression.")
        return (o, frozenset())

    @process.register
    def _(self, o: Variable) -> Part:
        """Return relevant parts of this variable."""
        # Extract parts/provides from this variable's expression
        expression, label = o.ufl_operands
        part, provides = self(expression)

        # If the extracted part is zero or we provide more than we
        # want, return zero
        if isinstance(part, Zero) or (provides - self._want):
            return (zero_expr(o), frozenset())

        # Reuse variable if possible (or reconstruct from part)
        return (self.reconstruct_if_changed(o, part, label), provides)

    @process.register
    def _(self, o: Argument) -> Part:
        """Return itself unless itself provides too much."""
        # An argument provides itself
        provides = frozenset((o,))

        # If we provide more than we want, return zero
        if provides - self._want:
            return (zero_expr(o), frozenset())

        return (o, provides)

    @process.register
    def _(self, o: Sum) -> Part:
        """Return the terms that might eventually yield the correct parts(!).

        The logic required for sums is a bit elaborate:

        A sum may contain terms providing different arguments. We
        should return (a sum of) a suitable subset of these
        terms. Those should all provide the same arguments.

        For each term in a sum, there are 2 simple possibilities:

        1a) The relevant part of the term is zero -> skip.
        1b) The term provides more arguments than we want -> skip

        2) If all terms fall into the above category, we can just
        return zero.

        Any remaining terms may provide exactly the arguments we want,
        or fewer. This is where things start getting interesting.

        3) Bottom-line: if there are terms with providing different
        arguments -- provide terms that contain the most arguments. If
        there are terms providing different sets of same size -> throw
        error (e.g. Argument(-1) + Argument(-2)).
        """
        parts_that_provide: dict[frozenset[Argument], list[Expr]] = {}

        # 1. Skip terms that provide too much
        original_terms = o.ufl_operands
        assert len(original_terms) == 2
        for term in original_terms:
            # Visit this term in the sum
            part, term_provides = self(term)

            # If this part is zero or it provides more than we want,
            # skip it
            if isinstance(part, Zero) or (term_provides - self._want):
                continue

            # Add the contributions from this part to temporary list
            parts_that_provide.setdefault(term_provides, []).append(part)

        # 2. If there are no remaining terms, return zero
        if not parts_that_provide:
            return (zero_expr(o), frozenset())

        # 3. Return the terms that provide the biggest set
        most_provided: frozenset[Argument] = frozenset()
        for provideds in parts_that_provide:  # TODO: Just sort instead?
            # Throw error if size of sets are equal (and not zero)
            if len(provideds) == len(most_provided) and len(most_provided):
                raise ValueError("Don't know what to do with sums with different Arguments.")

            if provideds > most_provided:
                most_provided = provideds

        terms = parts_that_provide[most_provided]
        if len(terms) == 2:
            x = self.reconstruct_if_changed(o, *terms)
        else:
            (x,) = terms

        return (x, most_provided)

    @process.register
    @DAGTraverser.postorder
    def _(self, o: Product | Inner | Outer | Dot, *ops: Part) -> Part:
        """Extract the parts of a product of factors."""
        provides: frozenset[Argument] = frozenset()
        factors = []

        for factor, factor_provides in ops:
            # If any factor is zero, return
            if isinstance(factor, Zero):
                return (zero_expr(o), frozenset())

            # Add factor to factors and extend provides
            factors.append(factor)
            provides = provides | factor_provides

            # If we provide more than we want, return zero
            if provides - self._want:
                return (zero_expr(o), provides)

        # Reuse product if possible (or reconstruct from factors)
        return (self.reconstruct_if_changed(o, *factors), provides)

    @process.register
    def _(self, o: Division) -> Part:
        """Return parts_of_numerator/denominator."""
        # Get numerator and denominator
        numerator, denominator = o.ufl_operands

        # Check for Arguments in the denominator
        if _expr_has_terminal_types(denominator, Argument):
            raise ValueError(
                f"Found Argument in denominator of {ufl_err_str(o)}, this is an invalid expression."
            )

        # Visit numerator
        numerator_parts, provides = self(numerator)

        # If numerator is zero, return zero. (No need to check whether
        # it provides too much, already checked by visit.)
        if isinstance(numerator_parts, Zero):
            return (zero_expr(o), frozenset())

        # Reuse o if possible, otherwise reconstruct from (parts of)
        # numerator and denominator
        return (self.reconstruct_if_changed(o, numerator_parts, denominator), provides)

    @process.register
    def _(self, o: Conditional) -> Part:
        """Extract parts from both branches of a conditional whose condition has no Arguments."""
        condition, true_value, false_value = o.ufl_operands
        if _expr_has_terminal_types(condition, Argument):
            raise ValueError("Condition cannot depend on form arguments.")

        true_part, true_provides = self(true_value)
        false_part, false_provides = self(false_value)

        # As for sums, retain the parts providing the most arguments.
        if true_provides > false_provides:
            false_part = zero_expr(o)
            provides = true_provides
        elif false_provides > true_provides:
            true_part = zero_expr(o)
            provides = false_provides
        elif true_provides == false_provides:
            provides = true_provides
        else:
            raise ValueError("Don't know what to do with conditionals with different Arguments.")

        return (self.reconstruct_if_changed(o, condition, true_part, false_part), provides)

    @process.register
    @DAGTraverser.postorder
    def _(
        self,
        o: PositiveRestricted | NegativeRestricted | CellAvg | FacetAvg | Grad | Conj | Real | Imag,
        arg: Part,
    ) -> Part:
        """Extract the part of a linear operator.

        A linear operator with a single operand accepting arity > 0,
        providing whatever Argument its operand does.
        """
        part, provides = arg

        # Discard if part is zero. (No need to check whether we
        # provide too much, already checked by children.)
        if isinstance(part, Zero):
            return (zero_expr(o), frozenset())

        return (self.reconstruct_if_changed(o, part), provides)

    @process.register
    def _(self, o: Indexed | IndexSum | ComponentTensor) -> Part:
        """Return parts of expression belonging to this indexed expression."""
        expression, index = o.ufl_operands
        part, provides = self(expression)

        # Return zero if extracted part is zero. (The expression
        # should already have checked if it provides too much.)
        if isinstance(part, Zero):
            return (zero_expr(o), frozenset())

        # Reuse o if possible (or reconstruct by indexing part)
        return (self.reconstruct_if_changed(o, part, index), provides)

    @process.register
    @DAGTraverser.postorder
    def _(self, o: ListTensor, *ops: Part) -> Part:
        """Extract the parts of the components of a list tensor."""
        # ops contains the visited operands with their provides. (It
        # follows that none of the visited operands provide more than
        # wanted.)

        # Extract the most arguments provided by any of the components
        most_provides = ops[0][1]
        for component, provides in ops:
            if provides - most_provides:
                most_provides = provides

        # Check that all components either provide the same arguments
        # or vanish. (This check is here b/c it is not obvious what to
        # return if the components provide different arguments, at
        # least with the current transformer design.)
        for component, provides in ops:
            if provides != most_provides and not isinstance(component, Zero):
                raise ValueError(
                    "PartExtracter does not know how to handle list_tensors with "
                    "non-zero components providing fewer arguments"
                )

        # Return components
        components = [op[0] for op in ops]
        return (self.reconstruct_if_changed(o, *components), most_provides)


@overload
def compute_form_with_arity(
    form: Form, arity: int, arguments: Sequence[BaseArgument] | None = None
) -> Form: ...


@overload
def compute_form_with_arity(
    form: BaseForm, arity: int, arguments: Sequence[BaseArgument] | None = None
) -> BaseForm | Expr: ...


def compute_form_with_arity(
    form: BaseForm, arity: int, arguments: Sequence[BaseArgument] | None = None
) -> BaseForm | Expr:
    """Compute parts of form of given arity.

    Note:
        If the form has no parts of the specified arity, this will return 0*form.
    """
    # Extract all arguments in form
    if arguments is None:
        arguments = form.arguments()

    if len(arguments) < arity:
        return 0 * form

    if isinstance(form, ZeroBaseForm):
        # Mapping the integrands would map the arguments to Zero.
        return ZeroBaseForm(tuple(arguments[:arity]))

    # Assuming that the form is not a sum of terms
    # that depend on different arguments, e.g. (u+v)*dx
    # would result in just v*dx. But that doesn't make
    # any sense anyway.
    sub_arguments = set(arguments[:arity])
    pe = PartExtracter(sub_arguments)

    def _transform(e: Expr) -> Expr:
        e_visited, provides = pe(e)
        if provides == sub_arguments:
            return e_visited
        return Zero()

    return map_integrands(_transform, form)


def compute_form_arities(form: Form) -> set[int]:
    """Return set of arities of terms present in form."""
    # Extract all arguments present in form
    arguments = form.arguments()

    parts = [arg.part() for arg in arguments]
    if set(parts) - {None}:
        raise ValueError("compute_form_arities cannot handle parts.")

    arities = set()
    for arity in range(len(arguments) + 1):
        # Compute parts with arity "arity"
        form_with_arity = compute_form_with_arity(form, arity, arguments)

        # Register arity if "parts" does not vanish
        if form_with_arity and form_with_arity.integrals():
            arities.add(arity)

    return arities


def compute_form_lhs(form: Form) -> Form | int:
    """Compute the left hand side of a form.

    Example:
        a = u*v*dx + f*v*dx
        a = lhs(a) -> u*v*dx
    """
    parts = tuple(sorted(set(part for a in form.arguments() if (part := a.part()) is not None)))
    # If Arguments are stemming from a MixedFunctionSpace, we have to compute this per block
    if parts == ():
        return compute_form_with_arity(form, 2)

    form_blocks = extract_blocks(form, arity=2)
    assert isinstance(form_blocks, tuple)
    lhs: Form | int = 0
    for bi in form_blocks:
        assert isinstance(bi, tuple)
        for bj in bi:
            if bj is not None:
                lhs += compute_form_with_arity(bj, 2)
    return lhs


def compute_form_rhs(form: Form) -> Form | int:
    """Compute the right hand side of a form.

    Example:
        a = u*v*dx + f*v*dx
        L = rhs(a) -> -f*v*dx
    """
    parts = tuple(sorted(set(part for a in form.arguments() if (part := a.part()) is not None)))
    if parts == ():
        return -compute_form_with_arity(form, 1)

    form_blocks = extract_blocks(form, arity=1)
    assert isinstance(form_blocks, tuple)
    rhs: Form | int = 0
    for bi in form_blocks:
        if bi is not None:
            rhs += compute_form_with_arity(bi, 1)
    return -rhs


@overload
def compute_form_functional(form: Form) -> Form: ...


@overload
def compute_form_functional(form: BaseForm) -> BaseForm | Expr: ...


def compute_form_functional(form: BaseForm) -> BaseForm | Expr:
    """Compute the functional part of a form, that is the terms independent of Arguments.

    (Used for testing, not sure if it's useful for anything?)
    """
    return compute_form_with_arity(form, 0)


# The coefficient is a function in the space of the last argument, or for arguments with
# parts a sequence of them, indexed by part. None stands for a new Coefficient.
def compute_form_action(form: Form, coefficient: Any) -> Form:
    """Compute the action of a form on a Coefficient.

    This works simply by replacing the last Argument
    with a Coefficient on the same function space (element).
    The form returned will thus have one Argument less
    and one additional Coefficient at the end if no
    Coefficient has been provided.
    """
    # TODO: Check whatever makes sense for coefficient

    # Extract all arguments
    arguments = form.arguments()

    parts = [arg.part() for arg in arguments]
    if set(parts) - {None}:
        # We assume that for MixedFunctionSpace that the max arity can be two
        highest_arity_form = compute_form_lhs(form)
        if highest_arity_form == 0 or (
            isinstance(highest_arity_form, Form) and highest_arity_form.empty()
        ):
            highest_arity_form = compute_form_rhs(form)
            if highest_arity_form == 0 or (
                isinstance(highest_arity_form, Form) and highest_arity_form.empty()
            ):
                raise ValueError("No arguments to replace in form.")
        assert isinstance(highest_arity_form, Form)
        arguments = highest_arity_form.arguments()
        numbers = [a.number() for a in arguments]
        max_number = max(numbers)
        if coefficient is None:
            replacement_map = {
                a: Coefficient(a.ufl_function_space())
                for a in arguments
                if a.number() == max_number
            }
        else:
            replacement_map = {
                a: coefficient[a.part()] for a in arguments if a.number() == max_number
            }
        return replace(form, replacement_map)

    # Pick last argument (will be replaced)
    u = arguments[-1]

    fs = u.ufl_function_space()
    if coefficient is None:
        coefficient = Coefficient(fs)
    elif coefficient.ufl_function_space() != fs:
        logger.debug("Computing action of form on a coefficient in a different function space.")
    return replace(form, {u: coefficient})


@overload
def compute_energy_norm(form: Form, coefficient: Coefficient | None) -> BaseForm: ...


@overload
def compute_energy_norm(form: BaseForm, coefficient: Coefficient | None) -> BaseForm | Expr: ...


def compute_energy_norm(form: BaseForm, coefficient: Coefficient | None) -> BaseForm | Expr:
    """Compute the a-norm of a Coefficient given a form a.

    This works simply by replacing the two Arguments
    with a Coefficient on the same function space (element).
    The Form returned will thus be a functional with no
    Arguments, and one additional Coefficient at the
    end if no coefficient has been provided.
    """
    from ufl.formoperators import action  # Delayed import to avoid circularity

    arguments = form.arguments()

    parts = [arg.part() for arg in arguments]
    if set(parts) - {None}:
        raise ValueError("compute_energy_norm cannot handle parts.")

    if len(arguments) != 2:
        raise ValueError("Expecting bilinear form.")
    v, u = arguments
    U = u.ufl_function_space()
    V = v.ufl_function_space()
    if U != V:
        raise ValueError(
            f"Expecting equal finite elements for test and trial functions, got '{U}' and '{V}'."
        )
    if coefficient is None:
        coefficient = Coefficient(V)
    else:
        if coefficient.ufl_function_space() != U:
            raise ValueError(
                "Trying to compute action of form on a "
                "coefficient in an incompatible element space."
            )
    return action(action(form, coefficient), coefficient)


def compute_form_adjoint(
    form: Form,
    reordered_arguments: tuple[Argument, Argument]
    | tuple[tuple[Argument, Argument], ...]
    | None = None,
) -> Form:
    """Compute the adjoint of a bilinear form.

    This works simply by swapping the number of the two arguments,
    but keeping their elements and places in the integrand expressions.

    Args:
        form: A UFL bilinear form.
        reordered_arguments: Optional explicit arguments to use for the adjoint form.
            For standard finite element spaces, this is a single tuple `(new_u, new_v)`
            representing the replacement trial and test functions. For mixed function spaces,
            this is a sequence of tuples, with one `(new_u, new_v)` pair for each subspace
            (e.g., `((new_u0, new_v0), (new_u1, new_v1))`). The test function mappings are
            extracted using the block row index `i`, and the trial function mappings using
            the block column index `j`.

    Returns:
        The adjoint of the bilinear form.
    """
    if form.empty():
        return form

    arguments = form.arguments()

    # Check if mixed space
    is_mixed = any(arg.part() is not None for arg in arguments)

    def validate_mapping(
        old_v: BaseArgument,
        old_u: BaseArgument,
        new_v: BaseArgument,
        new_u: BaseArgument,
        check_parts: bool = False,
    ) -> None:
        """Validate the mapping of old arguments to new arguments."""
        if new_u.number() >= new_v.number():
            raise ValueError("Ordering of new arguments is the same as the old arguments!")
        if new_u.ufl_function_space() != old_u.ufl_function_space():
            raise ValueError("Element mismatch between new and old arguments (trial functions).")
        if new_v.ufl_function_space() != old_v.ufl_function_space():
            raise ValueError("Element mismatch between new and old arguments (test functions).")

        if check_parts and (new_u.part() != old_v.part() or new_v.part() != old_u.part()):
            raise ValueError("Ordering of new arguments is the same as the old arguments!")

    if not is_mixed:
        if len(arguments) != 2:
            raise ValueError("Expecting bilinear form.")

        v, u = arguments
        if v.number() >= u.number():
            raise ValueError("Mistaken assumption in code!")
        if reordered_arguments is None:
            assert u.part() is None and v.part() is None
            new_u = u.reconstruct(number=v.number())
            new_v = v.reconstruct(number=u.number())
        else:
            assert isinstance(reordered_arguments, tuple) and len(reordered_arguments) == 2
            u_arg, v_arg = reordered_arguments[0], reordered_arguments[1]
            assert isinstance(u_arg, Argument) and isinstance(v_arg, Argument)
            new_u, new_v = u_arg, v_arg

        validate_mapping(v, u, new_v, new_u, check_parts=True)

        return map_integrands(Conj, replace(form, {v: new_v, u: new_u}))
    else:
        form_blocked = extract_blocks(form, arity=2)
        # Apply mapping block-by-block and sum
        form_adj = Form([])
        assert isinstance(form_blocked, tuple)
        for i, row in enumerate(form_blocked):
            assert isinstance(row, tuple)
            for j, block in enumerate(row):
                if block is not None:
                    v, u = block.arguments()
                    if reordered_arguments is not None:
                        row_arguments = reordered_arguments[i]
                        column_arguments = reordered_arguments[j]
                        # A mixed space has one pair of arguments for each subspace.
                        assert isinstance(row_arguments, tuple)
                        assert isinstance(column_arguments, tuple)
                        new_v = row_arguments[1]
                        new_u = column_arguments[0]
                    else:
                        # NOTE: Part relates to the which subspace the argument belonds to
                        # (to be indexable by extract blocks)
                        new_v = v.reconstruct(number=u.number())
                        new_u = u.reconstruct(number=v.number())
                    local_map = {v: new_v, u: new_u}
                    validate_mapping(v, u, new_v, new_u)
                    form_adj += map_integrands(Conj, replace(block, local_map))

        return form_adj
