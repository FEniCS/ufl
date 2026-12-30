"""Extract part of a form in a mixed FunctionSpace."""

# Copyright (C) 2016-2024 Chris Richardson and Lawrence Mitchell
#
# This file is part of UFL (https://www.fenicsproject.org)
#
# SPDX-License-Identifier:    LGPL-3.0-or-later
#
# Modified by Cecile Daversin-Catty, 2018
# Modified by Jørgen S. Dokken, 2025

from collections.abc import Iterable, Sequence
from functools import singledispatchmethod

import numpy as np

from ufl.algorithms.map_integrands import map_integrands
from ufl.argument import Argument
from ufl.classes import Expr, FixedIndex, Indexed, ListTensor, MultiIndex, Restricted
from ufl.constantvalue import Zero
from ufl.corealg.dag_traverser import DAGTraverser
from ufl.domain import AbstractDomain
from ufl.form import Form, ZeroBaseForm
from ufl.functionspace import FunctionSpace, MixedFunctionSpace
from ufl.tensors import as_vector


class FormSplitter(DAGTraverser):
    """Form splitter."""

    def __init__(self, replace_argument: bool = True):
        """Initialize form splitter.

        Args:
            replace_argument: If True, replace the argument by a new argument
                in the sub-function space. If False, keep the original argument.
                This is useful for instance when diagonalizing a form with a mixed-element
                form, where we want to keep the original argument.
        """
        super().__init__()
        self.idx = [None, None]
        self.replace_argument = replace_argument

    def split(self, form, ix, iy=None):
        """Split form based on the argument part/number."""
        # Remember which block to extract
        self.idx = [ix, iy]
        # ``idx`` is mutable state, so no result from a previous split may be
        # reused for this traversal.
        self._visited_cache.clear()
        self._result_cache.clear()
        return map_integrands(self, form)

    @singledispatchmethod
    def process(self, o: Expr) -> Expr:
        """Process an expression."""
        return super().process(o)

    @process.register
    @DAGTraverser.postorder
    def _(self, o: Expr, *operands: Expr) -> Expr:
        """Reconstruct an expression if any operand changed."""
        if all(new is old for new, old in zip(operands, o.ufl_operands)):
            return o
        return o._ufl_expr_reconstruct_(*operands)

    @process.register
    def _(self, obj: Argument) -> Expr:
        """Apply to argument."""
        if obj.part() is not None:
            # Mixed element built from MixedFunctionSpace,
            # whose sub-function spaces are indexed by obj.part()
            if self.idx[obj.number()] is None:
                return Zero(obj.ufl_shape)
            if obj.part() == self.idx[obj.number()]:
                return obj
            else:
                return Zero(obj.ufl_shape)
        else:
            # Mixed element built from MixedElement,
            # whose sub-elements need their function space to be created
            Q = obj.ufl_function_space()
            dom = Q.ufl_domain()
            sub_elements = obj.ufl_element().sub_elements

            # If not a mixed element, do nothing
            if len(sub_elements) == 0:
                return obj

            sub_domains: Iterable[AbstractDomain | None]
            if dom is None:
                sub_domains = [None] * len(sub_elements)
            else:
                sub_domains = dom.iterable_like(obj.ufl_element())

            args: list[Expr] = []
            counter = 0
            for i, (sub_dom, sub_elem) in enumerate(zip(sub_domains, sub_elements)):
                Q_i = FunctionSpace(sub_dom, sub_elem)
                a = Argument(Q_i, obj.number(), part=obj.part())
                if self.replace_argument:
                    if i == self.idx[obj.number()]:
                        args.extend(a[j] for j in np.ndindex(a.ufl_shape))
                    else:
                        args.extend(Zero() for _ in np.ndindex(a.ufl_shape))
                else:
                    # If we are not replacing the argument, we need to insert
                    # the original argument at the right place in the vector.
                    # Mixed elements are flattened, thus we need to keep track of
                    # the position in the flattened vector.
                    if i == self.idx[obj.number()]:
                        if a.ufl_shape == ():
                            args.append(obj[counter])
                        else:
                            args.extend(
                                obj[counter + j] for j, _ in enumerate(np.ndindex(a.ufl_shape))
                            )
                    else:
                        args.extend(Zero() for _ in np.ndindex(a.ufl_shape))
                    counter += int(np.prod(a.ufl_shape))
            return as_vector(args)

    @process.register
    @DAGTraverser.postorder
    def _(self, o: Indexed, child: Expr, multiindex: MultiIndex) -> Expr:
        """Extract indexed entry if multindices are fixed.

        This avoids tensors like (v_0, 0)[1] to be created.
        """
        indices = multiindex.indices()
        if isinstance(child, ListTensor) and all(isinstance(i, FixedIndex) for i in indices):
            if len(indices) == 1:
                return child[indices[0]]
            elif len(indices) == len(child.ufl_operands) and all(
                k == int(i) for k, i in enumerate(indices)
            ):
                return child
            else:
                return ListTensor(*(child[i] for i in indices))
        if all(new is old for new, old in zip((child, multiindex), o.ufl_operands)):
            return o
        return o._ufl_expr_reconstruct_(child, multiindex)

    @process.register
    def _(self, obj: MultiIndex) -> MultiIndex:
        """Apply to multi_index."""
        return obj

    @process.register
    @DAGTraverser.postorder
    def _(self, o: Restricted, op_split: Expr) -> Expr:
        """Apply to a restricted function."""
        # If we hit a restriction first apply form splitter to argument, then check for zero
        if isinstance(op_split, Zero):
            return op_split
        else:
            return op_split(o._side)


def _mixed_space(arguments: Sequence[Argument], number: int) -> MixedFunctionSpace | None:
    """The MixedFunctionSpace of the arguments with a number, if one of them knows it.

    Args:
        arguments: The arguments of a form.
        number: The argument number.

    Raises:
        ValueError: If the arguments are parts of different MixedFunctionSpaces,
            or a part is not a sub-space of the known one.
    """
    parts = [a for a in arguments if a.number() == number and a.part() is not None]
    spaces = {a.mixed_space for a in parts if a.mixed_space is not None}
    if not spaces:
        return None
    if len(spaces) > 1:
        raise ValueError(
            f"The arguments numbered {number} are parts of {len(spaces)} different "
            "MixedFunctionSpaces. Use the arguments of a single MixedFunctionSpace."
        )
    space = spaces.pop()
    if max(a.part() for a in parts) >= space.num_sub_spaces():
        raise ValueError(
            f"An argument numbered {number} is on a part beyond the "
            f"{space.num_sub_spaces()} sub-spaces of its MixedFunctionSpace."
        )
    return space


def extract_blocks(
    form: Form,
    i: int | None = None,
    j: int | None = None,
    arity: int | None = None,
    replace_argument: bool = True,
) -> (
    Form
    | ZeroBaseForm
    | tuple[Form | ZeroBaseForm | None, ...]
    | tuple[tuple[Form | ZeroBaseForm | None, ...], ...]
):
    """Extract blocks of a form.

    If arity is 0, returns the form.
    If arity is 1, return the ith block. If ``i`` is ``None``, return all blocks.
    If arity is 2, return the ``(i,j)`` entry. If ``j`` is ``None``, return the ith row.

    If neither `i` nor `j` are set, return all blocks (as a scalar, vector or tensor).

    For arguments of a ``MixedFunctionSpace``, there is a block for each of its
    sub-spaces. A block of a linear form that vanishes is a ``ZeroBaseForm`` on the
    sub-space of its row, and a block of a bilinear form that vanishes is ``None``.
    If an argument was created from a sub-space and a part, without its
    ``MixedFunctionSpace``, the blocks end at the highest part in the form, and a
    block that vanishes is ``None``.

    Args:
        form:
            A form
        i:
            Index of the block to extract. If set to ``None``, ``j`` must be None.
        j:
            Index of the block to extract.
        arity:
            Arity of the form. If not set, it will be inferred from the form.
        replace_argument:
            If True, replace the argument by a new argument
            in the (collapsed) sub-function space. If False, keep the original argument.
    """
    if i is None and j is not None:
        raise RuntimeError(f"Cannot extract block with {j=} and {i=}.")

    fs = FormSplitter(replace_argument=replace_argument)
    arguments = form.arguments()

    if arity is None:
        numbers = tuple(sorted(set(a.number() for a in arguments)))
        arity = len(numbers)

    assert arity <= 2
    if arity == 0:
        return (form,)

    # If mixed element, each argument has no sub-elements
    parts = tuple(sorted(set(part for a in arguments if (part := a.part()) is not None)))
    if parts == ():
        if i is None and j is None:
            num_sub_elements = arguments[0].ufl_element().num_sub_elements
            # If form has no sub elements, return the form itself.
            if num_sub_elements == 0:
                return form
            forms = []
            for pi in range(num_sub_elements):
                form_i: list[object | None] = []
                for pj in range(num_sub_elements):
                    f = fs.split(form, pi, pj)
                    if f.empty():
                        form_i.append(None)
                    else:
                        form_i.append(f)
                forms.append(tuple(form_i))
            return tuple(forms)  # type: ignore[return-value]
        else:
            return fs.split(form, i, j)

    # If mixed function space, each argument has sub-elements. Without the
    # MixedFunctionSpace of an argument, only the parts in the form are known.
    num_parts = max(parts) + 1
    test_space = _mixed_space(arguments, 0)
    trial_space = _mixed_space(arguments, 1)
    num_rows = num_parts if test_space is None else test_space.num_sub_spaces()
    num_cols = num_parts if trial_space is None else trial_space.num_sub_spaces()
    forms = [None] * num_rows  # type: ignore
    if arity == 2:
        for k in range(num_rows):
            forms[k] = [None] * num_cols  # type: ignore
    for pi in range(num_rows):
        if arity > 1:
            for pj in range(num_cols):
                f = fs.split(form, pi, pj)
                if not f.empty() and len(f.arguments()) == 2:
                    forms[pi][pj] = f  # type: ignore
        else:
            f = fs.split(form, pi)
            if not f.empty() and len(f.arguments()) == 1:
                forms[pi] = f
            elif test_space is not None:
                # A vanishing block on the sub-space of its row
                forms[pi] = ZeroBaseForm((Argument(test_space, 0, pi),))  # type: ignore

    if i is not None:
        if (num_rows := len(forms)) <= i:
            raise RuntimeError(f"Cannot extract block {i} from form with {num_rows} blocks.")
        if arity > 1 and j is not None:
            if (num_cols := len(forms[i])) <= j:
                raise RuntimeError(
                    f"Cannot extract block {i},{j} from form with {num_rows}x{num_cols} blocks."
                )
            return forms[i][j]  # type: ignore[return-value]
        else:
            return forms[i]  # type: ignore[return-value]
    else:
        if arity == 1:
            return tuple(forms)  # type: ignore[return-value]
        else:
            return tuple(tuple(row) for row in forms)  # type: ignore[return-value]
