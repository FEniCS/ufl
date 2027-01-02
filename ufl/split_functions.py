"""Algorithm for splitting a Coefficient or Argument into subfunctions."""
# Copyright (C) 2008-2016 Martin Sandve Alnæs
#
# This file is part of UFL (https://www.fenicsproject.org)
#
# SPDX-License-Identifier:    LGPL-3.0-or-later
#
# Modified by Anders Logg, 2008
# Modified by Pablo Brubeck, 2025

from collections.abc import Iterable

import numpy as np

from ufl.core.expr import Expr
from ufl.core.multiindex import FixedIndex
from ufl.domain import require_unique_domain
from ufl.finiteelement import AbstractFiniteElement
from ufl.functionspace import FunctionSpace
from ufl.indexed import Indexed
from ufl.permutation import compute_indices
from ufl.pullback import SymmetricPullback
from ufl.tensors import ListTensor, as_tensor
from ufl.utils.indexflattening import flatten_multiindex, shape_to_strides
from ufl.utils.sequences import product


def split(v: Expr) -> tuple[Expr, ...]:
    """Split a coefficient or argument.

    If v is a Coefficient or Argument in a mixed space, returns a tuple
    with the function components corresponding to the subelements.
    """
    # Default range is all of v
    begin = 0
    end: int | None = None

    if isinstance(v, Indexed):
        # Special case: split previous output of split again
        # Consistent with simple element, just return function in a tuple
        return (v,)

    elif isinstance(v, ListTensor):
        # Special case: split previous output of split again
        ops = tuple(v[i] for i in np.ndindex(v.ufl_shape))

        if all(isinstance(comp, Indexed) for comp in ops):
            args = [comp.ufl_operands[0] for comp in ops]
            if all(args[0] == args[i] for i in range(1, len(args))):
                # Get innermost terminal here and its element
                v = args[0]
                # Get relevant range of v components
                first, last = ops[0], ops[-1]
                # Narrowing for the type checker: all ops are Indexed, as checked above
                assert isinstance(first, Indexed) and isinstance(last, Indexed)
                (begin_index,) = first.ufl_operands[1]
                (end_index,) = last.ufl_operands[1]
                # The components were taken with fixed indices
                assert isinstance(begin_index, FixedIndex) and isinstance(end_index, FixedIndex)
                begin = int(begin_index)
                end = int(end_index) + 1
            else:
                raise ValueError(f"Don't know how to split {v}.")
        else:
            raise ValueError(f"Don't know how to split {v}.")

    # Special case: simple element, just return function in a tuple
    # v is duck-typed from here on: a Coefficient, an Argument or another expression that
    # has a function space and an element, such as a base form operator.
    element: AbstractFiniteElement = v.ufl_element()  # type: ignore[attr-defined]
    if element.num_sub_elements == 0:
        assert end is None
        return (v,)

    if len(v.ufl_shape) != 1:
        raise ValueError(
            "Don't know how to split tensor valued mixed functions without flattened index space."
        )

    domain = require_unique_domain(v, expand_mesh_sequence=False)

    # Compute value size and set default range end
    value_size: int = v.ufl_function_space().value_size  # type: ignore[attr-defined]
    if end is None:
        end = value_size
    else:
        # Recursively dive into mixedelement in to subelement
        # corresponding to beginning of range
        j = begin
        while True:
            domains = domain.iterable_like(element)
            for d, e in zip(domains, element.sub_elements):
                if j < FunctionSpace(d, e).value_size:
                    domain = d
                    element = e
                    break
                j -= FunctionSpace(d, e).value_size
            # Then break when we find the subelement that covers the whole range
            if FunctionSpace(domain, element).value_size == (end - begin):
                break

    # Build expressions representing the subfunction of v for each subelement
    offset = begin
    sub_functions = []

    # Deal with symmetry
    if isinstance(element.pullback, SymmetricPullback):
        symmetry = element.pullback._symmetry
        indices: Iterable[int] = (comp for idx, comp in sorted(symmetry.items()))
    else:
        indices = range(len(element.sub_elements))

    domains = tuple(domain.iterable_like(element))
    for i in indices:
        d = domains[i]
        e = element.sub_elements[i]
        # Get shape, size, indices, and v components
        # corresponding to subelement value
        shape = FunctionSpace(d, e).value_shape
        strides = shape_to_strides(shape)
        rank = len(shape)
        sub_size = product(shape)
        subindices = [flatten_multiindex(c, strides) for c in compute_indices(shape)]
        components = [v[k + offset] for k in subindices]

        # Shape components into same shape as subelement
        if rank == 0:
            (subv,) = components
        else:
            # The numpy stubs do not accept a list of arbitrary objects as an array
            subv = as_tensor(np.reshape(components, shape))  # type: ignore[arg-type]

        offset += sub_size
        sub_functions.append(subv)

    if end != offset:
        raise ValueError(
            "Function splitting failed to extract components for whole intended range."
        )

    return tuple(sub_functions)
