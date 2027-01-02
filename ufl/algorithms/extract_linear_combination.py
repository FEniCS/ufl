"""Tools to extract linear combinations from UFL expressions."""

# Copyright (C) 2026 Jørgen S. Dokken
#
# This file is part of UFL (https://www.fenicsproject.org)
#
# SPDX-License-Identifier:    LGPL-3.0-or-later

from functools import singledispatchmethod
from typing import Any

import ufl
import ufl.core.expr
from ufl.algorithms.remove_component_tensors import remove_component_tensors
from ufl.corealg.dag_traverser import DAGTraverser

_LinearCombination = list[
    tuple[
        ufl.classes.Expr,
        ufl.classes.Expr | ufl.classes.BaseForm | ufl.coefficient.BaseCoefficient,
    ]
]
"""The ``(weight, function)`` pairs of a linear combination."""

_Result = ufl.classes.Expr | _LinearCombination
"""A scalar weight, or a linear combination."""


class LinearCombinationExtractor(DAGTraverser[_Result]):
    """Bottom-up DAG traverser for extracting linear combinations.

    To process an arbitrary mathematical expression, this traverser categorizes
    every node in the DAG into one of two states, returning different types for each:

    1. Scalar Weights (Returns: {py:class}`ufl.core.expr.Expr`)
       If a node and all its children represent a global scalar value (e.g.,
       {py:class}`ufl.FloatValue`, {py:class}`ufl.Constant`), the traverser
       propagates the actual UFL expression upwards. It does not evaluate them
       to Python floats, preserving the full UFL AST of the constants.

    2. Spatial Fields (Returns: `list[tuple[ufl.core.expr.Expr, ufl.Coefficient]]`)
       If a node contains spatial functions (standard Coefficients), it must
       maintain the strict algebraic structure of a linear combination. Therefore,
       it returns a list of `(weight, function)` tuples, where `weight` is the
       accumulated UFL expression and `function` is the base spatial field.

    By strictly distinguishing between the two (checking `isinstance(..., list)`),
    the traverser can safely apply algebraic rules (e.g., multiplying a list by a
    scalar weight expression distributes the weight) and instantly catch illegal
    non-linear operations (e.g., attempting to multiply two lists together).
    """

    def __init__(self, **kwargs: Any) -> None:
        """Initialize LinearCombinationExtractor with memoization and no compression.

        Compression is disabled to avoid hashing unhashable return types (like lists)
        while preserving the `_visited_cache` memoization.
        """
        kwargs["compress"] = False
        super().__init__(**kwargs)

    @singledispatchmethod
    def process(self, o: ufl.classes.Expr, **kwargs: Any) -> _Result:
        """Fallback for any unsupported node types."""
        raise ValueError(f"Unsupported UFL node type for linear combinations: {type(o)}")

    # ---------------------------------------------------------
    # 1. Terminals (Leaves) - No children to evaluate
    # ---------------------------------------------------------
    @process.register
    def _(
        self,
        o: ufl.classes.IntValue | ufl.classes.FloatValue | ufl.classes.ScalarValue,
        **kwargs: Any,
    ) -> _Result:
        # Return the UFL expression itself
        return o

    @process.register
    def _(self, o: ufl.classes.Zero, **kwargs: Any) -> _Result:
        return o if o.ufl_shape == () else []

    @process.register
    def _(self, o: ufl.Constant, **kwargs: Any) -> _Result:
        if o.ufl_shape == ():
            return o
        raise ValueError(f"Only scalar constants are supported, got shape {o.ufl_shape}")

    @process.register
    def _(self, o: ufl.Matrix | ufl.coefficient.BaseCoefficient, **kwargs: Any) -> _Result:
        # Check for real-valued elements
        if isinstance(o, ufl.core.expr.Expr) and ufl.checks.is_scalar_constant_expression(o):
            return o
        return [(ufl.as_ufl(1.0), o)]

    # ---------------------------------------------------------
    # 2. Operators - Use @postorder to evaluate operands first
    # ---------------------------------------------------------
    @process.register
    @DAGTraverser.postorder
    def _(self, o: ufl.classes.Sum, *operands: _Result, **kwargs: Any) -> _Result:
        # If no operands are lists, this is a pure scalar addition.
        # We construct a new UFL expression by safely summing them.
        if all(not isinstance(op, list) for op in operands):
            res = operands[0]
            for op in operands[1:]:
                res = res + op
            return res

        # Otherwise, accumulate the spatial functions
        res = []
        for op_res in operands:
            if isinstance(op_res, list):
                res.extend(op_res)
            else:
                raise ValueError(
                    "Cannot directly add a raw scalar expression to a spatial function."
                )
        return res

    @process.register
    def _(self, o: ufl.Action, **kwargs: Any) -> _Result:
        # An Action node represents a matrix-vector product (e.g., A * u).
        # This cannot be reduced to a simple algebraic linear combination of arrays.
        raise ValueError("Non-linear expression detected: product of two spatial functions.")

    @process.register
    def _(self, o: ufl.classes.FormSum, **kwargs: Any) -> _Result:
        res = []
        components = o.components()
        weights = o.weights()
        for weight, comp in zip(weights, components):
            # Evaluate the base component (e.g., Matrix or Cofunction)
            comp_res = self(comp, **kwargs)

            # Evaluate the weight (in case it contains sub-expressions)
            w_res = self(weight, **kwargs) if isinstance(weight, ufl.classes.Expr) else weight
            if isinstance(w_res, list):
                raise ValueError(
                    "Non-linear expression detected: product of two spatial functions."
                )

            if isinstance(comp_res, list):
                # Distribute this FormSum weight into the component's linear combination
                res.extend([(w_res * w, f) for w, f in comp_res])
            else:
                raise ValueError(
                    "Cannot directly add a raw scalar expression to a spatial function."
                )

        return res

    @process.register
    @DAGTraverser.postorder
    def _(self, o: ufl.classes.Product, *operands: _Result, **kwargs: Any) -> _Result:
        op1_res, op2_res = operands
        # Each of the operands are either a scalar UFL expression (float, Constant, etc.)
        # or a list of (weight, function) tuples.
        # The following cases are possible:
        # 1. Both operands are scalars: return the product of the two UFL expressions.
        # 2. One operand is a scalar, the other is a list: distribute the scalar across the list.
        # 3. Both operands are lists: this is a non-linear operation and should raise an error.
        if isinstance(op1_res, list):
            if isinstance(op2_res, list):
                raise ValueError(
                    "Non-linear expression detected: product of two spatial functions."
                )
            return [(op2_res * w, f) for w, f in op1_res]
        if isinstance(op2_res, list):
            return [(op1_res * w, f) for w, f in op2_res]
        return op1_res * op2_res  # UFL operator overloading takes over

    @process.register
    @DAGTraverser.postorder
    def _(self, o: ufl.classes.Division, *operands: _Result, **kwargs: Any) -> _Result:
        num_res, den_res = operands
        if isinstance(den_res, list):
            raise ValueError("Non-linear expression detected: division by a spatial function.")

        if not isinstance(num_res, list):
            return num_res / den_res
        return [(w / den_res, f) for w, f in num_res]

    @process.register
    @DAGTraverser.postorder
    def _(self, o: ufl.classes.Power, *operands: _Result, **kwargs: Any) -> _Result:
        base_res, exp_res = operands
        if isinstance(base_res, list) or isinstance(exp_res, list):
            raise ValueError("Non-linear expression detected: power involving a spatial function.")
        return base_res**exp_res

    # ---------------------------------------------------------
    # 3. Tensor Components (Vector-Scalar multiplication & Slicing)
    # ---------------------------------------------------------
    @process.register
    def _(self, o: ufl.classes.MultiIndex, **kwargs: Any) -> _Result:
        return o

    @process.register
    @DAGTraverser.postorder
    def _(self, o: ufl.classes.Indexed, *operands: _Result, **kwargs: Any) -> _Result:
        base_res, indices_res = operands
        # The rule for a MultiIndex returns it unchanged. Checked for the type checker.
        assert isinstance(indices_res, ufl.classes.MultiIndex)

        if isinstance(base_res, list):
            # Propagate any valid indexing (free, fixed, or slice) to the spatial field
            res: _LinearCombination = []
            for w, f in base_res:
                # A function in an indexed expression is an expression, unlike a
                # component of a FormSum. Checked for the type checker.
                assert isinstance(f, ufl.classes.Expr)
                res.append((w, ufl.classes.Indexed(f, indices_res)))
            return res

        return ufl.classes.Indexed(base_res, indices_res)

    @process.register
    @DAGTraverser.postorder
    def _(self, o: ufl.classes.ComponentTensor, *operands: _Result, **kwargs: Any) -> _Result:
        expr_res, indices_res = operands
        # The rule for a MultiIndex returns it unchanged. Checked for the type checker.
        assert isinstance(indices_res, ufl.classes.MultiIndex)

        if isinstance(expr_res, list):
            res: _LinearCombination = []
            for w, f in expr_res:
                # A function in a component tensor is an expression, unlike a
                # component of a FormSum. Checked for the type checker.
                assert isinstance(f, ufl.classes.Expr)
                # 1. Reconstruct the tensor operation around the spatial field
                reconstructed_func = ufl.classes.ComponentTensor(f, indices_res)

                # 2. Safely collapse implicit operations (like vector*scalar) back
                #    down to the base function. Genuine slices (like T[0, :]) will
                #    naturally be preserved here!
                simplified_func = remove_component_tensors(reconstructed_func)

                res.append((w, simplified_func))
            return res

        return ufl.classes.ComponentTensor(expr_res, indices_res)


def extract_linear_combination(
    expr: ufl.core.expr.Expr | ufl.form.BaseForm,
) -> _LinearCombination:
    """Wrapper to initialize traverser and extract linear combinations.

    Returns:
        A list of tuples where the first element is the UFL expression of the
        weight, and the second element is the base UFL Coefficient (spatial function).
    """
    extractor = LinearCombinationExtractor()
    final_result = extractor(expr)

    if not isinstance(final_result, list):
        raise ValueError("Expression evaluated to a pure scalar, no spatial functions found.")

    return final_result
