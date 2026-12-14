"""Apply coefficient split.

This module contains the apply_coefficient_split function that
decomposes mixed coefficients in the given Expr into components.

"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from functools import singledispatchmethod

import numpy as np

from ufl.classes import (
    Coefficient,
    ComponentTensor,
    Expr,
    FormArgument,
    FunctionSpace,
    Interpolate,
    MultiIndex,
    NegativeRestricted,
    PositiveRestricted,
    ReferenceGrad,
    ReferenceValue,
    Restricted,
    Terminal,
    Zero,
)
from ufl.core.multiindex import indices
from ufl.corealg.dag_traverser import DAGTraverser, VisitedCacheKey
from ufl.domain import extract_unique_domain
from ufl.form import BaseForm
from ufl.tensors import as_tensor


class CoefficientSplitter(DAGTraverser):
    """DAGTraverser to split mixed coefficients."""

    def __init__(
        self,
        coefficient_split: Mapping[Coefficient, Sequence[Coefficient]],
        compress: bool | None = True,
        visited_cache: dict[VisitedCacheKey, Expr | BaseForm] | None = None,
        result_cache: dict[Expr | BaseForm, Expr | BaseForm] | None = None,
    ) -> None:
        """Initialise.

        Args:
            coefficient_split: `dict` that maps mixed coefficients to their components.
            compress: If True, ``result_cache`` will be used.
            visited_cache: cache of intermediate results; expr -> r = self.process(expr, ...).
            result_cache: cache of result objects for memory reuse, r -> r.

        """
        super().__init__(compress=compress, visited_cache=visited_cache, result_cache=result_cache)
        self._coefficient_split = coefficient_split

    @staticmethod
    def _check_modified_terminal(op: Expr) -> None:
        """Check that a terminal modifier is applied to a terminal or another terminal modifier.

        The modifiers are passed down to the terminal, which would be wrong for an operand
        that is a general operator. An Interpolate is handled as a finite element terminal.
        """
        if not (isinstance(op, Terminal | Interpolate) or op._ufl_is_terminal_modifier_):
            raise ValueError(f"Must be a terminal or a terminal modifier: {op!r}.")

    @singledispatchmethod
    def process(
        self,
        o: Expr,
        reference_value: bool | None = False,
        reference_grad: int | None = 0,
        restricted: str | None = None,
    ) -> Expr:
        """Split mixed coefficients.

        Args:
            o: UFL Expression to be processed.
            reference_value: Whether :py:class:`ufl.classes.ReferenceValue` has been applied or not.
            reference_grad: Number of :py:class:`ufl.classes.ReferenceGrad`s that have been applied.
            restricted: '+', '-', or None.

        Returns:
            This ``o`` wrapped with :py:class:`ufl.classes.ReferenceValue` (if ``reference_value``),
            :py:class:`ufl.classes.ReferenceGrad` (``reference_grad`` times),
            and :py:class:`ufl.restriction.Restricted` (if
            ``restricted`` is '+' or '-'). The underlying terminal will be
            decomposed into components according to ``self._coefficient_split``.

        """
        return super().process(o)

    @process.register(Expr)
    def _(
        self,
        o: Expr,
        reference_value: bool | None = False,
        reference_grad: int | None = 0,
        restricted: str | None = None,
    ) -> Expr:
        """Handle Expr."""
        return self.reuse_if_untouched(
            o,
            reference_value=reference_value,
            reference_grad=reference_grad,
            restricted=restricted,
        )

    @process.register(ReferenceValue)
    def _(
        self,
        o: ReferenceValue,
        reference_value: bool | None = False,
        reference_grad: int | None = 0,
        restricted: str | None = None,
    ) -> Expr:
        """Handle ReferenceValue."""
        if reference_value:
            raise RuntimeError(f"Can not apply ReferenceValue on a ReferenceValue: got {o}")
        (op,) = o.ufl_operands
        self._check_modified_terminal(op)
        return self(
            op,
            reference_value=True,
            reference_grad=reference_grad,
            restricted=restricted,
        )

    @process.register(ReferenceGrad)
    def _(
        self,
        o: ReferenceGrad,
        reference_value: bool = False,
        reference_grad: int = 0,
        restricted: str | None = None,
    ) -> Expr:
        """Handle ReferenceGrad."""
        (op,) = o.ufl_operands
        self._check_modified_terminal(op)
        return self(
            op,
            reference_value=reference_value,
            reference_grad=reference_grad + 1,
            restricted=restricted,
        )

    @process.register(Restricted)
    def _(
        self,
        o: Restricted,
        reference_value: bool | None = False,
        reference_grad: int | None = 0,
        restricted: str | None = None,
    ) -> Expr:
        """Handle Restricted."""
        if restricted is not None:
            raise RuntimeError(f"Can not apply Restricted on a Restricted: got {o}")
        (op,) = o.ufl_operands
        self._check_modified_terminal(op)
        return self(
            op,
            reference_value=reference_value,
            reference_grad=reference_grad,
            restricted=o._side,
        )

    @process.register(Interpolate)
    def _(
        self,
        o: Interpolate,
        reference_value: bool | None = False,
        reference_grad: int = 0,
        restricted: str | None = None,
    ) -> Expr:
        """Handle Interpolate as a finite element terminal."""
        dual_arg, operand = o.argument_slots()
        operand = self(operand)
        o = o._ufl_expr_reconstruct_(operand, v=dual_arg)
        return self._handle_terminal(
            o,
            reference_value=reference_value,
            reference_grad=reference_grad,
            restricted=restricted,
        )

    @process.register(Terminal)
    def _(
        self,
        o: Terminal,
        reference_value: bool | None = False,
        reference_grad: int = 0,
        restricted: str | None = None,
    ) -> Expr:
        """Handle Terminal."""
        return self._handle_terminal(
            o,
            reference_value=reference_value,
            reference_grad=reference_grad,
            restricted=restricted,
        )

    @process.register(Coefficient)
    def _(
        self,
        o: Coefficient,
        reference_value: bool | None = False,
        reference_grad: int = 0,
        restricted: str | None = None,
    ) -> Expr:
        """Handle Coefficient."""
        if o not in self._coefficient_split:
            return self._handle_terminal(
                o,
                reference_value=reference_value,
                reference_grad=reference_grad,
                restricted=restricted,
            )
        if not reference_value:
            raise RuntimeError("ReferenceValue expected")
        beta = indices(reference_grad)
        components = []
        for coeff in self._coefficient_split[o]:
            c = self._handle_terminal(
                coeff,
                reference_value=reference_value,
                reference_grad=reference_grad,
                restricted=restricted,
                tdim=o.ufl_element().cell.topological_dimension,
            )
            for alpha in np.ndindex(coeff.ufl_element().reference_value_shape):
                components.append(c[alpha + beta])
        (i,) = indices(1)
        return ComponentTensor(as_tensor(components)[i], MultiIndex((i,) + beta))

    def _handle_terminal(
        self,
        o: Expr,
        reference_value: bool | None = False,
        reference_grad: int = 0,
        restricted: str | None = None,
        tdim: int | None = None,
    ) -> Expr:
        """Wrap terminal as needed."""
        c = o
        if reference_value:
            assert isinstance(c, FormArgument | Interpolate)
            c = ReferenceValue(c)
        for k in range(reference_grad):
            c = ReferenceGrad(c)
            if isinstance(c, Zero):
                gdim = c.ufl_shape[-1]
                c = Zero(
                    c.ufl_shape + (gdim,) * (reference_grad - k - 1),
                    c.ufl_free_indices,
                    c.ufl_index_dimensions,
                )
                break
        if restricted == "+":
            c = PositiveRestricted(c)
        elif restricted == "-":
            c = NegativeRestricted(c)
        elif restricted is not None:
            raise RuntimeError(f"Got unknown restriction: {restricted}")
        if reference_grad > 0 and tdim is not None:
            # For CellSequence composed of cells
            # with varying topological dimensions.
            # Example:
            # MixedElement([CG(hex), CG(quad)])
            # tdim = max([3 , 2]) = 3
            # ref_grad = [
            #     [rg00, rg01, rg02],
            #     [rg10, rg11,   0 ],  # <- pad with Zeros.
            # ]
            rg_shape_inner = c.ufl_shape
            rv_shape = c.ufl_shape[:-reference_grad]
            rg_shape_outer = rv_shape + (tdim,) * reference_grad
            components = np.full(rg_shape_outer, Zero())
            for alpha in np.ndindex(rg_shape_inner):
                components[alpha] = c[alpha]
            c = as_tensor(components)
        return c


def apply_coefficient_split(
    expr: Expr, coefficient_split: Mapping[Coefficient, Sequence[Coefficient]]
) -> Expr:
    """Split mixed coefficients.

    Args:
        expr: UFL expression.
        coefficient_split: `dict` that maps mixed coefficients to their components.

    Returns:
        ``expr`` with uderlying mixed coefficients split according to ``coefficient_split``.

    """
    if not coefficient_split:
        return expr
    return CoefficientSplitter(coefficient_split)(expr)


def build_coefficient_split(
    coefficients_to_split: Iterable[Coefficient],
) -> dict[Coefficient, list[Coefficient]]:
    """Map each mixed coefficient in ``coefficients_to_split`` to its per-mesh components.

    Args:
        coefficients_to_split: Coefficients with a mixed element to split.

    Returns:
        `dict` that maps each coefficient to its components, suitable for
        `CoefficientSplitter`/`apply_coefficient_split`.

    """
    coefficient_split = {}
    for c in coefficients_to_split:
        mesh = extract_unique_domain(c, expand_mesh_sequence=False)
        assert mesh is not None
        elem = c.ufl_element()
        coefficient_split[c] = [
            Coefficient(FunctionSpace(m, e))
            for m, e in zip(mesh.iterable_like(elem), elem.sub_elements)
        ]
    return coefficient_split
