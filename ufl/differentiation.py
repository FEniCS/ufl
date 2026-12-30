"""Differential operators."""

# Copyright (C) 2008-2016 Martin Sandve Alnæs
#
# This file is part of UFL (https://www.fenicsproject.org)
#
# SPDX-License-Identifier:    LGPL-3.0-or-later

from collections.abc import Mapping
from typing import Any

from ufl.argument import Argument, Coargument
from ufl.checks import is_cellwise_constant
from ufl.coefficient import Coefficient
from ufl.constantvalue import Zero
from ufl.core.base_form_operator import BaseFormOperator
from ufl.core.expr import Expr
from ufl.core.multiindex import Index
from ufl.core.operator import Operator
from ufl.core.terminal import Terminal
from ufl.core.ufl_type import ufl_type
from ufl.domain import (
    AbstractDomain,
    collect_domains,
    find_geometric_dimension,
    require_unique_domain,
)
from ufl.exprcontainers import ExprList, ExprMapping
from ufl.exprequals import expr_equals
from ufl.form import BaseForm
from ufl.functionspace import AbstractFunctionSpace
from ufl.precedence import parstr
from ufl.utils.counted import Counted
from ufl.utils.stacks import StackDict
from ufl.variable import Variable

# --- Basic differentiation objects ---


@ufl_type
class Derivative(Operator):
    """Base class for all derivative types."""

    __slots__ = ()

    def __init__(self, operands: tuple[Expr, ...]) -> None:
        """Initalise."""
        Operator.__init__(self, operands)


@ufl_type
class CoefficientDerivative(Derivative):
    """Derivative of form integrand w.r.t. the degrees of freedom in a discrete Coefficient."""

    __slots__ = ()
    ufl_operands: tuple[Expr, ExprList, ExprList, ExprMapping]

    def __new__(  # type: ignore[misc]
        cls,
        integrand: Expr | BaseForm,
        coefficients: ExprList,
        arguments: ExprList,
        coefficient_derivatives: ExprMapping,
    ) -> Expr:
        """Create a new CoefficientDerivative."""
        if not isinstance(coefficients, ExprList):
            raise ValueError("Expecting ExprList instance with Coefficients.")
        if not isinstance(arguments, ExprList):
            raise ValueError("Expecting ExprList instance with Arguments.")
        if not isinstance(coefficient_derivatives, ExprMapping):
            raise ValueError("Expecting ExprMapping for coefficient derivatives.")
        if isinstance(integrand, Zero):
            return integrand
        return Derivative.__new__(cls)

    def __init__(
        self,
        integrand: Expr | BaseForm,
        coefficients: ExprList,
        arguments: ExprList,
        coefficient_derivatives: ExprMapping,
    ) -> None:
        """Initalise."""
        if not isinstance(coefficient_derivatives, ExprMapping):
            coefficient_derivatives = ExprMapping(coefficient_derivatives)
        Derivative.__init__(
            self,
            # A BaseFormDerivative has a BaseForm as first operand, which is not an Expr.
            (integrand, coefficients, arguments, coefficient_derivatives),  # type: ignore[arg-type]
        )

    @property
    def ufl_shape(self) -> tuple[int, ...]:
        """Return the shape of the first operand."""
        return self.ufl_operands[0].ufl_shape

    @property
    def ufl_free_indices(self) -> tuple[int, ...]:
        """Return the free indices of the first operand."""
        return self.ufl_operands[0].ufl_free_indices

    @property
    def ufl_index_dimensions(self) -> tuple[int, ...]:
        """Return the index dimensions of the first operand."""
        return self.ufl_operands[0].ufl_index_dimensions

    def __str__(self) -> str:
        """Format as a string."""
        return (
            f"d/dfj {{ {self.ufl_operands[0]} }}, with fh={self.ufl_operands[1]}, dfh/dfj = "
            f"{self.ufl_operands[2]}, and coefficient derivatives {self.ufl_operands[3]}"
        )


@ufl_type
class CoordinateDerivative(CoefficientDerivative):
    """Derivative of the integrand of a form w.r.t. the SpatialCoordinates."""

    __slots__ = ()

    def __str__(self) -> str:
        """Format as a string."""
        return (
            f"d/dfj {{ {self.ufl_operands[0]} }}, with fh={self.ufl_operands[1]}, dfh/dfj = "
            f"{self.ufl_operands[2]}, and coordinate derivatives {self.ufl_operands[3]}"
        )


# A BaseFormDerivative is both an expression and a BaseForm. Its equality and its
# arithmetic are those of BaseForm, which build an Equation and return a BaseForm
# where Expr declares a bool and an Expr. The ignores on the class (for __truediv__,
# inherited from both) and on the assignments below mark these conflicts.
@ufl_type
class BaseFormDerivative(CoefficientDerivative, BaseForm):  # type: ignore[misc]
    """Derivative of a base form w.r.t the degrees of freedom in a discrete Coefficient."""

    ufl_operands: tuple[Expr, ExprList, ExprList, ExprMapping]

    def __init__(
        self,
        base_form: BaseForm,
        coefficients: ExprList,
        arguments: ExprList,
        coefficient_derivatives: ExprMapping,
    ) -> None:
        """Initalise."""
        CoefficientDerivative.__init__(
            self, base_form, coefficients, arguments, coefficient_derivatives
        )
        BaseForm.__init__(self)
        self._domains = None

    # The derivative of a BaseForm is a BaseForm, not an Expr.
    __eq__ = BaseForm.__eq__  # type: ignore[assignment]
    equals = expr_equals
    __add__ = BaseForm.__add__  # type: ignore[assignment]
    __radd__ = BaseForm.__radd__  # type: ignore[assignment]
    __sub__ = BaseForm.__sub__  # type: ignore[assignment]
    __rsub__ = BaseForm.__rsub__  # type: ignore[assignment]
    __neg__ = BaseForm.__neg__  # type: ignore[assignment]
    __mul__ = BaseForm.__mul__  # type: ignore[assignment]
    __rmul__ = BaseForm.__rmul__  # type: ignore[assignment]

    def _ufl_expr_reconstruct_(self, *operands: Any) -> "BaseFormDerivative":
        """Return a new object of the same type with new operands."""
        return type(self)(*operands)

    def _analyze_domains(self) -> None:
        """Collect the domains of the corresponding BaseForm and of the derivative direction."""
        self._domains = collect_domains(self.ufl_operands)

    def ufl_domains(self) -> tuple[AbstractDomain, ...]:
        """Return all domains found in the base form."""
        if self._domains is None:
            self._analyze_domains()
        assert self._domains is not None
        return self._domains

    def _analyze_form_arguments(self) -> None:
        """Collect the arguments of the corresponding BaseForm."""
        from ufl.algorithms.analysis import extract_coefficients, extract_type

        base_form, _, arguments, _ = self.ufl_operands
        assert isinstance(base_form, BaseForm)

        def arg_type(x: Expr | BaseForm) -> type[Argument] | type[Coargument]:
            if isinstance(x, BaseForm):
                return Coargument
            return Argument

        # Each derivative arguments can either be a:
        # - `ufl.BaseForm`: if it contains a `ufl.Coargument`
        # - or a `ufl.Expr`: if it contains a `ufl.Argument`
        # When a `Coargument` is encountered, it is treated as an
        # argument (i.e. as V* -> V* and not V* x V -> R) and should
        # result in one single argument (in the dual space).
        base_form_args = base_form.arguments() + tuple(
            arg for a in arguments.ufl_operands for arg in extract_type(a, arg_type(a))
        )
        # BaseFormDerivative's arguments don't necessarily contain BaseArgument objects only
        # -> e.g. `derivative(u ** 2, u, u)` with `u` a Coefficient.
        base_form_coeffs = base_form.coefficients() + tuple(
            arg for a in arguments.ufl_operands for arg in extract_coefficients(a)
        )
        self._arguments = base_form_args
        self._coefficients = base_form_coeffs


# As for BaseFormDerivative: an expression and a BaseForm, which both define __truediv__.
@ufl_type
class BaseFormCoordinateDerivative(BaseFormDerivative, CoordinateDerivative):  # type: ignore[misc]
    """Derivative of a base form w.r.t. the SpatialCoordinates."""

    def __init__(
        self,
        base_form: BaseForm,
        coefficients: ExprList,
        arguments: ExprList,
        coefficient_derivatives: ExprMapping,
    ) -> None:
        """Initalise."""
        BaseFormDerivative.__init__(
            self, base_form, coefficients, arguments, coefficient_derivatives
        )


@ufl_type
class BaseFormOperatorDerivative(BaseFormOperator, BaseFormDerivative):
    """Derivative of a base form operator w.r.t the degrees of freedom in a discrete Coefficient."""

    ufl_operands: tuple[BaseFormOperator, ExprList, ExprList, ExprMapping]

    @property
    def ufl_shape(self) -> tuple[int, ...]:
        """Return the shape of the first operand."""
        shape: tuple[int, ...] = self.ufl_operands[0].ufl_shape
        return shape

    @property
    def ufl_free_indices(self) -> tuple[int, ...]:
        """Return the free indices of the first operand."""
        return self.ufl_operands[0].ufl_free_indices

    @property
    def ufl_index_dimensions(self) -> tuple[int, ...]:
        """Return the index dimensions of the first operand."""
        return self.ufl_operands[0].ufl_index_dimensions

    # BaseFormOperatorDerivative is only needed because of a different
    # differentiation procedure for BaseformOperator objects.
    def __init__(
        self,
        base_form: BaseFormOperator,
        coefficients: ExprList,
        arguments: ExprList,
        coefficient_derivatives: ExprMapping,
    ) -> None:
        """Initalise."""
        BaseFormDerivative.__init__(
            self, base_form, coefficients, arguments, coefficient_derivatives
        )
        self._argument_slots = base_form._argument_slots
        self._function_space = base_form._function_space
        self._domains = None
        # BaseFormDerivative.__init__ does not reach Counted.__init__, which
        # Form.signature needs.
        Counted.__init__(self, counted_class=BaseFormOperator)

    # Enforce Operator reconstruction as Operator is a parent class of
    # both: BaseFormDerivative and BaseFormOperator.
    # Therefore the latter overwrites Operator reconstruction and we would have:
    #   -> BaseFormOperatorDerivative._ufl_expr_reconstruct_ =
    #   BaseFormOperator._ufl_expr_reconstruct_
    #
    # The result is an Expr and not always of this type: CoefficientDerivative.__new__
    # returns the first operand if it is Zero. The base classes declare narrower
    # return types, which this cannot meet.
    def _ufl_expr_reconstruct_(  # type: ignore[override]
        self,
        *operands: Any,
        function_space: AbstractFunctionSpace | None = None,
        derivatives: tuple[int, ...] | None = None,
        argument_slots: tuple[Any, ...] | None = None,
    ) -> Expr:
        if (
            (function_space is not None)
            or (derivatives is not None)
            or (argument_slots is not None)
        ):
            raise ValueError("_ufl_expr_reconstruct_ invoked with unused argument(s).")

        return Operator._ufl_expr_reconstruct_(self, *operands)

    def _analyze_form_arguments(self) -> None:
        """Collect the arguments of the derivative, which must have distinct numbers."""
        BaseFormDerivative._analyze_form_arguments(self)
        assert self._arguments is not None
        numbers = [a.number() for a in self._arguments]
        if len(set(numbers)) != len(numbers):
            raise ValueError("Same argument numbers in the operator and the derivative direction.")

    # Set __repr__
    __repr__ = Operator.__repr__

    # The operands, including the differentiated operator, determine the derivative.
    _ufl_compute_hash_ = Operator._ufl_compute_hash_

    def argument_slots(self) -> tuple[Expr | BaseForm, ...]:
        """Return a tuple of expressions containing argument and coefficient based expressions."""
        from ufl.algorithms.analysis import extract_arguments

        base_form, _, arguments, _ = self.ufl_operands
        assert isinstance(base_form, BaseForm)
        argument_slots: tuple[Expr | BaseForm, ...] = base_form.argument_slots() + tuple(
            arg for a in arguments for arg in extract_arguments(a)
        )
        return argument_slots

    # Unlike for a BaseFormDerivative, ``==`` is not delayed: the derivative of an operator
    # is compared like an expression, where BaseForm.__eq__ builds an Equation.
    def __eq__(self, other: object) -> bool:  # type: ignore[override]
        """Check for equality using the derivative operands."""
        if type(other) is not type(self):
            return False
        return self is other or self.ufl_operands == other.ufl_operands


@ufl_type
class BaseFormOperatorCoordinateDerivative(BaseFormOperatorDerivative, CoordinateDerivative):
    """Derivative of a base form operator w.r.t. the SpatialCoordinates."""

    def __init__(
        self,
        base_form: BaseFormOperator,
        coefficients: ExprList,
        arguments: ExprList,
        coefficient_derivatives: ExprMapping,
    ) -> None:
        """Initalise."""
        BaseFormOperatorDerivative.__init__(
            self, base_form, coefficients, arguments, coefficient_derivatives
        )


@ufl_type
class VariableDerivative(Derivative):
    """Variable Derivative."""

    __slots__ = (
        "ufl_free_indices",
        "ufl_index_dimensions",
        "ufl_shape",
    )
    ufl_shape: tuple[int, ...]
    ufl_free_indices: tuple[int, ...]
    ufl_index_dimensions: tuple[int, ...]

    def __new__(cls, f: Expr, v: Variable | Coefficient) -> Expr:  # type: ignore[misc]
        """Create a new VariableDerivative."""
        # Checks
        if not isinstance(f, Expr):
            raise ValueError("Expecting an Expr in VariableDerivative.")
        if not isinstance(v, Variable | Coefficient):
            raise ValueError("Expecting a Variable in VariableDerivative.")
        if v.ufl_free_indices:
            raise ValueError("Differentiation variable cannot have free indices.")

        # Simplification
        # Return zero if expression is trivially independent of variable
        if f._ufl_is_terminal_ and f != v:
            return Zero(f.ufl_shape + v.ufl_shape, f.ufl_free_indices, f.ufl_index_dimensions)

        # Construction
        return Derivative.__new__(cls)

    def __init__(self, f: Expr, v: Variable | Coefficient) -> None:
        """Initalise."""
        Derivative.__init__(self, (f, v))
        self.ufl_free_indices = f.ufl_free_indices
        self.ufl_index_dimensions = f.ufl_index_dimensions
        self.ufl_shape = f.ufl_shape + v.ufl_shape

    def __str__(self) -> str:
        """Format as a string."""
        if isinstance(self.ufl_operands[0], Terminal):
            return f"d{self.ufl_operands[0]}/d[{self.ufl_operands[1]}]"
        return f"d/d[{self.ufl_operands[1]}] {parstr(self.ufl_operands[0], self)}"


# --- Compound differentiation objects ---


@ufl_type
class CompoundDerivative(Derivative):
    """Base class for all compound derivative types."""

    __slots__ = ()

    def __init__(self, operands: tuple[Expr, ...]) -> None:
        """Initalise."""
        Derivative.__init__(self, operands)

    @property
    def ufl_free_indices(self) -> tuple[int, ...]:
        """Return the free indices of the first operand."""
        return self.ufl_operands[0].ufl_free_indices

    @property
    def ufl_index_dimensions(self) -> tuple[int, ...]:
        """Return the index dimensions of the first operand."""
        return self.ufl_operands[0].ufl_index_dimensions


@ufl_type
class Grad(CompoundDerivative):
    """Grad."""

    _ufl_is_terminal_modifier_ = True
    __slots__ = ("_dim",)
    _dim: int

    def __new__(cls, f: Expr) -> Expr:  # type: ignore[misc]
        """Create a new Grad."""
        # Return zero if expression is trivially constant
        if is_cellwise_constant(f):
            dim = find_geometric_dimension(f)
            return Zero(f.ufl_shape + (dim,), f.ufl_free_indices, f.ufl_index_dimensions)
        return CompoundDerivative.__new__(cls)

    def __init__(self, f: Expr) -> None:
        """Initalise."""
        CompoundDerivative.__init__(self, (f,))
        self._dim = find_geometric_dimension(f)

    def _ufl_expr_reconstruct_(self, *operands: Expr) -> Expr:
        """Return a new object of the same type with new operands."""
        (op,) = operands
        if is_cellwise_constant(op):
            if op.ufl_shape != self.ufl_operands[0].ufl_shape:
                raise ValueError("Operand shape mismatch in Grad reconstruct.")
            if self.ufl_operands[0].ufl_free_indices != op.ufl_free_indices:
                raise ValueError("Free index mismatch in Grad reconstruct.")
            return Zero(self.ufl_shape, self.ufl_free_indices, self.ufl_index_dimensions)
        return type(self)(op)

    def evaluate(
        self,
        x: Any,
        mapping: Mapping[Expr, Any],
        component: tuple[int, ...],
        index_values: StackDict[Index, int],
        derivatives: tuple[int, ...] = (),
    ) -> Any:
        """Get child from mapping and return the component asked for."""
        component, i = component[:-1], component[-1]
        return self.ufl_operands[0]._evaluate_derivatives(
            x, mapping, component, index_values, (*derivatives, i)
        )

    _evaluate_derivatives = evaluate

    @property
    def ufl_shape(self) -> tuple[int, ...]:
        """Get the UFL shape."""
        return self.ufl_operands[0].ufl_shape + (self._dim,)

    def __str__(self) -> str:
        """Format as a string."""
        return f"grad({self.ufl_operands[0]})"


@ufl_type
class ReferenceGrad(CompoundDerivative):
    """Reference grad."""

    _ufl_is_terminal_modifier_ = True
    _ufl_is_in_reference_frame_ = True
    __slots__ = ("_dim",)
    _dim: int

    def __new__(cls, f: Expr) -> Expr:  # type: ignore[misc]
        """Create a new ReferenceGrad."""
        # Return zero if expression is trivially constant
        if is_cellwise_constant(f):
            # TODO: Use max topological dimension if there are multiple topological dimensions.
            dim = require_unique_domain(f, expand_mesh_sequence=False).topological_dimension
            return Zero(f.ufl_shape + (dim,), f.ufl_free_indices, f.ufl_index_dimensions)
        return CompoundDerivative.__new__(cls)

    def __init__(self, f: Expr) -> None:
        """Initalise."""
        CompoundDerivative.__init__(self, (f,))
        # TODO: Use max topological dimension if there are multiple topological dimensions.
        self._dim = require_unique_domain(f, expand_mesh_sequence=False).topological_dimension

    def _ufl_expr_reconstruct_(self, *operands: Expr) -> Expr:
        """Return a new object of the same type with new operands."""
        (op,) = operands
        if is_cellwise_constant(op):
            if op.ufl_shape != self.ufl_operands[0].ufl_shape:
                raise ValueError("Operand shape mismatch in ReferenceGrad reconstruct.")
            if self.ufl_operands[0].ufl_free_indices != op.ufl_free_indices:
                raise ValueError("Free index mismatch in ReferenceGrad reconstruct.")
            return Zero(self.ufl_shape, self.ufl_free_indices, self.ufl_index_dimensions)
        return type(self)(op)

    def evaluate(
        self,
        x: Any,
        mapping: Mapping[Expr, Any],
        component: tuple[int, ...],
        index_values: StackDict[Index, int],
        derivatives: tuple[int, ...] = (),
    ) -> Any:
        """Get child from mapping and return the component asked for."""
        component, i = component[:-1], component[-1]
        return self.ufl_operands[0]._evaluate_derivatives(
            x, mapping, component, index_values, (*derivatives, i)
        )

    _evaluate_derivatives = evaluate

    @property
    def ufl_shape(self) -> tuple[int, ...]:
        """Get the UFL shape."""
        return self.ufl_operands[0].ufl_shape + (self._dim,)

    def __str__(self) -> str:
        """Format as a string."""
        return f"reference_grad({self.ufl_operands[0]})"


@ufl_type
class Div(CompoundDerivative):
    """Div."""

    _ufl_is_terminal_modifier_ = True
    __slots__ = ()

    def __new__(cls, f: Expr) -> Expr:  # type: ignore[misc]
        """Create a new Div."""
        if f.ufl_free_indices:
            raise ValueError("Free indices in the divergence argument is not allowed.")

        # Return zero if expression is trivially constant
        if is_cellwise_constant(f):
            return Zero(f.ufl_shape[:-1])  # No free indices asserted above

        return CompoundDerivative.__new__(cls)

    def __init__(self, f: Expr) -> None:
        """Initalise."""
        CompoundDerivative.__init__(self, (f,))

    @property
    def ufl_shape(self) -> tuple[int, ...]:
        """Get the UFL shape."""
        return self.ufl_operands[0].ufl_shape[:-1]

    def __str__(self) -> str:
        """Format as a string."""
        return f"div({self.ufl_operands[0]})"


@ufl_type
class ReferenceDiv(CompoundDerivative):
    """Reference divergence."""

    _ufl_is_terminal_modifier_ = True
    _ufl_is_in_reference_frame_ = True
    __slots__ = ()

    def __new__(cls, f: Expr) -> Expr:  # type: ignore[misc]
        """Create a new ReferenceDiv."""
        if f.ufl_free_indices:
            raise ValueError("Free indices in the divergence argument is not allowed.")

        # Return zero if expression is trivially constant
        if is_cellwise_constant(f):
            return Zero(f.ufl_shape[:-1])  # No free indices asserted above

        return CompoundDerivative.__new__(cls)

    def __init__(self, f: Expr) -> None:
        """Initalise."""
        CompoundDerivative.__init__(self, (f,))

    @property
    def ufl_shape(self) -> tuple[int, ...]:
        """Get the UFL shape."""
        return self.ufl_operands[0].ufl_shape[:-1]

    def __str__(self) -> str:
        """Format as a string."""
        return f"reference_div({self.ufl_operands[0]})"


@ufl_type
class NablaGrad(CompoundDerivative):
    """Nabla grad."""

    __slots__ = ("_dim",)
    _dim: int

    def __new__(cls, f: Expr) -> Expr:  # type: ignore[misc]
        """Create a new NablaGrad."""
        # Return zero if expression is trivially constant
        if is_cellwise_constant(f):
            dim = find_geometric_dimension(f)
            return Zero((dim,) + f.ufl_shape, f.ufl_free_indices, f.ufl_index_dimensions)
        return CompoundDerivative.__new__(cls)

    def __init__(self, f: Expr) -> None:
        """Initalise."""
        CompoundDerivative.__init__(self, (f,))
        self._dim = find_geometric_dimension(f)

    def _ufl_expr_reconstruct_(self, *operands: Expr) -> Expr:
        """Return a new object of the same type with new operands."""
        (op,) = operands
        if is_cellwise_constant(op):
            if op.ufl_shape != self.ufl_operands[0].ufl_shape:
                raise ValueError("Operand shape mismatch in NablaGrad reconstruct.")
            if self.ufl_operands[0].ufl_free_indices != op.ufl_free_indices:
                raise ValueError("Free index mismatch in NablaGrad reconstruct.")
            return Zero(self.ufl_shape, self.ufl_free_indices, self.ufl_index_dimensions)
        return type(self)(op)

    @property
    def ufl_shape(self) -> tuple[int, ...]:
        """Get the UFL shape."""
        return (self._dim,) + self.ufl_operands[0].ufl_shape

    def __str__(self) -> str:
        """Format as a string."""
        return f"nabla_grad({self.ufl_operands[0]})"


@ufl_type
class NablaDiv(CompoundDerivative):
    """Nabla div."""

    __slots__ = ()

    def __new__(cls, f: Expr) -> Expr:  # type: ignore[misc]
        """Create a new NablaDiv."""
        if f.ufl_free_indices:
            raise ValueError("Free indices in the divergence argument is not allowed.")

        # Return zero if expression is trivially constant
        if is_cellwise_constant(f):
            return Zero(f.ufl_shape[1:])  # No free indices asserted above

        return CompoundDerivative.__new__(cls)

    def __init__(self, f: Expr) -> None:
        """Initalise."""
        CompoundDerivative.__init__(self, (f,))

    @property
    def ufl_shape(self) -> tuple[int, ...]:
        """Get the UFL shape."""
        return self.ufl_operands[0].ufl_shape[1:]

    def __str__(self) -> str:
        """Format as a string."""
        return f"nabla_div({self.ufl_operands[0]})"


_curl_shapes: dict[tuple[int, ...], tuple[int, ...]] = {(): (2,), (2,): (), (3,): (3,)}


@ufl_type
class Curl(CompoundDerivative):
    """Compound derivative."""

    _ufl_is_terminal_modifier_ = True
    __slots__ = ("ufl_shape",)
    ufl_shape: tuple[int, ...]

    def __new__(cls, f: Expr) -> Expr:  # type: ignore[misc]
        """Create a new CompoundDerivative."""
        # Validate input
        sh = f.ufl_shape
        if f.ufl_shape not in ((), (2,), (3,)):
            raise ValueError("Expecting a scalar, 2D vector or 3D vector.")
        if f.ufl_free_indices:
            raise ValueError("Free indices in the curl argument is not allowed.")

        # Return zero if expression is trivially constant
        if is_cellwise_constant(f):
            sh = {(): (2,), (2,): (), (3,): (3,)}[sh]
            return Zero(sh)  # No free indices asserted above
        return CompoundDerivative.__new__(cls)

    def __init__(self, f: Expr) -> None:
        """Initalise."""
        CompoundDerivative.__init__(self, (f,))
        self.ufl_shape = _curl_shapes[f.ufl_shape]

    def __str__(self) -> str:
        """Format as a string."""
        return f"curl({self.ufl_operands[0]})"


@ufl_type
class ReferenceCurl(CompoundDerivative):
    """Reference curl."""

    _ufl_is_terminal_modifier_ = True
    _ufl_is_in_reference_frame_ = True
    __slots__ = ("ufl_shape",)
    ufl_shape: tuple[int, ...]

    def __new__(cls, f: Expr) -> Expr:  # type: ignore[misc]
        """Create a new ReferenceCurl."""
        # Validate input
        sh = f.ufl_shape
        if f.ufl_shape not in ((), (2,), (3,)):
            raise ValueError("Expecting a scalar, 2D vector or 3D vector.")
        if f.ufl_free_indices:
            raise ValueError("Free indices in the curl argument is not allowed.")

        # Return zero if expression is trivially constant
        if is_cellwise_constant(f):
            sh = {(): (2,), (2,): (), (3,): (3,)}[sh]
            return Zero(sh)  # No free indices asserted above
        return CompoundDerivative.__new__(cls)

    def __init__(self, f: Expr) -> None:
        """Initalise."""
        CompoundDerivative.__init__(self, (f,))
        self.ufl_shape = _curl_shapes[f.ufl_shape]

    def __str__(self) -> str:
        """Format as a string."""
        return f"reference_curl({self.ufl_operands[0]})"
