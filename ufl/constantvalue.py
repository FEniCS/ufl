"""This module defines classes representing constant values."""

# Copyright (C) 2008-2016 Martin Sandve Alnæs
#
# This file is part of UFL (https://www.fenicsproject.org)
#
# SPDX-License-Identifier:    LGPL-3.0-or-later
#
# Modified by Anders Logg, 2011.
# Modified by Massimiliano Leoni, 2016.

from __future__ import annotations

import numbers
from collections.abc import Mapping, Sequence
from math import atan2
from typing import TYPE_CHECKING, Any, NoReturn, Self, SupportsFloat, overload

import ufl

# --- Helper functions imported here for compatibility---
from ufl.checks import is_python_scalar, is_true_ufl_scalar, is_ufl_scalar  # noqa: F401
from ufl.core.expr import Expr
from ufl.core.multiindex import FixedIndex, Index
from ufl.core.terminal import Terminal
from ufl.core.ufl_type import ufl_type
from ufl.utils.stacks import StackDict

if TYPE_CHECKING:
    from ufl.domain import AbstractDomain

# Precision for float formatting
precision: int | None = None


def format_float(x: float) -> str:
    """Format float value based on global UFL precision."""
    if precision:
        return "{:.{prec}}".format(float(x), prec=precision)
    else:
        return f"{float(x)}"


# --- Base classes for constant types ---


@ufl_type
class ConstantValue(Terminal):
    """Constant value."""

    __slots__ = ()

    def __init__(self) -> None:
        """Initialise."""
        Terminal.__init__(self)

    def is_cellwise_constant(self) -> bool:
        """Return whether this expression is spatially constant over each cell."""
        return True

    def ufl_domains(self) -> tuple[AbstractDomain, ...]:
        """Return tuple of domains related to this terminal object."""
        return ()


# TODO: Add geometric dimension/domain and Argument dependencies to Zero?
@ufl_type
class Zero(ConstantValue):
    """Representation of a zero valued expression.

    Class for representing zero tensors of different shapes.
    """

    _ufl_is_literal_ = True
    __slots__ = ("ufl_free_indices", "ufl_index_dimensions", "ufl_shape")
    ufl_shape: tuple[int, ...]
    ufl_free_indices: tuple[int, ...]
    ufl_index_dimensions: tuple[int, ...]

    _cache: dict[tuple[int, ...], Zero] = {}

    def __getnewargs__(self) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
        """Get new args."""
        return (self.ufl_shape, self.ufl_free_indices, self.ufl_index_dimensions)

    # Free indices are given by their counts with a tuple of dimensions, or in the old
    # format as Index objects with a dict of dimensions. Returns the cached instance
    # if there are no free indices, which need not be of type cls.
    def __new__(
        cls,
        shape: tuple[int, ...] = (),
        free_indices: tuple[int, ...] | tuple[Index, ...] = (),
        index_dimensions: tuple[int, ...] | dict[Index, int] | None = None,
    ) -> Zero:
        """Create new Zero."""
        if free_indices:
            self = ConstantValue.__new__(cls)
        else:
            cached = Zero._cache.get(shape)
            if cached is not None:
                return cached
            self = ConstantValue.__new__(cls)
            Zero._cache[shape] = self
        self._init(shape, free_indices, index_dimensions)
        return self

    def __init__(
        self,
        shape: tuple[int, ...] = (),
        free_indices: tuple[int, ...] | tuple[Index, ...] = (),
        index_dimensions: tuple[int, ...] | dict[Index, int] | None = None,
    ) -> None:
        """Initialise."""
        pass

    def _init(
        self,
        shape: tuple[int, ...] = (),
        free_indices: tuple[int, ...] | tuple[Index, ...] = (),
        index_dimensions: tuple[int, ...] | dict[Index, int] | None = None,
    ) -> None:
        """Initialise."""
        ConstantValue.__init__(self)

        if not all(isinstance(i, int) for i in shape):
            raise ValueError("Expecting tuple of int.")
        if not isinstance(free_indices, tuple):
            raise ValueError(f"Expecting tuple for free_indices, not {free_indices}.")

        self.ufl_shape = shape
        if not free_indices:
            self.ufl_free_indices = ()
            self.ufl_index_dimensions = ()
        elif all(isinstance(i, Index) for i in free_indices):  # Handle old input format
            if not isinstance(index_dimensions, dict) or not all(
                isinstance(i, Index) for i in index_dimensions.keys()
            ):
                raise ValueError(
                    f"Expecting dict of index dimensions keyed by Index, not {index_dimensions}"
                )
            # The isinstance check repeats the one above for the type checker.
            self.ufl_free_indices = tuple(
                sorted(i.count() for i in free_indices if isinstance(i, Index))
            )
            self.ufl_index_dimensions = tuple(
                d for i, d in sorted(index_dimensions.items(), key=lambda x: x[0].count())
            )
        else:  # Handle new input format
            if not all(isinstance(i, int) for i in free_indices):
                raise ValueError(f"Expecting tuple of integer free index ids, not {free_indices}")
            if not isinstance(index_dimensions, tuple) or not all(
                isinstance(i, int) for i in index_dimensions
            ):
                raise ValueError(
                    f"Expecting tuple of integer index dimensions, not {index_dimensions}"
                )

            # Assuming sorted now to avoid this cost, enable for debugging:
            # if sorted(free_indices) != list(free_indices):
            #    raise ValueError("Expecting sorted input. Remove this check later for efficiency.")

            # All free indices were checked to be of type int above.
            self.ufl_free_indices = free_indices  # type: ignore[assignment]
            self.ufl_index_dimensions = index_dimensions

    def evaluate(
        self,
        x: Any,
        mapping: Mapping[Expr, Any],
        component: tuple[int, ...],
        index_values: StackDict[Index, int],
        derivatives: tuple[int, ...] = (),
    ) -> float:
        """Evaluate."""
        return 0.0

    def __str__(self) -> str:
        """Format as a string."""
        if self.ufl_shape == () and self.ufl_free_indices == ():
            return "0"
        if self.ufl_free_indices == ():
            return f"0 (shape {self.ufl_shape})"
        if self.ufl_shape == ():
            return f"0 (index labels {self.ufl_free_indices})"
        return f"0 (shape {self.ufl_shape}, index labels {self.ufl_free_indices})"

    def __repr__(self) -> str:
        """Representation."""
        r = f"Zero({self.ufl_shape!r}, {self.ufl_free_indices!r}, {self.ufl_index_dimensions!r})"
        return r

    def __eq__(self, other: object) -> bool:
        """Check equalty."""
        if isinstance(other, Zero):
            if self is other:
                return True
            return (
                self.ufl_shape == other.ufl_shape
                and self.ufl_free_indices == other.ufl_free_indices
                and self.ufl_index_dimensions == other.ufl_index_dimensions
            )
        elif isinstance(other, int | float):
            return other == 0
        else:
            return False

    def __neg__(self) -> Self:
        """Negate."""
        return self

    def __abs__(self) -> Self:
        """Absolute value."""
        return self

    def __bool__(self) -> bool:
        """Convert to a bool."""
        return False

    __nonzero__ = __bool__

    def __float__(self) -> float:
        """Convert to a float."""
        return 0.0

    def __int__(self) -> int:
        """Convert to an int."""
        return 0

    def __complex__(self) -> complex:
        """Convert to a complex number."""
        return 0 + 0j


def zero(*shape: int | tuple[int, ...]) -> Zero:
    """UFL literal constant: Return a zero tensor with the given shape."""
    if len(shape) == 1 and isinstance(shape[0], tuple):
        return Zero(shape[0])
    else:
        # Zero raises an error if the shape is not a tuple of int.
        return Zero(shape)  # type: ignore[arg-type]


# --- Scalar value types ---


@ufl_type
class ScalarValue(ConstantValue):
    """A constant scalar value."""

    ufl_shape = ()
    ufl_free_indices = ()
    ufl_index_dimensions = ()
    __slots__ = ("_value",)
    # An int, a float or a complex; RealValue and IntValue narrow the type.
    _value: complex

    def __init__(self, value: complex) -> None:
        """Initialise."""
        ConstantValue.__init__(self)
        self._value = value

    def value(self) -> complex:
        """Get the value."""
        return self._value

    def evaluate(
        self,
        x: Any,
        mapping: Mapping[Expr, Any],
        component: tuple[int, ...],
        index_values: StackDict[Index, int],
        derivatives: tuple[int, ...] = (),
    ) -> complex:
        """Evaluate."""
        return 0.0 if derivatives else self._value

    def __eq__(self, other: object) -> bool:
        """Check equalty.

        This is implemented to allow comparison with python scalars.

        Note that this will make IntValue(1) != FloatValue(1.0),
        but ufl-python comparisons like
            IntValue(1) == 1.0
            FloatValue(1.0) == 1
        can still succeed. These will however not have the same
        hash value and therefore not collide in a dict.
        """
        if isinstance(other, type(self)):
            return self._value == other._value
        elif isinstance(other, int | float | complex):
            # FIXME: Disallow this, require explicit 'expr ==
            # IntValue(3)' instead to avoid ambiguities!
            return other == self._value
        else:
            return False

    def _ufl_compute_hash_(self) -> int:
        """Hash the value, so that equal values have equal hashes."""
        return hash((self._ufl_typecode_, self._value))

    def __str__(self) -> str:
        """Format as a string."""
        return str(self._value)

    def __float__(self) -> float:
        """Convert to a float."""
        # ComplexValue overrides this, every other scalar value is real.
        return float(self._value)  # type: ignore[arg-type]

    def __int__(self) -> int:
        """Convert to an int."""
        # ComplexValue overrides this, every other scalar value is real.
        return int(self._value)  # type: ignore[call-overload, no-any-return]

    def __complex__(self) -> complex:
        """Convert to a complex number."""
        return complex(self._value)

    def __neg__(self) -> Self:
        """Negate."""
        return type(self)(-self._value)

    # The absolute value of a ComplexValue is a FloatValue.
    def __abs__(self) -> ScalarValue:
        """Absolute value."""
        return type(self)(abs(self._value))

    def real(self) -> float:
        """Real part."""
        return self._value.real

    def imag(self) -> float:
        """Imaginary part."""
        return self._value.imag


@ufl_type
class ComplexValue(ScalarValue):
    """Representation of a constant, complex scalar."""

    _ufl_is_literal_ = True
    __slots__ = ()

    def __getnewargs__(self) -> tuple[complex]:
        """Get new args."""
        return (self._value,)

    def __new__(cls, value: complex | numbers.Complex) -> Expr:  # type: ignore[misc]
        """Create a new ComplexValue."""
        if value.imag == 0:
            if value.real == 0:
                return Zero()
            else:
                return FloatValue(value.real)
        else:
            return ConstantValue.__new__(cls)

    def __init__(self, value: complex | numbers.Complex) -> None:
        """Initialise."""
        ScalarValue.__init__(self, complex(value))

    def modulus(self) -> float:
        """Get the modulus."""
        return abs(self.value())

    def argument(self) -> float:
        """Get the argument."""
        return atan2(self.value().imag, self.value().real)

    def __repr__(self) -> str:
        """Representation."""
        r = f"{type(self).__name__}({self._value!r})"
        return r

    def __float__(self) -> NoReturn:
        """Convert to a float."""
        raise TypeError("ComplexValues cannot be cast to float")

    def __int__(self) -> NoReturn:
        """Convert to an int."""
        raise TypeError("ComplexValues cannot be cast to int")


@ufl_type
class RealValue(ScalarValue):
    """Abstract class used to differentiate real values from complex ones."""

    __slots__ = ()
    _value: float

    if TYPE_CHECKING:
        # Declared for type checking only, to narrow the type of the value.

        def value(self) -> float:
            """Get the value."""


@ufl_type
class FloatValue(RealValue):
    """Representation of a constant scalar floating point value."""

    _ufl_is_literal_ = True
    __slots__ = ()

    def __getnewargs__(self) -> tuple[float]:
        """Get new args."""
        return (self._value,)

    def __new__(cls, value: SupportsFloat) -> Expr:  # type: ignore[misc]
        """Create a new FloatValue."""
        if value == 0.0:
            # Always represent zero with Zero
            return Zero()
        return ConstantValue.__new__(cls)

    def __init__(self, value: SupportsFloat) -> None:
        """Initialise."""
        super().__init__(float(value))

    def __repr__(self) -> str:
        """Representation."""
        r = f"{type(self).__name__}({format_float(self._value)})"
        return r


@ufl_type
class IntValue(RealValue):
    """Representation of a constant scalar integer value."""

    _ufl_is_literal_ = True
    __slots__ = ()

    # The keys are the values as given, which need not be of type int.
    _cache: dict[int | numbers.Integral, IntValue] = {}
    _value: int

    if TYPE_CHECKING:
        # Declared for type checking only, to narrow the type of the value.

        def value(self) -> int:
            """Get the value."""

    def __getnewargs__(self) -> tuple[int]:
        """Get new args."""
        return (self._value,)

    def __new__(cls, value: int | numbers.Integral) -> Expr:  # type: ignore[misc]
        """Create a new IntValue."""
        if value == 0:
            # Always represent zero with Zero
            return Zero()
        # typeshed gives the absolute value of a numbers.Integral no ordering.
        elif abs(value) < 100:  # type: ignore[operator]
            # Small numbers are cached to reduce memory usage
            # (fly-weight pattern)
            self = IntValue._cache.get(value)
            if self is not None:
                return self
            self = RealValue.__new__(cls)
            IntValue._cache[value] = self
        else:
            self = RealValue.__new__(cls)
        self._init(value)
        return self

    def _init(self, value: int | numbers.Integral) -> None:
        """Initialise."""
        super().__init__(int(value))

    def __init__(self, value: int | numbers.Integral) -> None:
        """Initialise."""
        pass

    def __repr__(self) -> str:
        """Representation."""
        r = f"{type(self).__name__}({self._value!r})"
        return r


# --- Identity matrix ---


@ufl_type
class Identity(ConstantValue):
    """Representation of an identity matrix."""

    __slots__ = ("_dim", "ufl_shape")
    ufl_shape: tuple[int, ...]

    def __init__(self, dim: int) -> None:
        """Initialise."""
        ConstantValue.__init__(self)
        self._dim = dim
        self.ufl_shape = (dim, dim)

    def evaluate(
        self,
        x: Any,
        mapping: Mapping[Expr, Any],
        component: tuple[int, ...],
        index_values: StackDict[Index, int],
        derivatives: tuple[int, ...] = (),
    ) -> int:
        """Evaluate."""
        if derivatives:
            return 0
        a, b = component
        return 1 if a == b else 0

    def __getitem__(self, key: Any) -> Expr:
        """Get an item."""
        if len(key) != 2:
            raise ValueError("Size mismatch for Identity.")
        if all(isinstance(k, int | FixedIndex) for k in key):
            return IntValue(1) if (int(key[0]) == int(key[1])) else Zero()
        return Expr.__getitem__(self, key)

    def __str__(self) -> str:
        """Format as a string."""
        return "I"

    def __repr__(self) -> str:
        """Representation."""
        return f"Identity({self._dim})"

    def __eq__(self, other: object) -> bool:
        """Check equalty."""
        return isinstance(other, Identity) and self._dim == other._dim


# --- Permutation symbol ---


@ufl_type
class PermutationSymbol(ConstantValue):
    """Representation of a permutation symbol.

    This is also known as the Levi-Civita symbol, antisymmetric symbol,
    or alternating symbol.
    """

    __slots__ = ("_dim", "ufl_shape")
    ufl_shape: tuple[int, ...]

    def __init__(self, dim: int) -> None:
        """Initialise."""
        ConstantValue.__init__(self)
        self._dim = dim
        self.ufl_shape = (dim,) * dim

    # The value is returned as a UFL literal, not as a number.
    def evaluate(
        self,
        x: Any,
        mapping: Mapping[Expr, Any],
        component: tuple[int, ...],
        index_values: StackDict[Index, int],
        derivatives: tuple[int, ...] = (),
    ) -> Expr | int:
        """Evaluate."""
        return 0 if derivatives else self.__eps(component)

    def __getitem__(self, key: Any) -> Expr:
        """Get an item."""
        if len(key) != self._dim:
            raise ValueError("Size mismatch for PermutationSymbol.")
        if all(isinstance(k, int | FixedIndex) for k in key):
            return self.__eps(key)
        return Expr.__getitem__(self, key)

    def __str__(self) -> str:
        """Format as a string."""
        return "eps"

    def __repr__(self) -> str:
        """Representation."""
        return f"PermutationSymbol({self._dim})"

    def __eq__(self, other: object) -> bool:
        """Check equalty."""
        return isinstance(other, PermutationSymbol) and self._dim == other._dim

    def __eps(self, x: Sequence[int | FixedIndex]) -> Expr:
        """Get eps.

        This function body is taken from
        http://www.mathkb.com/Uwe/Forum.aspx/math/29865/N-integer-Levi-Civita
        """
        # Fixed indices are compared by their values.
        values = [int(k) for k in x]
        result = IntValue(1)
        for i, x1 in enumerate(values):
            for j in range(i + 1, len(values)):
                x2 = values[j]
                if x1 > x2:
                    result = -result
                elif x1 == x2:
                    return Zero()
        return result


@overload
def as_ufl(expression: Expr) -> Expr: ...


@overload
def as_ufl(expression: ufl.BaseForm) -> ufl.BaseForm: ...


@overload
def as_ufl(expression: complex | numbers.Complex) -> Expr: ...


# An argument is an Argument, which is an expression, or a Coargument, which is a BaseForm.
# Its common base class BaseArgument is neither, so a type checker needs this overload to
# accept the arguments of a form.
@overload
def as_ufl(expression: ufl.argument.BaseArgument) -> Expr | ufl.BaseForm: ...


def as_ufl(expression: object) -> Expr | ufl.BaseForm:
    """Converts expression to an Expr if possible."""
    if isinstance(expression, Expr | ufl.BaseForm):
        return expression
    elif isinstance(expression, numbers.Integral):
        return IntValue(expression)
    elif isinstance(expression, numbers.Real):
        return FloatValue(expression)
    elif isinstance(expression, numbers.Complex):
        return ComplexValue(expression)
    else:
        raise ValueError(
            f"Invalid type conversion: {expression} can not be converted to any UFL type."
        )
