"""Basic algebra operations."""
# Copyright (C) 2008-2016 Martin Sandve Alnæs
#
# This file is part of UFL (https://www.fenicsproject.org)
#
# SPDX-License-Identifier:    LGPL-3.0-or-later
#
# Modified by Anders Logg, 2008

from collections.abc import Mapping
from typing import Any

from ufl.checks import is_true_ufl_scalar, is_ufl_scalar
from ufl.constantvalue import ComplexValue, IntValue, ScalarValue, Zero, as_ufl, zero
from ufl.core.expr import Expr, ufl_err_str
from ufl.core.multiindex import Index, MultiIndex
from ufl.core.operator import Operator
from ufl.core.ufl_type import ufl_type
from ufl.index_combination_utils import merge_unique_indices
from ufl.indexed import Indexed
from ufl.precedence import parstr
from ufl.sorting import sorted_expr
from ufl.utils.stacks import StackDict

# --- Algebraic operators ---


@ufl_type
class Sum(Operator):
    """Sum."""

    __slots__ = ()

    def __new__(cls, a: Expr | complex, b: Expr | complex) -> Expr:  # type: ignore[misc]
        """Create a new Sum."""
        # Make sure everything is an Expr
        a = as_ufl(a)
        b = as_ufl(b)

        # Assert consistent tensor properties
        sh = a.ufl_shape
        fi = a.ufl_free_indices
        fid = a.ufl_index_dimensions
        if b.ufl_shape != sh:
            raise ValueError("Can't add expressions with different shapes.")
        if b.ufl_free_indices != fi:
            raise ValueError("Can't add expressions with different free indices.")
        if b.ufl_index_dimensions != fid:
            raise ValueError("Can't add expressions with different index dimensions.")

        # Skip adding zero
        if isinstance(a, Zero):
            return b
        elif isinstance(b, Zero):
            return a

        # Handle scalars specially and sort operands
        if isinstance(a, ScalarValue) and isinstance(b, ScalarValue):
            # Apply constant propagation
            return as_ufl(a._value + b._value)
        elif isinstance(a, ScalarValue):
            # Place scalar first
            # operands = (a, b)
            pass  # a, b = a, b
        elif isinstance(b, ScalarValue):
            # Place scalar first
            # operands = (b, a)
            a, b = b, a
        # elif a == b:
        #    # Replace a+b with 2*foo
        #    return 2*a
        else:
            # Otherwise sort operands in a canonical order
            # operands = (b, a)
            a, b = sorted_expr((a, b))

        # construct and initialize a new Sum object
        self = Operator.__new__(cls)
        self._init(a, b)
        return self

    def _init(self, a: Expr, b: Expr) -> None:
        """Initialise."""
        self.ufl_operands = (a, b)

    def __init__(self, a: Expr | complex, b: Expr | complex) -> None:
        """Initialise."""
        Operator.__init__(self)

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

    def _simplify_indexed(self, multiindex: MultiIndex) -> Expr:
        """Return a simplified Expr used in the constructor of Indexed(self, multiindex)."""
        a, b = self.ufl_operands
        return Sum(Indexed(a, multiindex), Indexed(b, multiindex))

    def evaluate(
        self,
        x: Any,
        mapping: Mapping[Expr, Any],
        component: tuple[int, ...],
        index_values: StackDict[Index, int],
    ) -> Any:
        """Evaluate."""
        return sum(o.evaluate(x, mapping, component, index_values) for o in self.ufl_operands)

    def __str__(self) -> str:
        """Format as a string."""
        return " + ".join([parstr(o, self) for o in self.ufl_operands])


@ufl_type
class Product(Operator):
    """The product of two or more UFL objects."""

    __slots__ = ("ufl_free_indices", "ufl_index_dimensions")
    ufl_free_indices: tuple[int, ...]
    ufl_index_dimensions: tuple[int, ...]

    def __new__(cls, a: Expr | complex, b: Expr | complex) -> Expr:  # type: ignore[misc]
        """Create a new product."""
        # Conversion
        a = as_ufl(a)
        b = as_ufl(b)

        # Type checking
        # Make sure everything is scalar
        if a.ufl_shape or b.ufl_shape:
            raise ValueError(
                "Product can only represent products of scalars, "
                f"got\n    {ufl_err_str(a)}\nand\n    {ufl_err_str(b)}"
            )

        # Simplification
        if isinstance(a, Zero) or isinstance(b, Zero):
            # Got any zeros? Return zero.
            fi, fid = merge_unique_indices(
                a.ufl_free_indices,
                a.ufl_index_dimensions,
                b.ufl_free_indices,
                b.ufl_index_dimensions,
            )
            return Zero((), fi, fid)
        if isinstance(a, ScalarValue) and isinstance(b, ScalarValue):  # const * const = const
            # FIXME: Handle free indices like with zero? I think
            # IntValue may be index annotated now?
            return as_ufl(a._value * b._value)
        elif isinstance(a, ScalarValue):  # 1 * b = b
            if a._value == 1:
                return b
            # a, b = a, b
        elif isinstance(b, ScalarValue):  # a * 1 = a
            if b._value == 1:
                return a
            a, b = b, a
        # elif a == b: # a * a = a**2 # TODO: Why? Maybe just remove this?
        #    if not a.ufl_free_indices:
        #        return a**2
        else:  # a * b = b * a
            # Sort operands in a semi-canonical order
            # (NB! This is fragile! Small changes here can have large effects.)
            a, b = sorted_expr((a, b))

        # Construction
        self = Operator.__new__(cls)
        self._init(a, b)
        return self

    def _init(self, a: Expr, b: Expr) -> None:
        """Constructor, called by __new__ with already checked arguments."""
        self.ufl_operands = (a, b)

        # Extract indices
        fi, fid = merge_unique_indices(
            a.ufl_free_indices, a.ufl_index_dimensions, b.ufl_free_indices, b.ufl_index_dimensions
        )
        self.ufl_free_indices = fi
        self.ufl_index_dimensions = fid

    def __init__(self, a: Expr | complex, b: Expr | complex) -> None:
        """Initialise."""
        Operator.__init__(self)

    ufl_shape = ()

    def evaluate(
        self,
        x: Any,
        mapping: Mapping[Expr, Any],
        component: tuple[int, ...],
        index_values: StackDict[Index, int],
    ) -> Any:
        """Evaluate."""
        ops = self.ufl_operands
        sh = self.ufl_shape
        if sh:
            if sh != ops[-1].ufl_shape:
                raise ValueError(
                    "Expecting nonscalar product operand to be the last by convention."
                )
            tmp = ops[-1].evaluate(x, mapping, component, index_values)
            ops = ops[:-1]
        else:
            tmp = 1
        for o in ops:
            tmp *= o.evaluate(x, mapping, (), index_values)
        return tmp

    def __str__(self) -> str:
        """Format as a string."""
        a, b = self.ufl_operands
        return " * ".join((parstr(a, self), parstr(b, self)))


@ufl_type
class Division(Operator):
    """Division."""

    __slots__ = ()

    def __new__(cls, a: Expr | complex, b: Expr | complex) -> Expr:  # type: ignore[misc]
        """Create a new Division."""
        # Conversion
        a = as_ufl(a)
        b = as_ufl(b)

        # Type checking
        # TODO: Enabled workaround for nonscalar division in __div__,
        # so maybe we can keep this assertion. Some algorithms may
        # need updating.
        if not is_ufl_scalar(a):
            raise ValueError("Expecting scalar nominator in Division.")
        if not is_true_ufl_scalar(b):
            raise ValueError("Division by non-scalar is undefined.")
        if isinstance(b, Zero):
            raise ValueError("Division by zero!")

        # Simplification
        # Simplification a/b -> a
        if isinstance(a, Zero) or (isinstance(b, ScalarValue) and b._value == 1):
            return a
        # Simplification "literal a / literal b" -> "literal value of
        # a/b". Avoiding integer division by casting to float
        if isinstance(a, ScalarValue) and isinstance(b, ScalarValue):
            try:
                # float() raises a TypeError for a complex value, which is handled below.
                return as_ufl(float(a._value) / float(b._value))  # type: ignore[arg-type]
            except TypeError:
                return as_ufl(complex(a._value) / complex(b._value))
        # Simplification "a / a" -> "1"
        # if not a.ufl_free_indices and not a.ufl_shape and a == b:
        #    return as_ufl(1)

        # Construction
        self = Operator.__new__(cls)
        self._init(a, b)
        return self

    def _init(self, a: Expr, b: Expr) -> None:
        """Initialise."""
        self.ufl_operands = (a, b)

    def __init__(self, a: Expr | complex, b: Expr | complex) -> None:
        """Initialise."""
        Operator.__init__(self)

    ufl_shape = ()  # self.ufl_operands[0].ufl_shape

    @property
    def ufl_free_indices(self) -> tuple[int, ...]:
        """Return the free indices of the first operand."""
        return self.ufl_operands[0].ufl_free_indices

    @property
    def ufl_index_dimensions(self) -> tuple[int, ...]:
        """Return the index dimensions of the first operand."""
        return self.ufl_operands[0].ufl_index_dimensions

    def evaluate(
        self,
        x: Any,
        mapping: Mapping[Expr, Any],
        component: tuple[int, ...],
        index_values: StackDict[Index, int],
    ) -> Any:
        """Evaluate."""
        a, b = self.ufl_operands
        a = a.evaluate(x, mapping, component, index_values)
        b = b.evaluate(x, mapping, component, index_values)
        return a / b

    def __str__(self) -> str:
        """Format as a string."""
        return f"{parstr(self.ufl_operands[0], self)} / {parstr(self.ufl_operands[1], self)}"


@ufl_type
class Power(Operator):
    """Power."""

    __slots__ = ()

    def __new__(cls, a: Expr | complex, b: Expr | complex) -> Expr:  # type: ignore[misc]
        """Create new Power."""
        # Conversion
        a = as_ufl(a)
        b = as_ufl(b)

        # Type checking
        if not is_true_ufl_scalar(a):
            raise ValueError(f"Cannot take the power of a non-scalar expression {ufl_err_str(a)}.")
        if not is_true_ufl_scalar(b):
            raise ValueError(f"Cannot raise an expression to a non-scalar power {ufl_err_str(b)}.")

        # Simplification
        if isinstance(a, ScalarValue) and isinstance(b, ScalarValue):
            return as_ufl(a._value**b._value)
        if isinstance(b, Zero):
            return IntValue(1)
        if isinstance(a, Zero) and isinstance(b, ScalarValue):
            if isinstance(b, ComplexValue):
                raise ValueError("Cannot raise zero to a complex power.")
            bf = float(b)
            if bf < 0:
                raise ValueError("Division by zero, cannot raise 0 to a negative power.")
            else:
                return zero()
        if isinstance(b, ScalarValue) and b._value == 1:
            return a

        # Construction
        self = Operator.__new__(cls)
        self._init(a, b)
        return self

    def _init(self, a: Expr, b: Expr) -> None:
        """Initialise."""
        self.ufl_operands = (a, b)

    def __init__(self, a: Expr | complex, b: Expr | complex) -> None:
        """Initialise."""
        Operator.__init__(self)

    ufl_shape = ()

    @property
    def ufl_free_indices(self) -> tuple[int, ...]:
        """Return the free indices of the first operand."""
        return self.ufl_operands[0].ufl_free_indices

    @property
    def ufl_index_dimensions(self) -> tuple[int, ...]:
        """Return the index dimensions of the first operand."""
        return self.ufl_operands[0].ufl_index_dimensions

    def evaluate(
        self,
        x: Any,
        mapping: Mapping[Expr, Any],
        component: tuple[int, ...],
        index_values: StackDict[Index, int],
    ) -> Any:
        """Evalute."""
        a, b = self.ufl_operands
        a = a.evaluate(x, mapping, component, index_values)
        b = b.evaluate(x, mapping, component, index_values)
        return a**b

    def __str__(self) -> str:
        """Format as a string."""
        a, b = self.ufl_operands
        return f"{parstr(a, self)} ** {parstr(b, self)}"


@ufl_type
class Abs(Operator):
    """Absolute value."""

    __slots__ = ()

    def __new__(cls, a: Expr | complex) -> Expr:  # type: ignore[misc]
        """Create a new Abs."""
        a = as_ufl(a)

        # Simplification
        if isinstance(a, Zero | Abs):
            return a
        if isinstance(a, Conj):
            return Abs(a.ufl_operands[0])
        if isinstance(a, ScalarValue):
            return as_ufl(abs(a._value))

        return Operator.__new__(cls)

    def __init__(self, a: Expr | complex) -> None:
        """Initialise."""
        # __new__ creates an instance only for an expression, which as_ufl returns unchanged
        Operator.__init__(self, (as_ufl(a),))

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

    def evaluate(
        self,
        x: Any,
        mapping: Mapping[Expr, Any],
        component: tuple[int, ...],
        index_values: StackDict[Index, int],
    ) -> Any:
        """Evaluate."""
        a = self.ufl_operands[0].evaluate(x, mapping, component, index_values)
        return abs(a)

    def __str__(self) -> str:
        """Format as a string."""
        (a,) = self.ufl_operands
        return f"|{parstr(a, self)}|"


@ufl_type
class Conj(Operator):
    """Complex conjugate."""

    __slots__ = ()

    def __new__(cls, a: Expr | complex) -> Expr:  # type: ignore[misc]
        """Creatr a new Conj."""
        a = as_ufl(a)

        # Simplification
        if isinstance(a, Abs | Real | Imag | Zero):
            return a
        if isinstance(a, Conj):
            return a.ufl_operands[0]
        if isinstance(a, ScalarValue):
            return as_ufl(a._value.conjugate())

        return Operator.__new__(cls)

    def __init__(self, a: Expr | complex) -> None:
        """Initialise."""
        # __new__ creates an instance only for an expression, which as_ufl returns unchanged
        Operator.__init__(self, (as_ufl(a),))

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

    def evaluate(
        self,
        x: Any,
        mapping: Mapping[Expr, Any],
        component: tuple[int, ...],
        index_values: StackDict[Index, int],
    ) -> Any:
        """Evaluate."""
        a = self.ufl_operands[0].evaluate(x, mapping, component, index_values)
        return a.conjugate()

    def __str__(self) -> str:
        """Format as a string."""
        (a,) = self.ufl_operands
        return f"conj({parstr(a, self)})"


@ufl_type
class Real(Operator):
    """Real part."""

    __slots__ = ()

    def __new__(cls, a: Expr | complex) -> Expr:  # type: ignore[misc]
        """Create a new Real."""
        a = as_ufl(a)

        # Simplification
        if isinstance(a, Conj):
            a = a.ufl_operands[0]
        if isinstance(a, Zero):
            return a
        if isinstance(a, ScalarValue):
            return as_ufl(a.real())
        if isinstance(a, Real):
            a = a.ufl_operands[0]

        return Operator.__new__(cls)

    def __init__(self, a: Expr | complex) -> None:
        """Initialise."""
        # __new__ creates an instance only for an expression, which as_ufl returns unchanged
        Operator.__init__(self, (as_ufl(a),))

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

    def evaluate(
        self,
        x: Any,
        mapping: Mapping[Expr, Any],
        component: tuple[int, ...],
        index_values: StackDict[Index, int],
    ) -> Any:
        """Evaluate."""
        a = self.ufl_operands[0].evaluate(x, mapping, component, index_values)
        return a.real

    def __str__(self) -> str:
        """Format as a string."""
        (a,) = self.ufl_operands
        return f"Re[{parstr(a, self)}]"


@ufl_type
class Imag(Operator):
    """Imaginary part."""

    __slots__ = ()

    def __new__(cls, a: Expr | complex) -> Expr:  # type: ignore[misc]
        """Create a new Imag."""
        a = as_ufl(a)

        # Simplification
        if isinstance(a, Zero):
            return a
        if isinstance(a, Real | Imag | Abs):
            return Zero(a.ufl_shape, a.ufl_free_indices, a.ufl_index_dimensions)
        if isinstance(a, ScalarValue):
            return as_ufl(a.imag())

        return Operator.__new__(cls)

    def __init__(self, a: Expr | complex) -> None:
        """Initialise."""
        # __new__ creates an instance only for an expression, which as_ufl returns unchanged
        Operator.__init__(self, (as_ufl(a),))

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

    def evaluate(
        self,
        x: Any,
        mapping: Mapping[Expr, Any],
        component: tuple[int, ...],
        index_values: StackDict[Index, int],
    ) -> Any:
        """Evaluate."""
        a = self.ufl_operands[0].evaluate(x, mapping, component, index_values)
        return a.imag

    def __str__(self) -> str:
        """Format as a string."""
        (a,) = self.ufl_operands
        return f"Im[{parstr(a, self)}]"
