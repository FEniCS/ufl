"""This module defines the ``Expr`` class, the superclass for all expression tree node types in UFL.

NB: A note about other operators not implemented here:

More operators (special functions) on ``Expr`` instances are defined in
``exproperators.py``, as well as the transpose ``A.T`` and spatial derivative
``a.dx(i)``.
This is to avoid circular dependencies between ``Expr`` and its subclasses.
"""
# Copyright (C) 2008-2016 Martin Sandve Alnæs
#
# This file is part of UFL (https://www.fenicsproject.org)
#
# SPDX-License-Identifier:    LGPL-3.0-or-later
#
# Modified by Anders Logg, 2008
# Modified by Massimiliano Leoni, 2016

from __future__ import annotations

import collections.abc
import typing

import ufl  # For annotations only: importing ufl.Index here would be circular.
import ufl.utils.stacks  # Qualified: Sphinx documents a class imported by name again.
from ufl.core.compute_expr_hash import compute_expr_hash
from ufl.core.ufl_type import UFLType, ufl_type

if typing.TYPE_CHECKING:
    from ufl.core.multiindex import MultiIndex


@ufl_type
class Expr(UFLType):
    """Base class for all UFL expression types.

    *Instance properties*
        Every ``Expr`` instance will have certain properties.
        The most important ones are ``ufl_operands``, ``ufl_shape``,
        ``ufl_free_indices``, and ``ufl_index_dimensions`` properties.
        Expressions are immutable and hashable.

    *Type traits*
        The ``Expr`` API defines a number of type traits that each subclass
        needs to provide. Most of these are specified indirectly via
        the arguments to the ``ufl_type`` class decorator, allowing UFL
        to do some consistency checks and automate most of the traits
        for most types. Type traits are accessed via a class or
        instance object of the form ``obj._ufl_traitname_``. See the source
        code for description of each type trait.

    *Operators*
        Some Python special functions are implemented in this class,
        some are implemented in subclasses, and some are attached to
        this class in the ``ufl_type`` class decorator.

    *Defining subclasses*
        To define a new expression class, inherit from either
        ``Terminal`` or ``Operator``, and apply the ``ufl_type`` class
        decorator with suitable arguments.  See the docstring of
        ``ufl_type`` for details on its arguments.  Looking at existing
        classes similar to the one you wish to add is a good
        idea. Looking through the comments in the ``Expr`` class and
        ``ufl_type`` to understand all the properties that may need to
        be specified is also a good idea. Note that many algorithms in
        UFL and form compilers will need handlers implemented for each
        new type::.

        .. code-block:: python

            @ufl_type
            class MyOperator(Operator):
                pass

    *Type collections*
        Types registered by ``ufl_type`` are collected, indexed by typecode,
        in ``ufl.core.ufl_type.registry``.
    """

    ufl_operands: tuple[Expr, ...]

    @property
    def ufl_shape(self) -> tuple[int, ...]:
        """The value shape of the expression."""
        raise NotImplementedError(f"Missing implementation of ufl_shape in {type(self).__name__}.")

    @property
    def ufl_free_indices(self) -> tuple[int, ...]:
        """The counts of the free indices of the expression."""
        raise NotImplementedError(
            f"Missing implementation of ufl_free_indices in {type(self).__name__}."
        )

    @property
    def ufl_index_dimensions(self) -> tuple[int, ...]:
        """The dimension of each free index of the expression."""
        raise NotImplementedError(
            f"Missing implementation of ufl_index_dimensions in {type(self).__name__}."
        )

    _ufl_is_terminal_modifier_: bool = False
    _ufl_is_in_reference_frame_: bool = False
    # Whether the type is a literal constant; read by form compilers.
    _ufl_is_literal_: bool = False
    # Operator precedence, used to parenthesise in str(). Assigned to every
    # expression class by ufl.precedence.assign_precedences on first use.
    _precedence: int

    # Subclasses should define __slots__ to freeze their member variables
    # and save memory by skipping the per-instance dict.
    __slots__ = ("__weakref__", "_hash")

    _hash: int | None

    # --- Basic object behaviour ---

    def __init_subclass__(cls, **kwargs: typing.Any) -> None:
        """Keep every expression type hashable.

        Python sets ``__hash__`` to ``None`` on a class that defines ``__eq__``
        without ``__hash__``. Expressions must stay hashable, so restore the
        expression hash. Customise hashing through ``_ufl_compute_hash_``.
        """
        super().__init_subclass__(**kwargs)
        if cls.__dict__.get("__hash__", Expr.__hash__) is None:
            cls.__hash__ = Expr.__hash__  # type: ignore[method-assign]

    def __getnewargs__(self) -> tuple[typing.Any, ...]:
        """Get newargs tuple.

        The tuple returned here is passed to as args to cls.__new__(cls, *args).

        This implementation passes the operands, which is () for terminals.

        May be necessary to override if __new__ is implemented in a subclass.
        """
        return self.ufl_operands

    def __init__(self) -> None:
        """Initialise."""
        self._hash = None

    # === Abstract functions that must be implemented by subclasses ===

    # --- Functions for reconstructing expression ---

    def _ufl_expr_reconstruct_(self, *operands: typing.Any) -> Expr:
        """Return a new object of the same type with new operands."""
        raise NotImplementedError(self.__class__._ufl_expr_reconstruct_)

    # --- Functions for geometric properties of expression ---

    # --- Functions for float evaluation ---

    def evaluate(
        self,
        x: typing.Any,
        mapping: collections.abc.Mapping[Expr, typing.Any],
        component: tuple[int, ...],
        index_values: ufl.utils.stacks.StackDict[ufl.Index, int],
    ) -> typing.Any:
        """Evaluate expression at given coordinate with given values for terminals."""
        raise ValueError(f"Symbolic evaluation of {type(self).__name__} not available.")

    def _evaluate_derivatives(
        self,
        x: typing.Any,
        mapping: collections.abc.Mapping[Expr, typing.Any],
        component: tuple[int, ...],
        index_values: ufl.utils.stacks.StackDict[ufl.Index, int],
        derivatives: tuple[int, ...],
    ) -> typing.Any:
        """Evaluate derivatives of the expression in the given directions.

        Terminals and the operators that pass the derivatives on to a terminal implement this.
        ``f(x)`` evaluates any other expression, since it expands the derivatives first.
        """
        raise NotImplementedError(
            f"Cannot evaluate derivatives of {type(self).__name__}. "
            "Expand the derivatives first, for example with ufl.algorithms.expand_derivatives."
        )

    def _ufl_evaluate_scalar_(self) -> typing.Any:
        if self.ufl_shape or self.ufl_free_indices:
            raise TypeError("Cannot evaluate a nonscalar expression to a scalar value.")
        v = self(())  # No known x
        # Evaluation returns an expression if a terminal has no value
        if isinstance(v, Expr) and not v._ufl_is_literal_:
            raise TypeError("Cannot evaluate an expression that has no value to a scalar value.")
        return v

    def __float__(self) -> float:
        """Try to evaluate as scalar and cast to float."""
        try:
            v = float(self._ufl_evaluate_scalar_())
        except Exception:
            v = NotImplemented
        return v

    def __complex__(self) -> complex:
        """Try to evaluate as scalar and cast to complex."""
        try:
            v = complex(self._ufl_evaluate_scalar_())
        except TypeError:
            v = NotImplemented
        return v

    def __bool__(self) -> bool:
        """By default, all Expr are nonzero/False."""
        return True

    def __nonzero__(self) -> bool:
        """By default, all Expr are nonzero/False."""
        return self.__bool__()

    @staticmethod
    def _ufl_coerce_(value: typing.Any) -> Expr:
        """Convert any value to a UFL type."""
        # Quick skip for most types
        if isinstance(value, Expr):
            return value

        # Conversion from non-ufl types
        # (the _ufl_from_*_ functions are attached to Expr by ufl_type)
        ufl_from_type = f"_ufl_from_{value.__class__.__name__}_"
        converted: Expr = getattr(Expr, ufl_from_type)(value)
        return converted

        # if hasattr(Expr, ufl_from_type):
        #     return getattr(Expr, ufl_from_type)(value)
        # Fail gracefully if no valid type conversion found
        # raise TypeError("Cannot convert a {0.__class__.__name__} to UFL type.".format(value))

    # --- Special functions for string representations ---

    # All subclasses must implement _ufl_signature_data_
    def _ufl_signature_data_(
        self, renumbering: collections.abc.Mapping[typing.Any, int]
    ) -> collections.abc.Hashable:
        """Return data that uniquely identifies form compiler relevant aspects of this object."""
        raise NotImplementedError(self.__class__._ufl_signature_data_)

    # All subclasses must implement __repr__
    def __repr__(self) -> str:
        """Return string representation this object can be reconstructed from."""
        raise NotImplementedError(self.__class__.__repr__)

    # All subclasses must implement __str__
    def __str__(self) -> str:
        """Return pretty print string representation of this object."""
        raise NotImplementedError(self.__class__.__str__)

    def _ufl_err_str_(self) -> str:
        """Return a short string to represent this Expr in an error message."""
        return f"<{type(self).__name__} id={id(self)}>"

    def _simplify_indexed(self, multiindex: MultiIndex) -> Expr:
        """Return a simplified Expr used in the constructor of Indexed(self, multiindex)."""
        raise NotImplementedError(self.__class__._simplify_indexed)

    # --- Special functions used for processing expressions ---

    def __eq__(self, other: object) -> bool:
        """Checks whether the two expressions are represented the exact same way.

        This does not check if the expressions are
        mathematically equal or equivalent! Used by sets and dicts.
        """
        raise NotImplementedError(self.__class__.__eq__)

    def _ufl_compute_hash_(self) -> int:
        """Compute the hash of this expression from the hashes of its operands."""
        raise NotImplementedError(self.__class__._ufl_compute_hash_)

    def __hash__(self) -> int:
        """Return hash."""
        return compute_expr_hash(self)

    def __len__(self) -> int:
        """Length of expression. Used for iteration over vector expressions."""
        s = self.ufl_shape
        if len(s) == 1:
            return s[0]
        raise NotImplementedError("Cannot take length of non-vector expression.")

    def __iter__(self) -> collections.abc.Iterator[Expr]:
        """Iteration over vector expressions."""
        for i in range(len(self)):
            yield self[i]

    def __floordiv__(self, other: typing.Any) -> typing.NoReturn:
        """UFL does not support integer division."""
        raise NotImplementedError(self.__class__.__floordiv__)

    def __pos__(self) -> typing.Self:
        """Unary + is a no-op."""
        return self

    def __round__(self, n: int | None = None) -> typing.Any:
        """Round to nearest integer or to nearest nth decimal."""
        val: typing.Any
        try:
            val = float(self._ufl_evaluate_scalar_())
            val = round(val, n)
        except TypeError:
            cval = complex(self._ufl_evaluate_scalar_())
            val = round(cval.real, n) + round(cval.imag, n) * 1j
        except TypeError:
            val = NotImplemented
        return val

    # For definitions see exproperators.py
    T: property

    if typing.TYPE_CHECKING:
        # Declared for type checking only. exproperators.py attaches the
        # implementations to Expr.

        def dx(self, *ii: typing.Any) -> Expr:
            """Return the partial derivative with respect to spatial variable number *ii*."""

        @typing.overload
        def __call__(self, arg: str) -> Expr: ...

        @typing.overload
        def __call__(
            self, arg: typing.Any, mapping: typing.Any = None, component: typing.Any = ()
        ) -> typing.Any: ...

        def __call__(
            self, arg: typing.Any, mapping: typing.Any = None, component: typing.Any = ()
        ) -> typing.Any:
            """Take the restriction or evaluate depending on argument."""

        def __ne__(self, other: typing.Any) -> bool:
            """Negate."""

        def __lt__(self, other: typing.Any) -> Expr:
            """A boolean expresion (left < right) for use with conditional."""

        def __gt__(self, other: typing.Any) -> Expr:
            """A boolean expresion (left > right) for use with conditional."""

        def __le__(self, other: typing.Any) -> Expr:
            """A boolean expresion (left <= right) for use with conditional."""

        def __ge__(self, other: typing.Any) -> Expr:
            """A boolean expresion (left >= right) for use with conditional."""

        def __xor__(self, other: typing.Any) -> Expr:
            """A^indices := as_tensor(A, indices)."""

        def __mul__(self, other: Expr | complex) -> Expr:
            """Multiply."""

        def __rmul__(self, other: Expr | complex) -> Expr:
            """Multiply."""

        def __truediv__(self, other: typing.Any) -> Expr:
            """Divide."""

        def __rtruediv__(self, other: typing.Any) -> Expr:
            """Divide."""

        def __add__(self, other: typing.Any) -> Expr:
            """Add."""

        def __radd__(self, other: typing.Any) -> Expr:
            """Add."""

        def __sub__(self, other: typing.Any) -> Expr:
            """Subtract."""

        def __rsub__(self, other: typing.Any) -> Expr:
            """Subtract."""

        def __div__(self, other: typing.Any) -> Expr:
            """Divide."""

        def __rdiv__(self, other: typing.Any) -> Expr:
            """Divide."""

        def __pow__(self, other: typing.Any) -> Expr:
            """Raise to a power."""

        def __rpow__(self, other: typing.Any) -> Expr:
            """Raise to a power."""

        def __neg__(self) -> Expr:
            """Negate."""

        def __abs__(self) -> Expr:
            """Take the absolute value."""

        def __getitem__(self, index: typing.Any) -> Expr:
            """Get item."""


def ufl_err_str(expr: object) -> str:
    """Return a UFL error string."""
    if hasattr(expr, "_ufl_err_str_"):
        err_str: str = expr._ufl_err_str_()
        return err_str
    else:
        return repr(expr)
