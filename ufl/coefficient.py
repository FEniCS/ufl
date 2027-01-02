"""This module defines the Coefficient class and a number of related classes, including Constant."""

# Copyright (C) 2008-2016 Martin Sandve Alnæs
#
# This file is part of UFL (https://www.fenicsproject.org)
#
# SPDX-License-Identifier:    LGPL-3.0-or-later
#
# Modified by Anders Logg, 2008-2009.
# Modified by Massimiliano Leoni, 2016.
# Modified by Cecile Daversin-Catty, 2018.
# Modified by Ignacia Fierro-Piccardo 2023.

from collections.abc import Hashable, Mapping
from typing import Any, Self, cast, overload

from ufl.argument import Argument
from ufl.core.expr import Expr
from ufl.core.terminal import FormArgument
from ufl.core.ufl_type import UFLType, ufl_type
from ufl.domain import AbstractDomain
from ufl.duals import is_dual, is_primal
from ufl.finiteelement import AbstractFiniteElement
from ufl.form import BaseForm
from ufl.functionspace import (
    AbstractFunctionSpace,
    BaseFunctionSpace,
    DualSpace,
    FunctionSpace,
    MixedFunctionSpace,
)
from ufl.split_functions import split
from ufl.utils.counted import Counted

# --- The Coefficient class represents a coefficient in a form ---


class BaseCoefficient(UFLType, Counted):
    """UFL form argument type: Parent Representation of a form coefficient."""

    # Slots are disabled here because they cause trouble in PyDOLFIN
    # multiple inheritance pattern:
    # __slots__ = ("_count", "_ufl_function_space", "_repr", "_ufl_shape")
    __slots__ = ()

    _ufl_function_space: BaseFunctionSpace
    _ufl_shape: tuple[int, ...]
    _repr: str

    def __getnewargs__(self) -> tuple[BaseFunctionSpace, int]:
        """Get new args."""
        return (self._ufl_function_space, self._count)

    def __init__(self, function_space: AbstractFunctionSpace, count: int | None = None) -> None:
        """Initalise."""
        Counted.__init__(self, count, Coefficient)

        if not isinstance(function_space, AbstractFunctionSpace):
            raise ValueError("Expecting a FunctionSpace.")
        if type(function_space) is MixedFunctionSpace:
            raise ValueError(
                "Expecting a FunctionSpace. For a MixedFunctionSpace, use Coefficients."
            )
        # A subclass of MixedFunctionSpace is accepted, if it defines a value shape.
        function_space = cast("BaseFunctionSpace", function_space)

        # Subclasses provide the slots, since BaseCoefficient is a mixin without any.
        self._ufl_function_space = function_space  # type: ignore[misc]
        self._ufl_shape = function_space.value_shape  # type: ignore[misc]

        self._repr = f"BaseCoefficient({self._ufl_function_space!r}, {self._count!r})"  # type: ignore[misc]

    @property
    def ufl_shape(self) -> tuple[int, ...]:
        """Return the associated UFL shape."""
        return self._ufl_shape

    def ufl_function_space(self) -> BaseFunctionSpace:
        """Get the function space of this coefficient."""
        return self._ufl_function_space

    def ufl_domain(self) -> AbstractDomain | None:
        """Shortcut to get the domain of the function space of this coefficient."""
        return self._ufl_function_space.ufl_domain()

    def ufl_element(self) -> AbstractFiniteElement:
        """Shortcut to get the finite element of the function space of this coefficient."""
        return self._ufl_function_space.ufl_element()

    def is_cellwise_constant(self) -> bool:
        """Return whether this expression is spatially constant over each cell."""
        return self.ufl_element().is_cellwise_constant()

    def ufl_domains(self) -> tuple[AbstractDomain, ...]:
        """Return tuple of domains related to this terminal object."""
        return self._ufl_function_space.ufl_domains()

    def _ufl_signature_data_(self, renumbering: Mapping[Any, int]) -> Hashable:
        """Signature data.

        Signature data for form arguments depend on the global numbering
        of the form arguments and domains.
        """
        count = renumbering[self]
        fsdata = self._ufl_function_space._ufl_signature_data_(renumbering)
        return ("Coefficient", count, fsdata)

    def __str__(self) -> str:
        """Format as a string."""
        return f"w_{self._count}"

    def __repr__(self) -> str:
        """Representation."""
        return self._repr

    def __eq__(self, other: object) -> bool:
        """Check equality."""
        if not isinstance(other, BaseCoefficient):
            return False
        if self is other:
            return True
        return self._count == other._count and self._ufl_function_space == other._ufl_function_space


# A Cofunction is both a BaseCoefficient and a BaseForm, whose interfaces differ:
# BaseCoefficient.ufl_domain returns None where BaseForm.ufl_domain raises, and
# BaseForm.__eq__, which is used, builds an Equation where BaseCoefficient.__eq__
# returns a bool. The ignores on the class and on __eq__ mark these two conflicts.
@ufl_type
class Cofunction(BaseCoefficient, BaseForm):  # type: ignore[misc]
    """UFL form argument type: Representation of a form coefficient from a dual space."""

    __slots__ = (
        "_arguments",
        "_coefficients",
        "_count",
        "_counted_class",
        "_hash",
        "_repr",
        "_ufl_function_space",
        "_ufl_shape",
        "ufl_operands",
    )
    _primal = False
    _dual = True
    _ufl_is_terminal_ = True

    __eq__ = BaseForm.__eq__  # type: ignore[assignment]

    def __new__(cls, *args: Any, **kw: Any) -> Self:
        """Create a new Cofunction."""
        if args[0] and is_primal(args[0]):
            raise ValueError(
                "ufl.Cofunction takes in a dual space. If you want to define a coefficient "
                "in the primal space you should use ufl.Coefficient."
            )
        return super().__new__(cls)

    def __init__(self, function_space: AbstractFunctionSpace, count: int | None = None) -> None:
        """Initialise."""
        BaseCoefficient.__init__(self, function_space, count)
        BaseForm.__init__(self)

        self.ufl_operands = ()
        self._hash = None
        self._repr = f"Cofunction({self._ufl_function_space!r}, {self._count!r})"

    def equals(self, other: object) -> bool:
        """Check equality."""
        if type(other) is not Cofunction:
            return False
        if self is other:
            return True
        return bool(
            self._count == other._count and self._ufl_function_space == other._ufl_function_space
        )

    def __hash__(self) -> int:
        """Hash."""
        return hash(("Cofunction", hash(self._ufl_function_space), self._count))

    def _analyze_form_arguments(self) -> None:
        """Analyze which Argument and Coefficient objects can be found in the form."""
        # Define canonical numbering of arguments and coefficients
        # Cofunctions have one argument in primal space as they map from V to R.
        self._arguments = (Argument(self._ufl_function_space.dual(), 0),)
        self._coefficients = (self,)


@ufl_type
class Coefficient(FormArgument, BaseCoefficient):
    """UFL form argument type: Representation of a form coefficient."""

    _primal = True
    _dual = False

    __getnewargs__ = BaseCoefficient.__getnewargs__
    __str__ = BaseCoefficient.__str__
    _ufl_signature_data_ = BaseCoefficient._ufl_signature_data_

    # For a dual space the constructor returns a Cofunction, which is not a Coefficient:
    # mypy reports that with [misc] and then takes every call to give a Coefficient.
    @overload
    def __new__(cls, function_space: DualSpace, /, *args: Any, **kw: Any) -> Cofunction: ...  # type: ignore[misc]

    @overload
    def __new__(cls, function_space: FunctionSpace, /, *args: Any, **kw: Any) -> Self: ...

    @overload
    def __new__(  # type: ignore[misc]
        cls, function_space: AbstractFunctionSpace, /, *args: Any, **kw: Any
    ) -> "Self | Cofunction": ...

    def __new__(cls, *args: Any, **kw: Any) -> "Self | Cofunction":  # type: ignore[misc]
        """Create a new Coefficient."""
        if args[0] and is_dual(args[0]):
            return Cofunction(*args, **kw)
        return super().__new__(cls)

    def __init__(self, function_space: AbstractFunctionSpace, count: int | None = None) -> None:
        """Initialise."""
        FormArgument.__init__(self)
        BaseCoefficient.__init__(self, function_space, count)

        self._repr = f"Coefficient({self._ufl_function_space!r}, {self._count!r})"

    @property
    def ufl_shape(self) -> tuple[int, ...]:
        """Return the associated UFL shape."""
        return self._ufl_shape

    def ufl_domains(self) -> tuple[AbstractDomain, ...]:
        """Get the UFL domains."""
        return BaseCoefficient.ufl_domains(self)

    def __eq__(self, other: object) -> bool:
        """Check equality."""
        if not isinstance(other, Coefficient):
            return False
        if self is other:
            return True
        return self._count == other._count and self._ufl_function_space == other._ufl_function_space

    def __repr__(self) -> str:
        """Representation."""
        return self._repr


# --- Helper functions for subfunctions on mixed elements ---


@overload
def Coefficients(function_space: MixedFunctionSpace) -> list[Coefficient | Cofunction]: ...


@overload
def Coefficients(function_space: FunctionSpace) -> tuple[Expr, ...]: ...


@overload
def Coefficients(function_space: BaseFunctionSpace) -> tuple[Expr, ...] | tuple[Cofunction]: ...


def Coefficients(
    function_space: MixedFunctionSpace | BaseFunctionSpace,
) -> list[Coefficient | Cofunction] | tuple[Expr, ...] | tuple[Cofunction]:
    """Create a Coefficient in a mixed space.

    Returns a tuple with the function components corresponding to the subelements.
    """
    if isinstance(function_space, MixedFunctionSpace):
        return [
            Coefficient(fs) if is_primal(fs) else Cofunction(fs)
            for fs in function_space.ufl_sub_spaces()
        ]
    else:
        return split(Coefficient(function_space))
