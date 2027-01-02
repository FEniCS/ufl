"""Support fpr non-literal values which are constant with respect to a domain."""

# Copyright (C) 2019 Michal Habera
#
# This file is part of UFL (https://www.fenicsproject.org)
#
# SPDX-License-Identifier:    LGPL-3.0-or-later

from collections.abc import Hashable, Mapping
from typing import TYPE_CHECKING, Any, Protocol, TypeAlias

from ufl.core.expr import Expr
from ufl.core.terminal import Terminal
from ufl.core.ufl_type import ufl_type
from ufl.domain import AbstractDomain, as_domain
from ufl.utils.counted import Counted

if TYPE_CHECKING:
    from ufl.form import Form


class _HasUFLDomain(Protocol):
    """An object that is defined on a domain, for example a function space."""

    def ufl_domain(self) -> AbstractDomain | None:
        """Return the domain."""


# What as_domain() converts to a domain
_DomainLike: TypeAlias = "AbstractDomain | Expr | Form | _HasUFLDomain"


@ufl_type
class Constant(Terminal, Counted):
    """Constant."""

    _ufl_domain: AbstractDomain

    def __init__(
        self, domain: _DomainLike, shape: tuple[int, ...] = (), count: int | None = None
    ) -> None:
        """Initalise."""
        Terminal.__init__(self)
        Counted.__init__(self, count, Constant)

        self._ufl_domain = as_domain(domain)
        self._ufl_shape = shape

        # Repr string is build in such way, that reconstruction
        # with eval() is possible
        self._repr = f"Constant({self._ufl_domain!r}, {self._ufl_shape!r}, {self._count!r})"

    @property
    def ufl_shape(self) -> tuple[int, ...]:
        """Get the UFL shape."""
        return self._ufl_shape

    def ufl_domain(self) -> AbstractDomain:
        """Get the UFL domain."""
        return self._ufl_domain

    def ufl_domains(self) -> tuple[AbstractDomain, ...]:
        """Get the UFL domains."""
        return (self.ufl_domain(),)

    def is_cellwise_constant(self) -> bool:
        """Return True if the function is cellwise constant."""
        return True

    def __str__(self) -> str:
        """Format as a string."""
        return f"c_{self._count}"

    def __repr__(self) -> str:
        """Representation."""
        return self._repr

    def __eq__(self, other: object) -> bool:
        """Check equality."""
        if not isinstance(other, Constant):
            return False
        if self is other:
            return True
        return (
            self._count == other._count
            and self._ufl_domain == other._ufl_domain
            and self._ufl_shape == self._ufl_shape
        )

    def _ufl_signature_data_(self, renumbering: Mapping[Any, int]) -> Hashable:
        """Signature data for constant depends on renumbering."""
        return (
            f"Constant({self._ufl_domain._ufl_signature_data_(renumbering)}, "
            f"{self._ufl_shape!r}, {renumbering[self]!r})"
        )


def VectorConstant(domain: _DomainLike, count: int | None = None) -> Constant:
    """Vector constant."""
    mesh = as_domain(domain)
    return Constant(mesh, shape=(mesh.geometric_dimension,), count=count)


def TensorConstant(domain: _DomainLike, count: int | None = None) -> Constant:
    """Tensor constant."""
    mesh = as_domain(domain)
    return Constant(mesh, shape=(mesh.geometric_dimension, mesh.geometric_dimension), count=count)
