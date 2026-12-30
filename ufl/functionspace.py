"""Types for representing function spaces."""

# Copyright (C) 2015-2016 Martin Sandve Alnæs
#
# This file is part of UFL (https://www.fenicsproject.org)
#
# SPDX-License-Identifier:    LGPL-3.0-or-later
#
# Modified by Massimiliano Leoni, 2016
# Modified by Cecile Daversin-Catty, 2018

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from ufl.cell import CellSequence
from ufl.core.ufl_type import UFLObject
from ufl.domain import Mesh, MeshSequence, join_domains, sort_domains
from ufl.duals import is_dual, is_primal
from ufl.utils.sequences import product

if TYPE_CHECKING:
    from collections.abc import Hashable, Mapping

    from ufl.domain import AbstractDomain
    from ufl.finiteelement import AbstractFiniteElement

# Export list for ufl.classes
__all_classes__ = [
    "AbstractFunctionSpace",
    "FunctionSpace",
    "DualSpace",
    "MixedFunctionSpace",
    "TensorProductFunctionSpace",
]


class AbstractFunctionSpace:
    """Abstract function space."""

    def ufl_sub_spaces(self) -> tuple[AbstractFunctionSpace, ...]:
        """Return ufl sub spaces."""
        raise NotImplementedError(
            f"Missing implementation of ufl_sub_spaces in {self.__class__.__name__}."
        )

    def ufl_domain(self) -> AbstractDomain | None:
        """Return the single domain of this space, or None if it has no domain."""
        raise NotImplementedError(f"{type(self).__name__} does not implement ufl_domain.")

    def ufl_domains(self) -> tuple[AbstractDomain, ...]:
        """Return the domains of this space."""
        raise NotImplementedError(
            f"Missing implementation of ufl_domains in {type(self).__name__}."
        )

    def ufl_element(self) -> AbstractFiniteElement:
        """Return the element of this space."""
        raise NotImplementedError(
            f"Missing implementation of ufl_element in {type(self).__name__}."
        )

    def dual(self) -> AbstractFunctionSpace:
        """Return the dual of this space."""
        raise NotImplementedError(f"Missing implementation of dual in {type(self).__name__}.")

    if TYPE_CHECKING:
        # Declared for type checking only. The concrete function spaces are UFLObjects,
        # which provide these.

        def _ufl_hash_data_(self) -> Hashable:
            """Return hashable data that uniquely defines this space."""

        def _ufl_signature_data_(self, renumbering: Mapping[Any, int]) -> Hashable:
            """Return the signature data of this space."""


class BaseFunctionSpace(AbstractFunctionSpace, UFLObject):
    """Base function space."""

    _ufl_domain: AbstractDomain | None
    _ufl_element: AbstractFiniteElement

    def __init__(
        self, domain: AbstractDomain | None, element: AbstractFiniteElement, label: str = ""
    ) -> None:
        """Initialise.

        Args:
            domain: The domain. If `element` is defined on a `CellSequence`, a
                single `Mesh` stands for a `MeshSequence` that repeats the mesh
                for each sub-element.
            element: The finite element.
            label: Label to distinguish spaces with the same domain and element.
        """
        if isinstance(domain, Mesh) and isinstance(element.cell, CellSequence):
            domain = MeshSequence(tuple(domain.iterable_like(element)))
        if domain is None:
            # DOLFIN hack
            # TODO: Is anything expected from element.cell in this case?
            pass
        else:
            try:
                domain_cell = domain.ufl_cell()
            except NotImplementedError:
                raise ValueError(
                    "Expected non-abstract domain for initalization of function space."
                )
            else:
                if element.cell != domain_cell:
                    raise ValueError("Non-matching cell of finite element and domain.")
            if not domain.can_make_function_space(element):
                raise ValueError(f"Mismatching domain ({domain}) and element ({element}).")
        AbstractFunctionSpace.__init__(self)
        self._label = label
        self._ufl_domain = domain
        self._ufl_element = element

    if TYPE_CHECKING:
        # Declared for type checking only. FunctionSpace and DualSpace implement this:
        # the dual of a space with a domain and an element is again such a space.

        def dual(self) -> BaseFunctionSpace:
            """Return the dual of this space."""

    @property
    def components(self) -> dict[tuple[int, ...], int]:
        """Get the numbering of the components of the element of this space.

        Returns:
            A map from the components of the values on a physical cell (eg (0, 1))
            to flat component numbers on the reference cell (eg 1)
        """
        from ufl.pullback import SymmetricPullback

        if isinstance(self._ufl_element.pullback, SymmetricPullback):
            return self._ufl_element.pullback._symmetry

        if len(self._ufl_element.sub_elements) == 0:
            return {(): 0}

        components: dict[tuple[int, ...], int] = {}
        offset = 0
        c_offset = 0
        for s in self.ufl_sub_spaces():
            for i, j in enumerate(np.ndindex(s.value_shape)):
                components[(offset + i,)] = c_offset + s.components[j]
            c_offset += max(s.components.values()) + 1
            offset += s.value_size
        return components

    def label(self) -> str:
        """Return the label that distinguishes spaces with the same domain and element."""
        return self._label

    def ufl_sub_spaces(self) -> tuple[BaseFunctionSpace, ...]:
        """Return ufl sub spaces."""
        return ()

    def ufl_domain(self) -> AbstractDomain | None:
        """Return ufl domain."""
        return self._ufl_domain

    def ufl_element(self) -> AbstractFiniteElement:
        """Return ufl element."""
        return self._ufl_element

    def ufl_domains(self) -> tuple[AbstractDomain, ...]:
        """Return ufl domains."""
        domain = self.ufl_domain()
        if domain is None:
            return ()
        else:
            return (domain,)

    def _named_hash_data(self, name: str) -> tuple[Hashable, ...]:
        """Return the hash data of a space of the type ``name``."""
        domain = self.ufl_domain()
        element = self.ufl_element()
        if domain is None:
            ddata = None
        else:
            ddata = domain._ufl_hash_data_()
        if element is None:
            edata = None
        else:
            edata = element._ufl_hash_data_()
        return (name, ddata, edata, self.label())

    def _ufl_hash_data_(self) -> Hashable:
        """UFL hash data."""
        return self._named_hash_data("BaseFunctionSpace")

    def _named_signature_data(self, renumbering: Any, name: str) -> tuple[Any, ...]:
        """Return the signature data of a space of the type ``name``."""
        domain = self.ufl_domain()
        element = self.ufl_element()
        if domain is None:
            ddata = None
        else:
            ddata = domain._ufl_signature_data_(renumbering)
        if element is None:
            edata = None
        else:
            edata = element._ufl_signature_data_()
        return (name, ddata, edata, self.label())

    def _ufl_signature_data_(self, renumbering: Mapping[Any, int]) -> Hashable:
        """UFL signature data."""
        return self._named_signature_data(renumbering, "BaseFunctionSpace")

    def __repr__(self) -> str:
        """Representation."""
        return f"BaseFunctionSpace({self._ufl_domain!r}, {self._ufl_element!r})"

    @property
    def value_shape(self) -> tuple[int, ...]:
        """Return the shape of the value space on a physical domain."""
        # The domain may be None (DOLFIN hack); a pull back that needs one fails on its own.
        return self._ufl_element.pullback.physical_value_shape(
            self._ufl_element,
            self._ufl_domain,  # type: ignore[arg-type]
        )

    @property
    def value_size(self) -> int:
        """Return the integer product of the value shape on a physical domain."""
        return product(self.value_shape)


class FunctionSpace(BaseFunctionSpace, UFLObject):
    """Representation of a Function space."""

    _primal = True
    _dual = False

    def dual(self) -> DualSpace:
        """Get the dual of the space."""
        return DualSpace(self._ufl_domain, self._ufl_element, label=self.label())

    def _ufl_hash_data_(self) -> Hashable:
        """UFL hash data."""
        return self._named_hash_data("FunctionSpace")

    def _ufl_signature_data_(self, renumbering: Mapping[Any, int]) -> Hashable:
        """UFL signature data."""
        return self._named_signature_data(renumbering, "FunctionSpace")

    def __repr__(self) -> str:
        """Representation."""
        return f"FunctionSpace({self._ufl_domain!r}, {self._ufl_element!r})"

    def __str__(self) -> str:
        """String."""
        return f"FunctionSpace({self._ufl_domain}, {self._ufl_element})"


class DualSpace(BaseFunctionSpace, UFLObject):
    """Representation of a Dual space."""

    _primal = False
    _dual = True

    def __init__(
        self, domain: AbstractDomain | None, element: AbstractFiniteElement, label: str = ""
    ) -> None:
        """Initialise."""
        BaseFunctionSpace.__init__(self, domain, element, label)

    def dual(self) -> FunctionSpace:
        """Get the dual of the space."""
        return FunctionSpace(self._ufl_domain, self._ufl_element, label=self.label())

    def _ufl_hash_data_(self) -> Hashable:
        """UFL hash data."""
        return self._named_hash_data("DualSpace")

    def _ufl_signature_data_(self, renumbering: Mapping[Any, int]) -> Hashable:
        """UFL signature data."""
        return self._named_signature_data(renumbering, "DualSpace")

    def __repr__(self) -> str:
        """Representation."""
        return f"DualSpace({self._ufl_domain!r}, {self._ufl_element!r})"

    def __str__(self) -> str:
        """String."""
        return f"DualSpace({self._ufl_domain}, {self._ufl_element})"


class TensorProductFunctionSpace(AbstractFunctionSpace, UFLObject):
    """Tensor product function space."""

    def __init__(self, *function_spaces: AbstractFunctionSpace) -> None:
        """Initialise."""
        AbstractFunctionSpace.__init__(self)
        self._ufl_function_spaces = function_spaces

    def ufl_sub_spaces(self) -> tuple[AbstractFunctionSpace, ...]:
        """Return ufl sub spaces."""
        return self._ufl_function_spaces

    def _ufl_hash_data_(self) -> Hashable:
        """UFL hash data."""
        return ("TensorProductFunctionSpace",) + tuple(
            V._ufl_hash_data_() for V in self.ufl_sub_spaces()
        )

    def _ufl_signature_data_(self, renumbering: Mapping[Any, int]) -> Hashable:
        """UFL signature data."""
        return ("TensorProductFunctionSpace",) + tuple(
            V._ufl_signature_data_(renumbering) for V in self.ufl_sub_spaces()
        )

    def __repr__(self) -> str:
        """Representation."""
        return f"TensorProductFunctionSpace(*{self._ufl_function_spaces!r})"

    def __str__(self) -> str:
        """String."""
        return self.__repr__()


class MixedFunctionSpace(AbstractFunctionSpace, UFLObject):
    """Mixed function space."""

    def __init__(self, *args: BaseFunctionSpace) -> None:
        """Initialise."""
        AbstractFunctionSpace.__init__(self)
        self._ufl_function_spaces = args
        self._ufl_elements = list()
        for fs in args:
            if isinstance(fs, BaseFunctionSpace):
                self._ufl_elements.append(fs.ufl_element())
            else:
                raise ValueError("Expecting BaseFunctionSpace objects")

        # A mixed FS is only primal/dual if all the subspaces are primal/dual"
        self._primal = all([is_primal(subspace) for subspace in self._ufl_function_spaces])
        self._dual = all([is_dual(subspace) for subspace in self._ufl_function_spaces])

    def ufl_sub_spaces(self) -> tuple[BaseFunctionSpace, ...]:
        """Return ufl sub spaces."""
        return self._ufl_function_spaces

    def ufl_sub_space(self, i: int) -> BaseFunctionSpace:
        """Return i-th ufl sub space."""
        return self._ufl_function_spaces[i]

    def dual(self, *args: int) -> MixedFunctionSpace:
        """Return the dual to this function space.

        If no additional arguments are passed then a MixedFunctionSpace is
        returned whose components are the duals of the originals.

        If additional arguments are passed, these must be integers. In this
        case, the MixedFunctionSpace which is returned will have dual
        components in the positions corresponding to the arguments passed, and
        the original components in the other positions.
        """
        if args:
            spaces = [
                space.dual() if i in args else space
                for i, space in enumerate(self._ufl_function_spaces)
            ]
            return MixedFunctionSpace(*spaces)
        else:
            return MixedFunctionSpace(*[space.dual() for space in self._ufl_function_spaces])

    def ufl_elements(self) -> list[AbstractFiniteElement]:
        """Return ufl elements."""
        return self._ufl_elements

    def ufl_element(self) -> AbstractFiniteElement:
        """Return ufl element."""
        if len(self._ufl_elements) == 1:
            return self._ufl_elements[0]
        else:
            raise ValueError(
                "Found multiple elements. Cannot return only one. "
                "Consider building a FunctionSpace from a MixedElement "
                "in case of homogeneous dimension."
            )

    def ufl_domains(self) -> tuple[AbstractDomain, ...]:
        """Return ufl domains."""
        return sort_domains(
            join_domains(
                [d for s in self._ufl_function_spaces for d in s.ufl_domains()],
                expand_mesh_sequence=False,
            )
        )

    def ufl_domain(self) -> AbstractDomain | None:
        """Return the domain that all the sub spaces share, or None if they have no domain."""
        domains = self.ufl_domains()
        if len(domains) == 1:
            return domains[0]
        elif domains:
            raise ValueError("Found multiple domains, cannot return just one.")
        else:
            return None

    def num_sub_spaces(self) -> int:
        """Return number of subspaces."""
        return len(self._ufl_function_spaces)

    def _ufl_hash_data_(self) -> Hashable:
        """UFL hash data."""
        return ("MixedFunctionSpace",) + tuple(V._ufl_hash_data_() for V in self.ufl_sub_spaces())

    def _ufl_signature_data_(self, renumbering: Mapping[Any, int]) -> Hashable:
        """UFL signature data."""
        return ("MixedFunctionSpace",) + tuple(
            V._ufl_signature_data_(renumbering) for V in self.ufl_sub_spaces()
        )

    def __repr__(self) -> str:
        """Representation."""
        return f"MixedFunctionSpace(*{self._ufl_function_spaces!r})"

    def __str__(self) -> str:
        """String."""
        return self.__repr__()
