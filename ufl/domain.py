"""Types for representing a geometric domain."""

# Copyright (C) 2008-2016 Martin Sandve Alnæs
#
# This file is part of UFL (https://www.fenicsproject.org)
#
# SPDX-License-Identifier:    LGPL-3.0-or-later

from __future__ import annotations  # To avoid cyclic import when type-hinting.

import numbers
from collections.abc import Hashable, Iterable, Iterator, Mapping, Sequence
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from ufl.core.expr import Expr
    from ufl.finiteelement import AbstractFiniteElement  # To avoid cyclic import when type-hinting.
    from ufl.form import BaseForm, Form
    from ufl.integral import Integral

from ufl.cell import AbstractCell, CellSequence
from ufl.core.ufl_id import attach_ufl_id
from ufl.core.ufl_type import UFLObject
from ufl.corealg.traversal import traverse_unique_terminals
from ufl.sobolevspace import H1

# Export list for ufl.classes
__all_classes__ = ["AbstractDomain", "Mesh", "MeshView"]


class AbstractDomain:
    """Symbolic representation of a geometric domain.

    Domain has only a geometric and a topological dimension.
    """

    def __init__(self, topological_dimension: int, geometric_dimension: int) -> None:
        """Initialise."""
        # Validate dimensions
        if not isinstance(geometric_dimension, numbers.Integral):
            raise ValueError(
                f"Expecting integer geometric dimension, not {geometric_dimension.__class__}"
            )
        if not isinstance(topological_dimension, numbers.Integral):
            raise ValueError(
                f"Expecting integer topological dimension, not {topological_dimension.__class__}"
            )
        if topological_dimension > geometric_dimension:
            raise ValueError("Topological dimension cannot be larger than geometric dimension.")

        # Store validated dimensions
        self._topological_dimension: int = topological_dimension
        self._geometric_dimension: int = geometric_dimension

    @property
    def geometric_dimension(self) -> int:
        """Return the dimension of the space this domain is embedded in."""
        return self._geometric_dimension

    @property
    def topological_dimension(self) -> int:
        """Return the dimension of the topology of this domain."""
        return self._topological_dimension

    def _ufl_sort_key_(self) -> tuple[int, int, str, tuple[object, ...]]:
        """Return UFL sort key."""
        raise NotImplementedError("_ufl_sort_key_() method not implemented")

    if TYPE_CHECKING:
        # Declared for type checking only. The concrete domains are UFLObjects,
        # which provide these.

        def _ufl_hash_data_(self) -> tuple[Hashable, ...]:
            """Return hashable data that uniquely defines this domain."""

        def _ufl_signature_data_(self, renumbering: Mapping[Any, int]) -> tuple[Hashable, ...]:
            """Return the signature data of this domain."""

    def ufl_cell(self) -> AbstractCell:
        """Get the cell."""
        raise NotImplementedError("ufl_cell() method not implemented")

    def ufl_coordinate_element(self) -> AbstractFiniteElement:
        """Get the coordinate element."""
        raise NotImplementedError("ufl_coordinate_element() method not implemented")

    def is_piecewise_linear_simplex_domain(self) -> bool:
        """Check if the domain is a piecewise linear simplex."""
        raise NotImplementedError("is_piecewise_linear_simplex_domain() method not implemented")

    @property
    def meshes(self) -> tuple[Mesh, ...]:
        """Return the component meshes."""
        raise NotImplementedError("meshes() method not implemented")

    def __len__(self) -> int:
        """Return number of component meshes."""
        return len(self.meshes)

    def __getitem__(self, i: int) -> Mesh:
        """Return i-th component mesh."""
        if i >= len(self):
            raise ValueError(f"index ({i}) >= num. component meshes ({len(self)})")
        return self.meshes[i]

    def __iter__(self) -> Iterator[Mesh]:
        """Return iterable component meshes."""
        return iter(self.meshes)

    def iterable_like(self, element: AbstractFiniteElement) -> Iterable[Mesh] | MeshSequence:
        """Return iterable object that is iterable like ``element``."""
        raise NotImplementedError("iterable_like() method not implemented")

    def can_make_function_space(self, element: AbstractFiniteElement) -> bool:
        """Check whether this mesh can make a function space with ``element``."""
        raise NotImplementedError("can_make_function_space() method not implemented")


# TODO: Would it be useful to have a domain representing R^d? E.g. for
# Expression.
# class EuclideanSpace(AbstractDomain):
#     def __init__(self, geometric_dimension):
#         AbstractDomain.__init__(self, geometric_dimension, geometric_dimension)


@attach_ufl_id
class Mesh(AbstractDomain, UFLObject):
    """Symbolic representation of a mesh."""

    if TYPE_CHECKING:
        # Declared for type checking only: attach_ufl_id provides these.

        def ufl_id(self) -> int:
            """Return the ufl_id of this object."""

        def _init_ufl_id(self, ufl_id: int | None) -> int:
            """Initialize new ufl_id for the object under construction."""

    _ufl_coordinate_element: AbstractFiniteElement

    def __init__(
        self,
        coordinate_element: AbstractFiniteElement,
        ufl_id: int | None = None,
        cargo: Any = None,
    ) -> None:
        """Initialise."""
        self._ufl_id = self._init_ufl_id(ufl_id)

        # Store reference to object that will not be used by UFL
        self._ufl_cargo = cargo
        if cargo is not None and cargo.ufl_id() != self._ufl_id:
            raise ValueError("Expecting cargo object (e.g. dolfin.Mesh) to have the same ufl_id.")

        # No longer accepting coordinates provided as a Coefficient
        from ufl.coefficient import Coefficient

        if isinstance(coordinate_element, Coefficient | AbstractCell):
            raise ValueError("Expecting a coordinate element in the ufl.Mesh construct.")

        # Store coordinate element
        self._ufl_coordinate_element = coordinate_element

        # Derive dimensions from element
        (gdim,) = coordinate_element.reference_value_shape
        tdim = coordinate_element.cell.topological_dimension
        AbstractDomain.__init__(self, tdim, gdim)

    def ufl_cargo(self) -> Any:
        """Return carried object that will not be used by UFL."""
        return self._ufl_cargo

    def ufl_coordinate_element(self) -> AbstractFiniteElement:
        """Get the coordinate element."""
        return self._ufl_coordinate_element

    def ufl_cell(self) -> AbstractCell:
        """Get the cell."""
        return self._ufl_coordinate_element.cell

    def is_piecewise_linear_simplex_domain(self) -> bool:
        """Check if the domain is a piecewise linear simplex."""
        ce = self._ufl_coordinate_element
        degree = ce.embedded_superdegree
        return degree is not None and degree <= 1 and ce in H1 and self.ufl_cell().is_simplex

    def __repr__(self) -> str:
        """Representation."""
        r = f"Mesh({self._ufl_coordinate_element!r}, {self._ufl_id!r})"
        return r

    def __str__(self) -> str:
        """Format as a string."""
        return f"<Mesh #{self._ufl_id}>"

    def _ufl_hash_data_(self) -> tuple[int, AbstractFiniteElement]:
        """UFL hash data."""
        return (self._ufl_id, self._ufl_coordinate_element)

    def _ufl_signature_data_(self, renumbering: Mapping[Any, int]) -> tuple[Hashable, ...]:
        """UFL signature data."""
        return ("Mesh", renumbering[self], self._ufl_coordinate_element)

    # NB! Dropped __lt__ here, don't want users to write 'mesh1 <
    # mesh2'.
    def _ufl_sort_key_(self) -> tuple[int, int, str, tuple[int, AbstractFiniteElement]]:
        """UFL sort key."""
        typespecific = (self._ufl_id, self._ufl_coordinate_element)
        return (self.geometric_dimension, self.topological_dimension, "Mesh", typespecific)

    @property
    def meshes(self) -> tuple[Mesh, ...]:
        """Return the component meshes."""
        return (self,)

    def iterable_like(self, element: AbstractFiniteElement) -> Iterable[Mesh]:
        """Return iterable object that is iterable like ``element``."""
        return iter(self for _ in range(element.num_sub_elements))

    def can_make_function_space(self, element: AbstractFiniteElement) -> bool:
        """Check whether this mesh can make a function space with ``element``."""
        # Can use with any element.
        return True


class MeshSequence(AbstractDomain, UFLObject):
    """Symbolic representation of a mixed mesh.

    This class represents a collection of meshes that, along with
    a :class:`MixedElement`, represent a mixed function space defined on
    multiple domains. This abstraction allows for defining the
    mixed function space with the conventional :class:`FunctionSpace`
    class and integrating multi-domain problems seamlessly.

    Currently, all component meshes must have the same cell type (and
    thus the same topological dimension).

    Currently, one can only perform cell integrations when
    :class:`MeshSequence` is used.

    .. code-block:: python3

        cell = triangle
        mesh0 = Mesh(FiniteElement("Lagrange", cell, 1, (2,), identity_pullback, H1))
        mesh1 = Mesh(FiniteElement("Lagrange", cell, 1, (2,), identity_pullback, H1))
        domain = MeshSequence([mesh0, mesh1])
        elem0 = FiniteElement("Lagrange", cell, 1, (), identity_pullback, H1)
        elem1 = FiniteElement("Lagrange", cell, 2, (), identity_pullback, H1)
        elem = MixedElement([elem0, elem1])
        V = FunctionSpace(domain, elem)
        v = TestFunction(V)
        v0, v1 = split(v)

    """

    def __init__(self, meshes: Sequence[Mesh]):
        """Initialise."""
        if any(isinstance(m, MeshSequence) for m in meshes):
            raise NotImplementedError("""
                Currently component meshes can not include MeshSequence instances""")
        self._ufl_cell = CellSequence(tuple(m.ufl_cell() for m in meshes))
        (gdim,) = set(m.geometric_dimension for m in meshes)
        tdim = self._ufl_cell.topological_dimension
        AbstractDomain.__init__(self, tdim, gdim)
        self._meshes = tuple(meshes)

    def ufl_cell(self) -> AbstractCell:
        """Get the cell."""
        return self._ufl_cell

    def __repr__(self) -> str:
        """Representation."""
        return f"MeshSequence({self._meshes!r})"

    def __str__(self) -> str:
        """Format as a string."""
        return f"<MeshSequence #{self._meshes}>"

    def _ufl_hash_data_(self) -> tuple[Hashable, ...]:
        """UFL hash data."""
        return ("MeshSequence", tuple(m._ufl_hash_data_() for m in self._meshes))

    def _ufl_signature_data_(self, renumbering: Mapping[Any, int]) -> tuple[Hashable, ...]:
        """UFL signature data."""
        return ("MeshSequence", tuple(m._ufl_signature_data_(renumbering) for m in self._meshes))

    def _ufl_sort_key_(self) -> tuple[int, int, str, tuple[tuple[object, ...], ...]]:
        """UFL sort key."""
        typespecific = tuple(m._ufl_sort_key_() for m in self._meshes)
        return (self.geometric_dimension, self.topological_dimension, "MeshSequence", typespecific)

    @property
    def meshes(self) -> tuple[Mesh, ...]:
        """Return the component meshes."""
        return self._meshes

    def iterable_like(self, element: AbstractFiniteElement) -> MeshSequence:
        """Return iterable object that is iterable like ``element``."""
        if len(self) != element.num_sub_elements:
            raise RuntimeError(f"""len(self) ({len(self)}) !=
                element.num_sub_elements ({element.num_sub_elements})""")
        return self

    def can_make_function_space(self, element: AbstractFiniteElement) -> bool:
        """Check whether this mesh can make a function space with ``element``."""
        if len(self) != element.num_sub_elements:
            return False
        else:
            return all(d.can_make_function_space(e) for d, e in zip(self, element.sub_elements))


@attach_ufl_id
class MeshView(AbstractDomain, UFLObject):
    """Symbolic representation of a mesh."""

    if TYPE_CHECKING:
        # Declared for type checking only: attach_ufl_id provides these.

        def ufl_id(self) -> int:
            """Return the ufl_id of this object."""

        def _init_ufl_id(self, ufl_id: int | None) -> int:
            """Initialize new ufl_id for the object under construction."""

    _ufl_mesh: Mesh

    def __init__(self, mesh: Mesh, topological_dimension: int, ufl_id: int | None = None) -> None:
        """Initialise."""
        self._ufl_id = self._init_ufl_id(ufl_id)

        # Store mesh
        self._ufl_mesh = mesh

        # Derive dimensions from element
        coordinate_element = mesh.ufl_coordinate_element()
        (gdim,) = coordinate_element.reference_value_shape
        tdim = coordinate_element.cell.topological_dimension
        AbstractDomain.__init__(self, tdim, gdim)

    def ufl_mesh(self) -> Mesh:
        """Get the mesh."""
        return self._ufl_mesh

    def ufl_cell(self) -> AbstractCell:
        """Get the cell."""
        return self._ufl_mesh.ufl_cell()

    def is_piecewise_linear_simplex_domain(self) -> bool:
        """Check if the domain is a piecewise linear simplex."""
        return self._ufl_mesh.is_piecewise_linear_simplex_domain()

    def __repr__(self) -> str:
        """Representation."""
        tdim = self.topological_dimension
        r = f"MeshView({self._ufl_mesh!r}, {tdim!r}, {self._ufl_id!r})"
        return r

    def __str__(self) -> str:
        """Format as a string."""
        return (
            f"<MeshView #{self._ufl_id} of dimension {self.topological_dimension} over"
            f" mesh {self._ufl_mesh}>"
        )

    def _ufl_hash_data_(self) -> tuple[Hashable, ...]:
        """UFL hash data."""
        return (self._ufl_id,) + self._ufl_mesh._ufl_hash_data_()

    def _ufl_signature_data_(self, renumbering: Mapping[Any, int]) -> tuple[Hashable, ...]:
        """UFL signature data."""
        return ("MeshView", renumbering[self], self._ufl_mesh._ufl_signature_data_(renumbering))

    # NB! Dropped __lt__ here, don't want users to write 'mesh1 <
    # mesh2'.
    def _ufl_sort_key_(self) -> tuple[int, int, str, tuple[int, Mesh]]:
        """UFL sort key."""
        typespecific = (self._ufl_id, self._ufl_mesh)
        return (self.geometric_dimension, self.topological_dimension, "MeshView", typespecific)


def as_domain(domain: Any) -> AbstractDomain:
    """Convert any valid object to an AbstractDomain type.

    Raises:
        ValueError: If ``domain`` is an expression or form that is not defined on a domain.
    """
    # A separate name for the result: ``domain`` is of an arbitrary type.
    mesh: Mesh
    if isinstance(domain, AbstractDomain):
        # Modern UFL files and dolfin behaviour
        (mesh,) = set(domain.meshes)
        return mesh
    try:
        return require_unique_domain(domain)
    except AttributeError:
        ufl_domain: AbstractDomain = domain.ufl_domain()
        (mesh,) = set(ufl_domain.meshes)
        return mesh


def sort_domains(domains: Iterable[AbstractDomain]) -> tuple[AbstractDomain, ...]:
    """Sort domains in a canonical ordering.

    Args:
        domains: Sequence of domains.

    Returns:
        `tuple` of sorted domains.

    """
    return tuple(sorted(domains, key=lambda domain: domain._ufl_sort_key_()))


def join_domains(
    domains: Iterable[AbstractDomain], expand_mesh_sequence: bool = True
) -> set[AbstractDomain]:
    """Take a list of domains and return a set with only unique domain objects.

    Args:
        domains: Sequence of domains.
        expand_mesh_sequence: If True, MeshSequence components are expanded.

    Returns:
        `set` of domains.

    """
    # Use hashing to join domains, ignore None
    joined_domains = set(domains) - set((None,))
    if expand_mesh_sequence:
        unrolled_joined_domains: set[AbstractDomain] = set()
        for domain in joined_domains:
            unrolled_joined_domains.update(domain.meshes)
        joined_domains = unrolled_joined_domains
    else:
        # Drop each mesh contained in a MeshSequence, so that the result expands to the same meshes.
        for domain in [d for d in joined_domains if isinstance(d, MeshSequence)]:
            joined_domains.difference_update(domain.meshes)

    if not joined_domains:
        return set()

    # Check geometric dimension compatibility
    gdims = set()
    for domain in joined_domains:
        gdims.add(domain.geometric_dimension)
    if len(gdims) != 1:
        raise ValueError("Found domains with different geometric dimensions.")

    return joined_domains


# TODO: Move these to an analysis module?


def extract_domains(
    expr: Expr | Form | Integral,
    expand_mesh_sequence: bool = True,
) -> tuple[AbstractDomain, ...]:
    """Return all domains expression is defined on.

    Args:
        expr: Expr or Form.
        expand_mesh_sequence: If True, MeshSequence components are expanded.

    Returns:
        `tuple` of domains.

    """
    from ufl.algorithms.traversal import iter_expressions
    from ufl.core.base_form_operator import BaseFormOperator
    from ufl.form import Form
    from ufl.integral import Integral

    if isinstance(expr, BaseFormOperator) and expand_mesh_sequence:
        # The argument slots carry domains that the operands cannot reach.
        return tuple(expr.ufl_domains())
    if isinstance(expr, Form):
        if not expand_mesh_sequence:
            raise NotImplementedError("""
                Currently, can only extract domains from a Form with expand_mesh_sequence=True""")
        # Be consistent with the numbering used in signature.
        return tuple(expr.domain_numbering().keys())
    elif isinstance(expr, Integral):
        domainlist = [expr.ufl_domain()]
        domainlist.extend(
            extract_domains(expr.integrand(), expand_mesh_sequence=expand_mesh_sequence)
        )
        return sort_domains(join_domains(domainlist, expand_mesh_sequence=expand_mesh_sequence))
    else:
        # iter_expressions decomposes FormSum/Action/Adjoint (and nested
        # Forms within them) down to plain Expr trees and leaf BaseForms
        # (e.g. ZeroBaseForm, Matrix), each of which traverse_unique_terminals
        # can walk directly. Fall back to the bare expr for anything it
        # doesn't recognise (e.g. a FunctionSpace), matching the
        # AttributeError that as_domain() relies on to catch that case.
        try:
            exprs = iter_expressions(expr)
        except ValueError:
            exprs = (expr,)
        domainlist = []
        for e in exprs:
            for t in traverse_unique_terminals(e):
                domainlist.extend(t.ufl_domains())
        return sort_domains(join_domains(domainlist, expand_mesh_sequence=expand_mesh_sequence))


def collect_domains(operands: Iterable[Expr | BaseForm]) -> tuple[AbstractDomain, ...]:
    """Return the unique domains of a collection of operands in canonical ordering.

    Args:
        operands: Operands of a BaseForm, each of which is a BaseForm or an Expr.

    Returns:
        `tuple` of sorted domains.

    """
    from ufl.form import BaseForm

    domains: list[AbstractDomain] = []
    for operand in operands:
        if isinstance(operand, BaseForm):
            domains.extend(operand.ufl_domains())
        else:
            domains.extend(extract_domains(operand))
    return sort_domains(join_domains(domains))


def extract_unique_domain(
    expr: Expr | Form, expand_mesh_sequence: bool = True
) -> AbstractDomain | None:
    """Return the single unique domain that the expression is defined on, or throw an error.

    For a base form operator, return the domain of the space returned by
    ``ufl_function_space()``. This space depends on the number of free arguments.
    Use the domains of the operands if that space is ``None``.

    Args:
        expr: UFL-expression or form to extract domain from.
        expand_mesh_sequence: If True, :py:class:`ufl.MeshSequence` components are expanded.

    Returns:
        domain.

    """
    from ufl.core.base_form_operator import BaseFormOperator

    domains: tuple[AbstractDomain, ...]
    if isinstance(expr, BaseFormOperator):
        space = expr.ufl_function_space()
        operator_domains: Iterable[AbstractDomain]
        if space is None:
            operator_domains = [
                domain
                for operand in expr.ufl_operands
                for domain in extract_domains(operand, expand_mesh_sequence=expand_mesh_sequence)
            ]
        else:
            operator_domains = space.ufl_domains()
        domains = tuple(join_domains(operator_domains, expand_mesh_sequence=expand_mesh_sequence))
    else:
        domains = extract_domains(expr, expand_mesh_sequence=expand_mesh_sequence)
    if len(domains) == 1:
        return domains[0]
    elif domains:
        raise ValueError("Found multiple domains, cannot return just one.")
    else:
        return None


def require_unique_domain(expr: Expr | Form, expand_mesh_sequence: bool = True) -> AbstractDomain:
    """Return the single unique domain of an expression that must have one.

    Use this instead of :py:func:`extract_unique_domain` where the result cannot be ``None``.

    Args:
        expr: UFL-expression or form to extract domain from.
        expand_mesh_sequence: If True, :py:class:`ufl.MeshSequence` components are expanded.

    Returns:
        domain.

    Raises:
        ValueError: If the expression has no domain, or more than one.

    """
    domain = extract_unique_domain(expr, expand_mesh_sequence=expand_mesh_sequence)
    if domain is None:
        from ufl.core.expr import ufl_err_str  # Avoid cyclic import

        raise ValueError(f"Expecting an expression with a domain, not {ufl_err_str(expr)}.")
    return domain


def find_geometric_dimension(expr: Expr) -> int:
    """Find the geometric dimension of an expression."""
    gdims = set()
    for t in traverse_unique_terminals(expr):
        # Can have multiple domains of the same cell type.
        domains = extract_domains(t)
        if len(domains) > 0:
            (gdim,) = set(domain.geometric_dimension for domain in domains)
            gdims.add(gdim)

    if len(gdims) != 1:
        raise ValueError("Cannot determine geometric dimension from expression.")
    (gdim,) = gdims
    return gdim
