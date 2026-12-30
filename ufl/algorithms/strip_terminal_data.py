"""Algorithm for replacing form arguments with 'stripped' versions.

In the stripped version, any data-carrying objects have been extracted to a mapping.
"""

from collections.abc import Mapping
from functools import singledispatchmethod
from typing import overload

import ufl.classes
from ufl.algorithms.replace import replace
from ufl.classes import (
    Coefficient,
    Constant,
    Form,
    FunctionSpace,
    Integral,
    Mesh,
    MeshView,
    MixedFunctionSpace,
    TensorProductFunctionSpace,
)
from ufl.corealg.dag_traverser import DAGTraverser
from ufl.domain import AbstractDomain
from ufl.functionspace import AbstractFunctionSpace, BaseFunctionSpace

_TerminalData = tuple[
    dict[ufl.classes.Expr, ufl.classes.Expr], dict[AbstractDomain, AbstractDomain]
]
"""Maps from the stripped terminals and domains to the original ones."""


class TerminalStripper(DAGTraverser[ufl.classes.Expr]):
    """Terminal stripper."""

    def __init__(self) -> None:
        """Initialise."""
        super().__init__()
        self.mapping: dict[ufl.classes.Expr, ufl.classes.Expr] = {}

    @singledispatchmethod
    def process(self, o: ufl.classes.Expr) -> ufl.classes.Expr:
        """Process ``o``."""
        return super().process(o)

    @process.register
    def _(self, o: ufl.classes.Expr) -> ufl.classes.Expr:
        return self.reuse_if_untouched(o)

    @process.register
    def _(self, o: ufl.classes.Argument) -> ufl.classes.Expr:
        """Apply to argument."""
        o_new = o.reconstruct(function_space=strip_function_space(o.ufl_function_space()))
        return self.mapping.setdefault(o, o_new)

    @process.register
    def _(self, o: ufl.classes.Coefficient) -> ufl.classes.Expr:
        """Apply to coefficient."""
        o_new = Coefficient(strip_function_space(o.ufl_function_space()), o.count())
        return self.mapping.setdefault(o, o_new)

    @process.register
    def _(self, o: ufl.classes.Constant) -> ufl.classes.Expr:
        """Apply to constant."""
        o_new = Constant(strip_domain(o.ufl_domain()), o.ufl_shape, o.count())
        return self.mapping.setdefault(o, o_new)


@overload
def strip_terminal_data(o: Form) -> tuple[Form, _TerminalData]: ...


@overload
def strip_terminal_data(o: Integral) -> tuple[Integral, _TerminalData]: ...


def strip_terminal_data(o: Form | Integral) -> tuple[Form | Integral, _TerminalData]:
    """Return a new form where all terminals have been replaced by UFL-only equivalents.

    This function is useful for forms containing augmented UFL objects that
    hold references to large data structures. These objects are be extracted
    into the mapping allowing the form to be cached without leaking memory.

    Args:
        o: The object to be stripped. This must either be a Form or Integral

    Returns:
        A 2-tuple containing an equivalent UFL-only object and a mapping
        allowing the original form to be reconstructed using replace_terminal_data

    """
    # We need to keep track of two maps because integrals store references to the
    # domain and ``replace`` expects only a mapping containing ``Expr`` objects.
    expr_map: dict[ufl.classes.Expr, ufl.classes.Expr]
    domain_map: dict[AbstractDomain, AbstractDomain]
    if isinstance(o, Form):
        integrals = []
        expr_map = {}
        domain_map = {}
        for integral in o.integrals():
            itg, (emap, dmap) = strip_terminal_data(integral)
            integrals.append(itg)
            expr_map.update(emap)
            domain_map.update(dmap)
        return Form(integrals), (expr_map, domain_map)
    elif isinstance(o, Integral):
        handler = TerminalStripper()
        integrand = handler(o.integrand())
        domain = strip_domain(o.ufl_domain())
        # invert the mapping so it can be passed straight into replace_terminal_data
        expr_map = {v: k for k, v in handler.mapping.items()}
        domain_map = {domain: o.ufl_domain()}
        return o.reconstruct(integrand, domain=domain), (expr_map, domain_map)
    else:
        raise ValueError("Only Form or Integral inputs expected")


@overload
def replace_terminal_data(
    o: Form,
    mapping: tuple[
        Mapping[ufl.classes.Expr, ufl.classes.Expr], Mapping[AbstractDomain, AbstractDomain]
    ],
) -> Form: ...


@overload
def replace_terminal_data(
    o: Integral,
    mapping: tuple[
        Mapping[ufl.classes.Expr, ufl.classes.Expr], Mapping[AbstractDomain, AbstractDomain]
    ],
) -> Integral: ...


def replace_terminal_data(
    o: Form | Integral,
    mapping: tuple[
        Mapping[ufl.classes.Expr, ufl.classes.Expr], Mapping[AbstractDomain, AbstractDomain]
    ],
) -> Form | Integral:
    """Return a new form where the terminals have been replaced using the provided mapping.

    Args:
        o:
            The object to have its terminals replaced. This must either be a Form or Integral.
        mapping:
            A mapping suitable for reconstructing the form such as the one returned by
            strip_terminal_data.

    Returns:
        The new form.
    """
    if isinstance(o, Form):
        return Form([replace_terminal_data(itg, mapping) for itg in o.integrals()])
    elif isinstance(o, Integral):
        expr_map, domain_map = mapping
        integrand = replace(o.integrand(), expr_map)
        return o.reconstruct(integrand, domain=domain_map[o.ufl_domain()])
    else:
        raise ValueError("Only Form or Integral inputs expected")


@overload
def strip_function_space(function_space: BaseFunctionSpace) -> FunctionSpace: ...


@overload
def strip_function_space(
    function_space: AbstractFunctionSpace,
) -> FunctionSpace | TensorProductFunctionSpace | MixedFunctionSpace: ...


def strip_function_space(
    function_space: AbstractFunctionSpace,
) -> FunctionSpace | TensorProductFunctionSpace | MixedFunctionSpace:
    """Return a new function space with all non-UFL information removed."""
    if isinstance(function_space, FunctionSpace):
        return FunctionSpace(
            strip_domain(function_space.ufl_domain()), function_space.ufl_element()
        )
    elif isinstance(function_space, TensorProductFunctionSpace):
        subspaces = [strip_function_space(sub) for sub in function_space.ufl_sub_spaces()]
        return TensorProductFunctionSpace(*subspaces)
    elif isinstance(function_space, MixedFunctionSpace):
        stripped_subspaces = [strip_function_space(sub) for sub in function_space.ufl_sub_spaces()]
        return MixedFunctionSpace(*stripped_subspaces)
    else:
        raise NotImplementedError(f"{type(function_space)} cannot be stripped")


@overload
def strip_domain(domain: Mesh) -> Mesh: ...


@overload
def strip_domain(domain: MeshView) -> MeshView: ...


@overload
def strip_domain(domain: AbstractDomain | None) -> Mesh | MeshView: ...


def strip_domain(domain: AbstractDomain | None) -> Mesh | MeshView:
    """Return a new domain with all non-UFL information removed."""
    if isinstance(domain, Mesh):
        return Mesh(domain.ufl_coordinate_element(), domain.ufl_id())
    elif isinstance(domain, MeshView):
        return MeshView(
            strip_domain(domain.ufl_mesh()), domain.topological_dimension, domain.ufl_id()
        )
    else:
        raise NotImplementedError(f"{type(domain)} cannot be stripped")
