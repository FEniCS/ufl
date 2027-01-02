"""FormData class easy for collecting of various data about a form."""

# Copyright (C) 2008-2016 Martin Sandve Alnæs
#
# This file is part of UFL (https://www.fenicsproject.org)
#
# SPDX-License-Identifier:    LGPL-3.0-or-later
#
# Modified by Anders Logg, 2008.
# Modified by Jørgen S. Dokken, 2026.

from functools import cached_property
from itertools import chain
from typing import Any

from ufl.algorithms.analysis import (
    extract_base_form_operators,
    extract_coefficients,
    extract_sub_elements,
    unique_tuple,
)
from ufl.algorithms.apply_coefficient_split import CoefficientSplitter, build_coefficient_split
from ufl.algorithms.apply_restrictions import apply_restrictions, default_restriction_map
from ufl.algorithms.check_arities import check_integrand_arity
from ufl.algorithms.domain_analysis import IntegralData, reconstruct_form_from_integral_data
from ufl.algorithms.replace import replace
from ufl.argument import BaseArgument
from ufl.classes import Coefficient, FunctionSpace, GeometricFacetQuantity
from ufl.constantvalue import Zero
from ufl.corealg.traversal import traverse_unique_terminals
from ufl.domain import AbstractDomain, MeshSequence, extract_domains, extract_unique_domain
from ufl.finiteelement import AbstractFiniteElement
from ufl.form import Form
from ufl.utils.formatting import estr, lstr, tstr


def _check_form_arity(
    integral_data: list[IntegralData], arguments: tuple[BaseArgument, ...], complex_mode: bool
) -> None:
    """Check if form arity is valid."""
    for integral in integral_data:
        for itg in integral.integrals:
            check_integrand_arity(itg.integrand(), arguments, complex_mode)


def _compute_max_subdomain_ids(integral_data: list[IntegralData]) -> dict[str, int]:
    """Compute the maximum subdomain ids."""
    max_subdomain_ids: dict[str, int] = {}
    for itg_data in integral_data:
        it = itg_data.integral_type
        for integral in itg_data.integrals:
            # Convert string for default integral to -1
            # The subdomain ids are a tuple after group_form_integrals. A single name is
            # iterated like a tuple, and a single integer fails with a TypeError. Left for
            # the maintainers.
            sids = (
                -1 if isinstance(si, str) else int(si)
                for si in integral.subdomain_id()  # type: ignore[union-attr]
            )
            newmax = max(sids) + 1
            prevmax = max_subdomain_ids.get(it, 0)
            max_subdomain_ids[it] = max(prevmax, newmax)
    return max_subdomain_ids


def _check_elements(form_data: "FormData") -> None:
    """Check elements."""
    for element in chain(form_data.unique_elements, form_data.unique_sub_elements):
        if element.cell is None:
            raise ValueError(f"Found element with undefined cell: {element}")


def _check_facet_geometry(integral_data: list[IntegralData]) -> None:
    """Check facet geometry."""
    for itg_data in integral_data:
        for itg in itg_data.integrals:
            for expr in traverse_unique_terminals(itg.integrand()):
                cls = type(expr)
                if issubclass(cls, GeometricFacetQuantity):
                    domain = extract_unique_domain(expr, expand_mesh_sequence=False)
                    if isinstance(domain, MeshSequence):
                        raise RuntimeError(
                            f"Not expecting a terminal object on a "
                            f"mesh sequence at this stage: found {expr!r}"
                        )
                    # The map is declared with Mesh keys, and the domain of a geometric
                    # quantity as an AbstractDomain.
                    it = itg_data.domain_integral_type_map[domain]  # type: ignore[index]
                    # Facet geometry is only valid in facet integrals.
                    # Allowing interface integrals to pass as well, although
                    # that's not really strict enough.
                    if not ("facet" in it or "interface" in it):
                        # Not a facet integral
                        raise ValueError(f"Integral of type {it} cannot contain a {cls.__name__}.")


def _build_coefficient_replace_map(
    coefficients: list[Coefficient],
) -> tuple[list[Coefficient], dict[Coefficient, Coefficient]]:
    """Create new Coefficient objects with count starting at 0.

    Returns:
        lists of the new objects and mapping from old to new objects
    """
    new_coefficients = []
    replace_map = {}
    for i, f in enumerate(coefficients):
        domain = extract_unique_domain(f, expand_mesh_sequence=False)
        new_f = Coefficient(FunctionSpace(domain, f.ufl_element()), count=i)
        new_coefficients.append(new_f)
        replace_map[f] = new_f

    return new_coefficients, replace_map


class FormData:
    """Class collecting various information extracted from a Form by calling preprocess."""

    _original_form: Form
    _integral_data: list[IntegralData]
    _reduced_coefficients: list[Coefficient]
    _original_coefficient_positions: list[int]
    _function_replace_map: dict[Coefficient, Coefficient]
    _coefficient_elements: tuple[Any, ...]
    _coefficient_split: dict[Coefficient, list[Coefficient]]

    def __init__(
        self,
        original_form: Form,
        integral_data: list[IntegralData],
        do_apply_default_restrictions: bool = True,
        do_apply_restrictions: bool = True,
        do_replace_functions: bool = False,
        coefficients_to_split: tuple[Coefficient, ...] | None = None,
        complex_mode: bool = False,
    ):
        """Create form-data for a form that has been processed.

        Args:
            original_form: The form.
            integral_data: List of integral data objects corresponding to
                the form.
            do_apply_default_restrictions: Apply default restrictions, defined in
                {py:mod}`ufl.algorithms.apply_restrictions` to integrals if no
                restriction has been set.
            do_apply_restrictions: Apply restrictions towards terminal nodes.
            do_replace_functions: Replace functions with with its cannonically numbered
                function or thos provided in coefficients_to_split.
            coefficients_to_split: Sequence of coefficients to split over a MeshSequence
            complex_mode: If form has been processed as complex or not.
        """
        self._original_form = original_form
        self._integral_data = integral_data

        # --- Create replacements for arguments and coefficients

        # Figure out which form coefficients each integral should enable
        for itg_data in self.integral_data:
            itg_coeffs = set()
            # Get all coefficients in integrand
            for itg in itg_data.integrals:
                itg_coeffs.update(extract_coefficients(itg.integrand()))
            # Store with IntegralData object
            # The coefficients of an integrand can include a Cofunction, in an operator
            # such as Interpolate, which the Coefficient types declared in IntegralData
            # and FormData do not allow. Left for the maintainers to decide.
            itg_data.integral_coefficients = itg_coeffs  # type: ignore[assignment]

        # Figure out which coefficients from the original form are
        # actually used in any integral (Differentiation may reduce the
        # set of coefficients w.r.t. the original form)
        reduced_coefficients_set: set[Coefficient] = set()
        for itg_data in self.integral_data:
            assert itg_data.integral_coefficients is not None
            reduced_coefficients_set.update(itg_data.integral_coefficients)
        self._reduced_coefficients = sorted(reduced_coefficients_set, key=lambda c: c.count())
        self._original_coefficient_positions = [
            i
            for i, c in enumerate(self.original_form.coefficients())
            if c in self.reduced_coefficients
        ]

        # Store back into integral data which form coefficients are used
        # by each integral
        for itg_data in self.integral_data:
            assert itg_data.integral_coefficients is not None
            itg_data.enabled_coefficients = [
                bool(coeff in itg_data.integral_coefficients) for coeff in self.reduced_coefficients
            ]

        # Map the coefficients in the form to copies with canonical numbering
        renumbered_coefficients, function_replace_map = _build_coefficient_replace_map(
            self.reduced_coefficients
        )
        self._function_replace_map = function_replace_map

        self._coefficient_elements = tuple(f.ufl_element() for f in renumbered_coefficients)

        # --- Apply replace(integrand, self.function_replace_map)
        if do_replace_functions:
            for itg_data in self.integral_data:
                new_integrals = []
                for integral in itg_data.integrals:
                    integrand = replace(integral.integrand(), self.function_replace_map)
                    new_integrals.append(integral.reconstruct(integrand=integrand))
                itg_data.integrals = new_integrals

        # --- Split mixed coefficients with their components
        if coefficients_to_split is None:
            self._coefficient_split = {}
        else:
            if not do_replace_functions:
                raise ValueError("Must call with do_replace_functions=True")
            for itg_data in self.integral_data:
                new_integrals = []
                for integral in itg_data.integrals:
                    # Propagate restrictions as required by CoefficientSplitter.
                    # Can not yet apply default restrictions at this point
                    # as restrictions can only be applied to the components.
                    new_integral = apply_restrictions(integral)
                    new_integrals.append(new_integral)
                itg_data.integrals = new_integrals
            # Split coefficients that are contained in ``coefficients_to_split``
            # into components, and store a dict in ``self`` that maps
            # each coefficient to its components.
            self._coefficient_split = build_coefficient_split(
                self.function_replace_map[o]
                for o in self.reduced_coefficients
                if o in coefficients_to_split
            )
            coeff_splitter = CoefficientSplitter(self.coefficient_split)
            for itg_data in self.integral_data:
                new_integrals = []
                for integral in itg_data.integrals:
                    integrand = coeff_splitter(integral.integrand())
                    # Potentially need to call `remove_component_tensors()` here, but
                    # early-simplifications of Indexed objects seem sufficient.
                    if not isinstance(integrand, Zero):
                        new_integrals.append(integral.reconstruct(integrand=integrand))
                itg_data.integrals = new_integrals

        # Propagate restrictions to terminals
        if do_apply_restrictions:
            for itg_data in self.integral_data:
                # Need the following if block in case not all participating domains
                # have been included in the Measure (backwards compat).
                if all(
                    not integral_type.startswith("interior_facet")
                    for _, integral_type in itg_data.domain_integral_type_map.items()
                ):
                    continue
                default_restrictions: dict[AbstractDomain, str | None] | None
                if do_apply_default_restrictions:
                    default_restrictions = {
                        domain: default_restriction_map[integral_type]
                        for domain, integral_type in itg_data.domain_integral_type_map.items()
                    }
                    # Undeclared domains inherit the main integral's restriction.
                    implicit_restriction = default_restriction_map[itg_data.integral_type]
                    for integral in itg_data.integrals:
                        domains = set(extract_domains(integral))
                        # Integrand traversal misses domains in operator argument slots.
                        for operator in extract_base_form_operators(integral.integrand()):
                            domains.update(operator.ufl_domains())
                        for domain in domains:
                            default_restrictions.setdefault(domain, implicit_restriction)
                else:
                    default_restrictions = None
                new_integrals = []
                for integral in itg_data.integrals:
                    new_integral = apply_restrictions(
                        integral,
                        default_restrictions=default_restrictions,
                    )
                    new_integrals.append(new_integral)
                itg_data.integrals = new_integrals

        _check_elements(self)
        _check_facet_geometry(self.integral_data)
        _check_form_arity(self.integral_data, self.original_form.arguments(), complex_mode)

    def __str__(self) -> str:
        """Return formatted summary of form data."""
        types = sorted(self.max_subdomain_ids.keys())
        geometry = (("Geometric dimension", self.geometric_dimension),)
        subdomains = tuple(
            (f"Number of {integral_type} subdomains", self.max_subdomain_ids[integral_type])
            for integral_type in types
        )
        functions = (
            # Arguments
            ("Rank", self.rank),
            ("Arguments", lstr(self.original_form.arguments())),
            # Coefficients
            ("Number of coefficients", self.num_coefficients),
            ("Coefficients", lstr(self.reduced_coefficients)),
            # Elements
            ("Unique elements", estr(self.unique_elements)),
            ("Unique sub elements", estr(self.unique_sub_elements)),
        )
        return tstr(geometry + subdomains + functions)

    @property
    def integral_data(self) -> list[IntegralData]:
        """The integral data of the form."""
        return self._integral_data

    @property
    def reduced_coefficients(self) -> list[Coefficient]:
        """Set of active coeffcient in the form."""
        return self._reduced_coefficients

    @property
    def num_coefficients(self) -> int:
        """Number of active coefficients in the form."""
        return len(self.reduced_coefficients)

    @property
    def rank(self) -> int:
        """Rank of the form."""
        return len(self.original_form.arguments())

    @cached_property
    def geometric_dimension(self) -> int:
        """Geometric dimension of the form."""
        domains = extract_domains(self.original_form())
        gdims = set([domain.geometric_dimension for domain in domains])
        assert len(gdims) == 1
        return gdims.pop()

    @property
    def function_replace_map(self) -> dict[Coefficient, Coefficient]:
        """Map from coefficients in form to those used in IntegralData."""
        return self._function_replace_map

    @cached_property
    def max_subdomain_ids(self) -> dict[str, int]:
        """For each integral type, return the maximum subdomain id."""
        return _compute_max_subdomain_ids(self.integral_data)

    @cached_property
    def argument_elements(self) -> tuple[Any, ...]:
        """The set of elements the arguments in the form."""
        return tuple(f.ufl_element() for f in self.original_form.arguments())

    @property
    def coefficient_elements(self) -> tuple[Any, ...]:
        """The set of elements used for coefficients in the form."""
        return self._coefficient_elements

    @cached_property
    def coordinate_elements(self) -> tuple[AbstractFiniteElement, ...]:
        """The set of coordinate elements in the form."""
        return tuple(domain.ufl_coordinate_element() for domain in self.original_form.ufl_domains())

    @cached_property
    def unique_elements(self) -> tuple[AbstractFiniteElement, ...]:
        """Set of unique elements (not expanded for sub elements) in the form."""
        return unique_tuple(
            self.argument_elements + self.coefficient_elements + self.coordinate_elements
        )

    @cached_property
    def unique_sub_elements(self) -> tuple[AbstractFiniteElement, ...]:
        """Set of unique elements (expanded by sub elements) in the form."""
        all_elements = self.argument_elements + self.coefficient_elements + self.coordinate_elements
        all_sub_elements = extract_sub_elements(all_elements)
        return unique_tuple(all_sub_elements)

    @property
    def coefficient_split(self) -> dict[Coefficient, list[Coefficient]]:
        """Map from coefficient to its split counterparts."""
        return self._coefficient_split

    @cached_property
    def preprocessed_form(self) -> Form:
        """This is used in tests and is rather slow."""
        return reconstruct_form_from_integral_data(self.integral_data)

    @property
    def original_form(self) -> Form:
        """The input UFL form."""
        return self._original_form

    @property
    def original_coefficient_positions(self) -> list[int]:
        """Original placement of coefficients in form."""
        return self._original_coefficient_positions
