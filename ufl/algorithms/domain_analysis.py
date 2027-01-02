"""Algorithms for building canonical data structure for integrals over subdomains."""

# Copyright (C) 2009-2016 Anders Logg and Martin Sandve Alnæs
#
# This file is part of UFL (https://www.fenicsproject.org)
#
# SPDX-License-Identifier:    LGPL-3.0-or-later

from __future__ import annotations

import numbers
from collections import defaultdict
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Iterable

    from ufl.classes import Coefficient
    from ufl.core.expr import Expr
    from ufl.domain import AbstractDomain
    from ufl.exprcontainers import ExprList, ExprMapping

import ufl
from ufl.algorithms.coordinate_derivative_helpers import (
    attach_coordinate_derivatives,
    strip_coordinate_derivatives,
)
from ufl.algorithms.renumbering import renumber_indices
from ufl.domain import Mesh, sort_domains
from ufl.form import Form, ZeroBaseForm
from ufl.integral import Integral, SubdomainId, subdomain_id_sort_key
from ufl.protocols import id_or_none
from ufl.sorting import cmp_expr, sorted_expr
from ufl.utils.sorting import canonicalize_metadata, sorted_by_key


class IntegralData:
    """Utility class.

    This class has members (domain, integral_type, subdomain_id,
    integrals, metadata), where metadata is an empty dictionary that may
    be used for associating metadata with each object.
    """

    __slots__ = (
        "domain",
        "domain_integral_type_map",
        "enabled_coefficients",
        "integral_coefficients",
        "integral_type",
        "integrals",
        "metadata",
        "subdomain_id",
    )

    def __init__(
        self,
        domain: Mesh,
        integral_type: str,
        subdomain_id: SubdomainId,
        integrals: list[Integral],
        metadata: dict[str, Any],
        domain_integral_type_map: dict[Mesh, str],
    ):
        """Initialise.

        Args:
            domain: primal domain
            integral_type: integral type on the primal domain
            subdomain_id: subdmain id on the primal domain
            integrals: integrals
            metadata: metadata
            domain_integral_type_map: map from domains to the integral types on those domains.
                First domain must be the primal domain, and the other domains must be sorted.
                Only significant in multi-domain problems

        """
        if 1 != len(set(itg.ufl_domain() for itg in integrals)):
            raise ValueError("Multiple domains mismatch in integral data.")
        if not all(integral_type == itg.integral_type() for itg in integrals):
            raise ValueError("Integral type mismatch in integral data.")
        if not all(subdomain_id == itg.subdomain_id() for itg in integrals):
            raise ValueError("Subdomain id mismatch in integral data.")

        self.domain = domain
        self.integral_type = integral_type
        self.subdomain_id = subdomain_id

        self.integrals = integrals

        # This is populated in preprocess using data not available at
        # this stage:
        self.integral_coefficients: set[Coefficient] | None = None
        self.enabled_coefficients: list[bool] | None = None
        non_primal_domains = tuple(domain_integral_type_map.keys())[1:]
        if sort_domains(non_primal_domains) != non_primal_domains:
            raise ValueError("domain_integral_type_map must have been sorted by domains")
        self.domain_integral_type_map = domain_integral_type_map

        # TODO: I think we can get rid of this with some refactoring
        # in ffc:
        self.metadata = metadata

    def __lt__(self, other: IntegralData) -> bool:
        """Check if self is less than other."""
        # To preserve behaviour of extract_integral_data:
        return (
            self.integral_type,
            subdomain_id_sort_key(self.subdomain_id),
            self.integrals,
            self.metadata,
            tuple(
                (d._ufl_sort_key_(), itype) for d, itype in self.domain_integral_type_map.items()
            ),
        ) < (
            other.integral_type,
            subdomain_id_sort_key(other.subdomain_id),
            other.integrals,
            other.metadata,
            tuple(
                (d._ufl_sort_key_(), itype) for d, itype in other.domain_integral_type_map.items()
            ),
        )

    # Compares attributes without checking the type of ``other``, so it only accepts IntegralData.
    def __eq__(self, other: IntegralData) -> bool:  # type: ignore[override]
        """Check for equality."""
        # Currently only used for tests:
        return (
            self.integral_type == other.integral_type
            and self.subdomain_id == other.subdomain_id
            and self.integrals == other.integrals
            and self.metadata == other.metadata
            and self.domain_integral_type_map == other.domain_integral_type_map
        )

    def __str__(self) -> str:
        """Format as a string."""
        s = f"IntegralData over domain({self.integral_type}, {self.subdomain_id})"
        s += " with integrals:\n"
        s += "\n\n".join(map(str, self.integrals))
        s += "\nand metadata:\n{metadata}"
        return s


class ExprTupleKey:
    """Tuple comparison helper."""

    __slots__ = ("x",)

    def __init__(self, x: tuple[Expr, dict[str, Any]]) -> None:
        """Initialise."""
        self.x = x

    def __lt__(self, other: ExprTupleKey) -> bool:
        """Check if self is less than other."""
        # Comparing expression first
        c = cmp_expr(self.x[0], other.x[0])
        if c < 0:
            return True
        elif c > 0:
            return False
        else:
            # Comparing form compiler data
            mds = canonicalize_metadata(self.x[1])
            mdo = canonicalize_metadata(other.x[1])
            return mds < mdo


def group_integrals_by_domain_and_type(
    integrals: Iterable[Integral], domains: Iterable[AbstractDomain]
) -> defaultdict[
    tuple[AbstractDomain, str], defaultdict[tuple[tuple[Mesh, str], ...], list[Integral]]
]:
    """Group integrals by domain and type.

    Args:
        integrals: list of Integral objects
        domains: list of AbstractDomain objects from the parent Form

    Returns:
        Dictionary mapping (domain, integral_type) to a
        dictionary mapping (extra_domain_integral_type_map, list(Integral)).
    """
    integrals_by_domain_and_type: defaultdict[
        tuple[AbstractDomain, str], defaultdict[tuple[tuple[Mesh, str], ...], list[Integral]]
    ] = defaultdict(lambda: defaultdict(list))
    for itg in integrals:
        if itg.ufl_domain() is None:
            raise ValueError("Integral has no domain.")
        key0 = (itg.ufl_domain(), itg.integral_type())
        key1 = tuple(itg.extra_domain_integral_type_map().items())
        # Append integral to list of integrals with shared key
        integrals_by_domain_and_type[key0][key1].append(itg)

    return integrals_by_domain_and_type


def integral_subdomain_ids(integral: Integral) -> str | tuple[int | numbers.Integral | str, ...]:
    """Return the explicit subdomain ids or a special integration region."""
    did = integral.subdomain_id()
    if isinstance(did, str) and did in ("everywhere", "otherwise"):
        return did
    if isinstance(did, (numbers.Integral, str)):
        return (did,)
    if isinstance(did, tuple) and all(isinstance(d, (numbers.Integral, str)) for d in did):
        return did
    raise ValueError(f"Invalid domain id {did}.")


def rearrange_integrals_by_single_subdomains(
    integrals: list[Integral], do_append_everywhere_integrals: bool
) -> dict[int | numbers.Integral | str, list[Integral]]:
    """Rearrange integrals over multiple subdomains to single subdomain integrals.

    Args:
        integrals:
            List of integrals
        do_append_everywhere_integrals:
            Boolean indicating if integrals defined on the whole domain should just be restricted to
            the set of input subdomain ids.

    Returns:
        The integrals reconstructed with single subdomain_id
    """
    # Split integrals into lists of everywhere and subdomain integrals
    everywhere_integrals = []
    subdomain_integrals = []
    for itg in integrals:
        dids = integral_subdomain_ids(itg)
        if dids == "otherwise":
            raise ValueError("'otherwise' integrals should never occur before preprocessing.")
        elif dids == "everywhere":
            everywhere_integrals.append(itg)
        else:
            subdomain_integrals.append((dids, itg))

    # Fill single_subdomain_integrals with lists of integrals from
    # subdomain_integrals, but split and restricted to single
    # subdomain ids
    single_subdomain_integrals = defaultdict(list)
    for dids, itg in subdomain_integrals:
        # Region or single subdomain id
        for did in dids:
            # Restrict integral to this subdomain!
            single_subdomain_integrals[did].append(itg.reconstruct(subdomain_id=did))

    # Add everywhere integrals to each single subdomain id integral
    # list
    otherwise_integrals = []
    for ev_itg in everywhere_integrals:
        # Restrict everywhere integral to 'otherwise'
        otherwise_integrals.append(ev_itg.reconstruct(subdomain_id="otherwise"))

        # Partition the domain by integer ids only. Named regions can
        # overlap each other and the numbered regions.
        if do_append_everywhere_integrals:
            for subdomain_id in single_subdomain_integrals:
                if isinstance(subdomain_id, numbers.Integral):
                    single_subdomain_integrals[subdomain_id].append(
                        ev_itg.reconstruct(subdomain_id=subdomain_id)
                    )

    if otherwise_integrals:
        single_subdomain_integrals["otherwise"] = otherwise_integrals

    return single_subdomain_integrals


def accumulate_integrands_with_same_metadata(
    integrals: Iterable[Integral],
) -> list[tuple[Expr, dict[str, Any]]]:
    """Accumulate integrands with the same metedata.

    Args:
        integrals: a list of integrals

    Returns:
        A list of the form [(integrand0, metadata0), (integrand1,
        metadata1), ...] where integrand0 < integrand1 by the canonical
        ufl expression ordering criteria.
    """
    # Group integrals by compiler data hash
    by_cdid: dict[int, tuple[Any, dict[str, Any]]] = {}
    for itg in integrals:
        cd = itg.metadata()
        cdid = hash(canonicalize_metadata(cd))
        if cdid not in by_cdid:
            by_cdid[cdid] = ([], cd)
        by_cdid[cdid][0].append(itg)

    # Accumulate integrands separately for each compiler data object
    # id
    for cdid in by_cdid:
        integrals, cd = by_cdid[cdid]
        # Ensure canonical sorting of more than two integrands
        integrands = sorted_expr(itg.integrand() for itg in integrals)
        integrands_sum = sum(integrands[1:], integrands[0])
        by_cdid[cdid] = (integrands_sum, cd)

    # Sort integrands canonically by integrand first then compiler
    # data
    return sorted(by_cdid.values(), key=ExprTupleKey)


def build_integral_data(integrals: tuple[Integral, ...]) -> list[IntegralData]:
    """Build integral data given a list of integrals.

    The integrals you pass in here must have been rearranged and
    gathered (removing the "everywhere" subdomain_id). To do this, you
    should call group_form_integrals.

    Args:
        integrals: A tuple of Integral objects.

    Returns:
        A list of IntegralData objects.
    """
    itgs = defaultdict(list)

    # --- Merge integral data that has the same integrals,
    for integral in integrals:
        integral_type = integral.integral_type()
        ufl_domain = integral.ufl_domain()
        subdomain_ids = integral.subdomain_id()
        extra_domain_integral_type_tuple = tuple(integral.extra_domain_integral_type_map().items())
        # The subdomain ids are a tuple after group_form_integrals. A single name is searched
        # like a tuple, and a single integer fails with a TypeError. Left for the maintainers.
        if "everywhere" in subdomain_ids:  # type: ignore[operator]
            raise ValueError(
                "'everywhere' not a valid subdomain id. "
                "Did you forget to call group_form_integrals?"
            )

        # Group for integral data (One integral data object for all
        # integrals with same domain, itype, (but possibly different metadata).
        itgs[(ufl_domain, integral_type, subdomain_ids, extra_domain_integral_type_tuple)].append(
            integral
        )

    # Build list with canonical ordering, iteration over dicts
    # is not deterministic across python versions
    def keyfunc(
        item: tuple[
            tuple[AbstractDomain, str, SubdomainId, tuple[tuple[Mesh, str], ...]], list[Integral]
        ],
    ) -> tuple[Any, ...]:
        (d, itype, sid, extra_d_itype_tuple), _integrals = item
        return (
            d._ufl_sort_key_(),
            itype,
            subdomain_id_sort_key(sid),
            tuple((d_._ufl_sort_key_(), itype_) for d_, itype_ in extra_d_itype_tuple),
        )

    integral_datas = []
    for (d, itype, sid, extra_d_itype_tuple), _itgs in sorted(itgs.items(), key=keyfunc):
        d_itype_tuple = ((d, itype),) + extra_d_itype_tuple
        # IntegralData is declared for a Mesh, and the integration domain of an Integral
        # as an AbstractDomain. Left for the maintainers to decide which it should be.
        integral_datas.append(
            IntegralData(
                d,  # type: ignore[arg-type]
                itype,
                sid,
                _itgs,
                {},
                dict(d_itype_tuple),  # type: ignore[arg-type]
            )
        )
    return integral_datas


def group_form_integrals(
    form: Form | ZeroBaseForm,
    domains: Iterable[AbstractDomain],
    do_append_everywhere_integrals: bool = True,
) -> Form:
    """Group integrals by domain and type, performing canonical simplification.

    Args:
        form:
            the Form to group the integrals of. A ZeroBaseForm, which has no integrals,
            gives an empty Form.
        domains:
            an iterable of Domains.
        do_append_everywhere_integrals:
            Boolean indicating if integrals defined on the whole domain should just be restricted to
            the set of input subdomain ids.

    Returns:
        A new Form with gathered integrands.
    """
    # Group integrals by domain and type
    integrals_by_domain_and_type = group_integrals_by_domain_and_type(form.integrals(), domains)

    integrals = []
    for domain in domains:
        for integral_type in ufl.measure.integral_types():
            # Get integrals with this domain and type
            ddt_integrals_map = integrals_by_domain_and_type.get((domain, integral_type))
            if ddt_integrals_map is None:
                continue

            for extra_domain_integral_type_tuple, ddt_integrals in ddt_integrals_map.items():
                # Group integrals by subdomain id, after splitting e.g.
                #   f*dx((1,2)) + g*dx((2,3)) -> f*dx(1) + (f+g)*dx(2) + g*dx(3)
                # (note: before this call, 'everywhere' is a valid subdomain_id,
                # and after this call, 'otherwise' is a valid subdomain_id)
                single_subdomain_integrals = rearrange_integrals_by_single_subdomains(
                    ddt_integrals, do_append_everywhere_integrals
                )

                for subdomain_id, ss_integrals in sorted_by_key(single_subdomain_integrals):
                    # strip the coordinate derivatives from all integrals
                    # this yields a list of the form [(coordinate derivative, integral), ...]
                    stripped_integrals_and_coordderivs = strip_coordinate_derivatives(ss_integrals)
                    # Every list of single subdomain integrals has an integral, and only an
                    # empty list is not returned as a list.
                    assert isinstance(stripped_integrals_and_coordderivs, list)

                    # now group the integrals by the coordinate derivative
                    def calc_hash(cd: list[tuple[ExprList, ExprList, ExprMapping]]) -> int:
                        return sum(
                            sum(tuple_elem._ufl_compute_hash_() for tuple_elem in tuple_)
                            for tuple_ in cd
                        )

                    coordderiv_integrals_dict: dict[int, tuple[Any, list[Integral]]] = {}
                    for integral, coordderiv in stripped_integrals_and_coordderivs:
                        coordderivhash = calc_hash(coordderiv)
                        if coordderivhash in coordderiv_integrals_dict:
                            coordderiv_integrals_dict[coordderivhash][1].append(integral)
                        else:
                            coordderiv_integrals_dict[coordderivhash] = (coordderiv, [integral])

                    # cd_integrals_dict is now a dict of the form
                    # { hash: (CoordinateDerivative, [integral, integral, ...]), ... }
                    # we can now put the integrals back together and then afterwards
                    # apply the CoordinateDerivative again

                    for cdhash, samecd_integrals in sorted_by_key(coordderiv_integrals_dict):
                        # Accumulate integrands of integrals that share the
                        # same compiler data
                        integrands_and_cds = accumulate_integrands_with_same_metadata(
                            samecd_integrals[1]
                        )

                        for integrand, metadata in integrands_and_cds:
                            integral = Integral(
                                integrand,
                                integral_type,
                                domain,
                                subdomain_id,
                                metadata,
                                None,
                                extra_domain_integral_type_map=dict(
                                    extra_domain_integral_type_tuple
                                ),
                            )
                            integral = attach_coordinate_derivatives(integral, samecd_integrals[0])
                            integrals.append(integral)

    # Group integrals by common integrand
    # u.dx(0)*dx(1) + u.dx(0)*dx(2) -> u.dx(0)*dx((1,2))
    # to avoid duplicate kernels generated after geometry lowering
    unique_integrals: defaultdict[tuple[Any, ...], tuple[Any, ...]] = defaultdict(tuple)
    metadata_table: defaultdict[tuple[Any, ...], dict[str, Any]] = defaultdict(dict)
    for integral in integrals:
        integral_type = integral.integral_type()
        ufl_domain = integral.ufl_domain()
        metadata = integral.metadata()
        meta_hash = hash(canonicalize_metadata(metadata))
        integral_subdomain_id = integral.subdomain_id()
        subdomain_data = id_or_none(integral.subdomain_data())
        extra_domain_integral_type_tuple = tuple(integral.extra_domain_integral_type_map().items())
        integrand = renumber_indices(integral.integrand())
        key = (
            integral_type,
            ufl_domain,
            meta_hash,
            integrand,
            subdomain_data,
            extra_domain_integral_type_tuple,
        )
        unique_integrals[key] += (integral_subdomain_id,)
        metadata_table[key] = metadata

    grouped_integrals = []
    for integral_data, subdomain_ids in unique_integrals.items():
        (
            integral_type,
            ufl_domain,
            metadata,
            integrand,
            subdomain_data,
            extra_domain_integral_type_tuple,
        ) = integral_data
        integral = Integral(
            integrand,
            integral_type,
            ufl_domain,
            subdomain_ids,
            metadata_table[integral_data],
            subdomain_data,
            extra_domain_integral_type_map=dict(extra_domain_integral_type_tuple),
        )
        grouped_integrals.append(integral)

    return Form(grouped_integrals)


def reconstruct_form_from_integral_data(integral_data: Iterable[IntegralData]) -> Form:
    """Reconstruct a form from integral data."""
    integrals = []
    for ida in integral_data:
        integrals.extend(ida.integrals)
    return Form(integrals)
