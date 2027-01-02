"""The Form class."""
# Copyright (C) 2008-2016 Martin Sandve Alnæs
#
# This file is part of UFL (https://www.fenicsproject.org)
#
# SPDX-License-Identifier:    LGPL-3.0-or-later
#
# Modified by Anders Logg, 2009-2011.
# Modified by Massimiliano Leoni, 2016.
# Modified by Cecile Daversin-Catty, 2018.
# Modified by Nacime Bouziani, 2020.
# Modified by Jørgen S. Dokken 2023.

from __future__ import annotations

import hashlib
import numbers
import typing
import warnings
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from itertools import chain
from typing import Any, TypeVar, overload

import ufl
from ufl.cell import AbstractCell
from ufl.checks import _is_scaling_constant, is_scalar_constant_expression
from ufl.constant import Constant
from ufl.constantvalue import Zero
from ufl.core.expr import Expr, ufl_err_str
from ufl.core.terminal import FormArgument
from ufl.core.ufl_type import UFLType, ufl_type
from ufl.domain import (
    AbstractDomain,
    collect_domains,
    extract_unique_domain,
    join_domains,
    sort_domains,
)
from ufl.equation import Equation
from ufl.geometry import GeometricQuantity
from ufl.integral import Integral, SubdomainId, subdomain_id_sort_key
from ufl.utils.counted import Counted
from ufl.utils.sorting import sorted_by_count

# Export list for ufl.classes
__all_classes__ = ["Form", "BaseForm", "ZeroBaseForm"]

# --- The Form class, representing a complete variational form or functional ---


def _sorted_integrals(integrals: typing.Iterable[Integral]) -> tuple[Integral, ...]:
    """Sort integrals for a stable signature computation.

    Sort integrals by domain id, integral type, subdomain id for a more
    stable signature computation.
    """
    # Group integrals in multilevel dict by keys
    # [domain][integral_type][subdomain_id]
    integrals_dict: dict[
        AbstractDomain,
        dict[str, dict[tuple[typing.Any, ...], dict[SubdomainId, list[Integral]]]],
    ] = defaultdict(lambda: defaultdict(lambda: defaultdict(lambda: defaultdict(list))))
    for integral in integrals:
        d = integral.ufl_domain()
        if d is None:
            raise ValueError(
                "Each integral in a form must have a uniquely defined integration domain."
            )
        it = integral.integral_type()
        si = integral.subdomain_id()
        # Make a sortable key.
        extra_domain_itype_sortable = tuple(
            (d_._ufl_sort_key_(), itype_)
            for d_, itype_ in integral.extra_domain_integral_type_map().items()
        )
        integrals_dict[d][it][extra_domain_itype_sortable][si].append(integral)

    all_integrals = []

    # Order integrals canonically to increase signature stability
    for d in sort_domains(integrals_dict):
        for it in sorted(integrals_dict[d]):  # str is sortable
            for extra_domain_itype_sortable in sorted(integrals_dict[d][it]):
                for si in sorted(
                    integrals_dict[d][it][extra_domain_itype_sortable], key=subdomain_id_sort_key
                ):
                    unsorted_integrals = integrals_dict[d][it][extra_domain_itype_sortable][si]
                    # TODO: At this point we could order integrals by
                    #       metadata and integrand, or even add the
                    #       integrands with the same metadata. This is done
                    #       in accumulate_integrands_with_same_metadata in
                    #       algorithms/domain_analysis.py and would further
                    #       increase the signature stability.
                    all_integrals.extend(unsorted_integrals)
                    # integrals_dict[d][it][extra_domain_itype_sortable][si] = unsorted_integrals

    return tuple(all_integrals)  # integrals_dict


@ufl_type
class BaseForm(UFLType):
    """Description of an object containing arguments."""

    ufl_operands: tuple[Expr | BaseForm, ...]

    # Slots is kept empty to enable multiple inheritance with other
    # classes
    __slots__ = ()

    _arguments: tuple[ufl.argument.BaseArgument, ...] | None
    _coefficients: tuple[ufl.coefficient.BaseCoefficient, ...] | None
    # A list in a Form, which is what extract_terminals_with_domain returns.
    _geometric_quantities: Sequence[GeometricQuantity] | None
    _domains: tuple[AbstractDomain, ...] | None

    def __init__(self) -> None:
        """Initialise."""
        # Internal variables for caching form argument/coefficient data.
        # Subclasses provide the slots, since BaseForm is a mixin without any.
        self._arguments = None  # type: ignore[misc]
        self._coefficients = None  # type: ignore[misc]

    # --- Required methods, which each subclass must implement ---
    def _analyze_form_arguments(self) -> None:
        """Analyze which Argument and Coefficient objects can be found in the form."""
        raise NotImplementedError(
            f"Missing implementation of _analyze_form_arguments in {type(self).__name__}."
        )

    def equals(self, other: object) -> bool:
        """Check whether this base form equals another."""
        raise NotImplementedError(f"Missing implementation of equals in {type(self).__name__}.")

    @property
    def _parent_type(self) -> type[BaseForm] | type[Expr]:
        """The type whose arithmetic this object follows: ``BaseForm``, or an expression type."""
        return BaseForm

    # --- Accessor interface ---
    def arguments(self) -> tuple[ufl.argument.BaseArgument, ...]:
        """Return all ``Argument`` objects found in form."""
        if self._arguments is None:
            self._analyze_form_arguments()
        assert self._arguments is not None
        return self._arguments

    def coefficients(self) -> tuple[ufl.coefficient.BaseCoefficient, ...]:
        """Return all ``Coefficient`` objects found in form."""
        if self._coefficients is None:
            self._analyze_form_arguments()
        assert self._coefficients is not None
        return self._coefficients

    def geometric_quantities(self) -> Sequence[GeometricQuantity]:
        """Return all ``GeometricQuantity`` objects found in form."""
        if self._geometric_quantities is None:
            self._analyze_form_arguments()
        assert self._geometric_quantities is not None
        return self._geometric_quantities

    def ufl_domains(self) -> tuple[AbstractDomain, ...]:
        """Return all domains found in the base form."""
        raise NotImplementedError

    def ufl_domain(self) -> AbstractDomain:
        """Return the single geometric integration domain occuring in the base form.

        Fails if multiple domains are found.
        """
        try:
            (domain,) = set(self.ufl_domains())
        except ValueError:
            raise ValueError(f"{type(self).__name__} must have exactly one domain.")
        # Return the one and only domain
        return domain

    def empty(self) -> bool:
        """Returns whether the BaseForm has no components."""
        return False

    # --- Operator implementations ---

    def __eq__(self, other: object) -> Equation:  # type: ignore[override]
        """Delayed evaluation of the == operator.

        Just 'lhs_form == rhs_form' gives an Equation,
        while 'bool(lhs_form == rhs_form)' delegates
        to lhs_form.equals(rhs_form).
        """
        return Equation(self, other)

    def __radd__(self, other: BaseForm | Zero | float) -> BaseForm:
        """Add."""
        # Ordering of form additions make no difference
        return self.__add__(other)

    def __add__(self, other: BaseForm | Zero | float) -> BaseForm:
        """Add."""
        if isinstance(other, numbers.Number) and other == 0:
            # Allow adding 0 or 0.0 as a no-op, needed for sum([a,b])
            return self
        elif isinstance(other, Zero):
            # Allow adding ufl Zero as a no-op, needed for sum([a,b])
            return self

        elif isinstance(other, ZeroBaseForm):
            # Simplify addition with ZeroBaseForm
            return self

        # For `ZeroBaseForm(...) + B` with B a BaseForm.
        # We could overwrite ZeroBaseForm.__add__ but that implies
        # duplicating cases with `0` and `ufl.Zero`.
        elif isinstance(self, ZeroBaseForm):
            # Simplify addition with ZeroBaseForm
            # A nonzero number is returned as it is, like any other object, although
            # it is not a BaseForm. Left for the maintainers to decide what it should do.
            return other  # type: ignore[return-value]

        elif isinstance(other, BaseForm):
            # Add integrals from both forms
            return FormSum((self, 1), (other, 1))

        else:
            # Let python protocols do their job if we don't handle it
            return NotImplemented

    def __sub__(self, other: BaseForm | Zero | float) -> BaseForm:
        """Subtract other form from this one."""
        return self + (-other)

    def __rsub__(self, other: BaseForm | float) -> BaseForm:
        """Subtract this form from other."""
        return other + (-self)

    def __neg__(self) -> BaseForm:
        """Negate all integrals in form.

        This enables the handy "-form" syntax for e.g. the
        linearized system (J, -F) from a nonlinear form F.
        """
        if isinstance(self, ZeroBaseForm):
            # `-` doesn't change anything for ZeroBaseForm.
            # This also facilitates simplifying FormSum containing ZeroBaseForm objects.
            return self
        return FormSum((self, -1))

    def __rmul__(self, scalar: Expr | complex) -> BaseForm:
        """Multiply all integrals in form with constant scalar value."""
        # This enables the handy "0*form" or "dt*form" syntax
        if is_scalar_constant_expression(scalar):
            return FormSum((self, scalar))
        return NotImplemented

    @overload
    def __mul__(self, coefficient: complex) -> BaseForm: ...

    @overload
    def __mul__(self, coefficient: Expr) -> BaseForm | Expr: ...

    def __mul__(self, coefficient: Expr | complex) -> BaseForm | Expr:
        """Scale this form by a constant.

        A constant is a number or a scalar expression of Constants, and it scales
        the form from either side. Taking the action of a form on a function with
        ``*`` is deprecated: use ``form @ f`` or ``action(form, f)`` instead.
        """
        if _is_scaling_constant(coefficient):
            return self.__rmul__(coefficient)
        if isinstance(coefficient, Expr) and self.arguments():
            if isinstance(coefficient, FormArgument | BaseForm):
                warnings.warn(
                    "Taking the action of a form with `form * f` is deprecated, "
                    "use `form @ f` or `action(form, f)` instead.",
                    DeprecationWarning,
                    stacklevel=2,
                )
            return BaseForm.__matmul__(self, coefficient)
        return NotImplemented

    def __matmul__(self, coefficient: Expr) -> BaseForm | Expr:
        """Take the action of this form on a function."""
        if not isinstance(coefficient, Expr):
            return NotImplemented
        if not isinstance(coefficient, FormArgument | BaseForm):
            raise TypeError(
                "A form can only act on a Coefficient, an Argument or a base form operator, "
                f"not on {ufl_err_str(coefficient)}. "
                "To scale a form by a constant, multiply it from the left."
            )
        from ufl.formoperators import action

        return action(self, coefficient)

    def __truediv__(self, scalar: Expr | complex) -> BaseForm:
        """Scale this form by ``1 / scalar``."""
        if not is_scalar_constant_expression(scalar):
            raise TypeError("A form can only be divided by a scalar constant.")
        return self.__rmul__(1 / scalar)

    def __ne__(self, other: object) -> bool:
        """Immediately evaluate the != operator (as opposed to the == operator)."""
        return not self.equals(other)

    def __call__(self, x: Expr | BaseForm) -> BaseForm | Expr:
        """Take the action of this form on ``x``."""
        from ufl.formoperators import action

        return action(self, x)

    def _ufl_compute_hash_(self) -> int:
        """Compute the hash."""
        # Ensure compatibility with MultiFunction
        # `hash(self)` will call the `__hash__` method of the subclass.
        return hash(self)

    def _ufl_expr_reconstruct_(self, *operands: Any) -> BaseForm:
        """Return a new object of the same type with new operands."""
        return type(self)(*operands)


@ufl_type
class Form(BaseForm):
    """Description of a weak form consisting of a sum of integrals over subdomains."""

    __slots__ = (
        "_arguments",
        "_base_form_operators",
        # --- Dict that external frameworks can place framework-specific
        #     data in to be carried with the form
        #     Never use this internally in ufl!
        "_cache",
        "_coefficient_numbering",
        "_coefficients",
        "_constant_numbering",
        "_constants",
        "_domain_numbering",
        "_geometric_quantities",
        "_hash",
        # --- List of Integral objects (a Form is a sum of these
        # Integrals, everything else is derived)
        "_integrals",
        # --- Internal variables for caching various data
        "_integration_domains",
        "_signature",
        "_subdomain_data",
        "_terminal_numbering",
    )
    _integration_domains: tuple[AbstractDomain, ...] | None
    _domain_numbering: dict[AbstractDomain, int] | None
    _subdomain_data: dict[AbstractDomain, dict[str, list[Any]]] | None
    _coefficient_numbering: dict[ufl.coefficient.Coefficient, int] | None
    _constant_numbering: dict[Constant, int] | None
    # A counted object can be a form in a slot of an operator, such as a Cofunction.
    _terminal_numbering: dict[Counted, int] | None
    _base_form_operators: tuple[ufl.core.base_form_operator.BaseFormOperator, ...] | None
    _hash: int | None
    _signature: str | None
    # A list, which is what extract_constants returns.
    _constants: Sequence[Constant]

    # The integrals of a Form are mapped by map_integrands, not as operands.
    # Thus a Form is a leaf of the DAG of a BaseForm that contains it.
    ufl_operands = ()
    _ufl_is_terminal_ = True

    def __init__(self, integrals: list[Integral]):
        """Initialise."""
        BaseForm.__init__(self)
        # Basic input checking (further compatibilty analysis happens
        # later)
        if not all(isinstance(itg, Integral) for itg in integrals):
            raise ValueError("Expecting list of integrals.")

        # Store integrals sorted canonically to increase signature
        # stability
        self._integrals = _sorted_integrals(integrals)

        # Internal variables for caching domain data
        self._integration_domains = None
        self._domain_numbering = None

        # Internal variables for caching subdomain data
        self._subdomain_data = None

        # Internal variables for caching form argument data
        self._coefficients = None
        self._coefficient_numbering = None
        self._constant_numbering = None
        self._terminal_numbering = None

        # Internal variables for caching base form operator data
        self._base_form_operators = None

        from ufl.algorithms.analysis import extract_constants

        self._constants = extract_constants(self)

        # Internal variables for caching of hash and signature after
        # first request
        self._hash = None
        self._signature = None

        # Never use this internally in ufl!
        self._cache: dict[typing.Any, typing.Any] = {}

    # --- Accessor interface ---

    def integrals(self) -> tuple[Integral, ...]:
        """Return a sequence of all integrals in form."""
        return self._integrals

    def integrals_by_type(self, integral_type: str) -> tuple[Integral, ...]:
        """Return a sequence of all integrals with a particular domain type."""
        return tuple(
            integral for integral in self.integrals() if integral.integral_type() == integral_type
        )

    def integrals_by_domain(self, domain: AbstractDomain) -> tuple[Integral, ...]:
        """Return a sequence of all integrals with a particular integration domain."""
        return tuple(integral for integral in self.integrals() if integral.ufl_domain() == domain)

    def empty(self) -> bool:
        """Returns whether the form has no integrals."""
        return len(self.integrals()) == 0

    def ufl_domains(self) -> tuple[AbstractDomain, ...]:
        """Return the geometric integration domains occuring in the form.

        NB! This does not include domains of coefficients defined on
        other meshes.

        The return type is a tuple even if only a single domain exists.
        """
        if self._integration_domains is None:
            self._analyze_domains()
        assert self._integration_domains is not None
        return self._integration_domains

    def ufl_cell(self) -> AbstractCell:
        """Return the single cell this form is defined on.

        Fails if multiple cells are found.
        """
        return self.ufl_domain().ufl_cell()

    def geometric_dimension(self) -> int:
        """Return the geometric dimension shared by all domains and functions in this form."""
        gdims: tuple[int, ...] = tuple(
            set(domain.geometric_dimension for domain in self.ufl_domains())
        )
        if len(gdims) != 1:
            raise ValueError(
                "Expecting all domains and functions in a form "
                f"to share geometric dimension, got {tuple(sorted(gdims))}"
            )
        return gdims[0]

    def domain_numbering(self) -> dict[AbstractDomain, int]:
        """Return a contiguous numbering of domains in a mapping ``{domain:number}``."""
        if self._domain_numbering is None:
            self._analyze_domains()
        assert self._domain_numbering is not None
        return self._domain_numbering

    def subdomain_data(self) -> dict[AbstractDomain, dict[str, list[Any]]]:
        """Returns a mapping on the form ``{domain:{integral_type: subdomain_data}}``."""
        if self._subdomain_data is None:
            self._analyze_subdomain_data()
        assert self._subdomain_data is not None
        return self._subdomain_data

    def coefficients(self) -> tuple[ufl.coefficient.BaseCoefficient, ...]:
        """Return all ``Coefficient`` objects found in form."""
        if self._coefficients is None:
            self._analyze_form_arguments()
        assert self._coefficients is not None
        return self._coefficients

    def base_form_operators(self) -> tuple[ufl.core.base_form_operator.BaseFormOperator, ...]:
        """Return all ``BaseFormOperator`` objects found in form."""
        if self._base_form_operators is None:
            self._analyze_base_form_operators()
        assert self._base_form_operators is not None
        return self._base_form_operators

    def coefficient_numbering(self) -> dict[ufl.coefficient.Coefficient, int]:
        """Return a contiguous numbering of coefficients in a mapping ``{coefficient:number}``."""
        # cyclic import
        from ufl.coefficient import Coefficient

        if self._coefficient_numbering is None:
            self._coefficient_numbering = {
                expr: num
                for expr, num in self.terminal_numbering().items()
                if isinstance(expr, Coefficient)
            }
        return self._coefficient_numbering

    def constants(self) -> Sequence[Constant]:
        """Get constants."""
        return self._constants

    def constant_numbering(self) -> dict[Constant, int]:
        """Return a contiguous numbering of constants in a mapping ``{constant:number}``."""
        if self._constant_numbering is None:
            self._constant_numbering = {
                expr: num
                for expr, num in self.terminal_numbering().items()
                if isinstance(expr, Constant)
            }
        return self._constant_numbering

    def terminal_numbering(self) -> dict[Counted, int]:
        """Return a contiguous numbering for all counted objects in the form.

        The returned object is mapping from terminal to its number (an integer).

        The numbering is computed per type so :class:`Coefficient`,
        :class:`Constant`, etc will each be numbered from zero.
        """
        # cyclic import
        from ufl.algorithms.analysis import extract_type

        if self._terminal_numbering is None:
            exprs_by_type = defaultdict(set)
            for counted_expr in extract_type(self, Counted):
                exprs_by_type[counted_expr._counted_class].add(counted_expr)

            numbering = {}
            for exprs in exprs_by_type.values():
                for i, expr in enumerate(sorted_by_count(exprs)):
                    numbering[expr] = i
            self._terminal_numbering = numbering
        return self._terminal_numbering

    def signature(self) -> str:
        """Signature for use with jit cache (independent of incidental numbering of indices etc)."""
        if self._signature is None:
            self._compute_signature()
        assert self._signature is not None
        return self._signature

    # --- Operator implementations ---

    def __hash__(self) -> int:
        """Hash."""
        if self._hash is None:
            self._hash = hash(tuple(hash(itg) for itg in self.integrals()))
        return self._hash

    def __ne__(self, other: object) -> bool:
        """Immediate evaluation of the != operator (as opposed to the == operator)."""
        return not self.equals(other)

    def equals(self, other: object) -> bool:
        """Evaluate ``bool(lhs_form == rhs_form)``."""
        if type(other) is not Form:
            return False
        if len(self._integrals) != len(other._integrals):
            return False
        if hash(self) != hash(other):
            return False
        return all(a == b for a, b in zip(self._integrals, other._integrals))

    @overload
    def __radd__(self, other: Form | ZeroBaseForm | Zero | float) -> Form: ...

    @overload
    def __radd__(self, other: BaseForm | Zero | float) -> BaseForm: ...

    def __radd__(self, other: BaseForm | Zero | float) -> BaseForm:
        """Add."""
        # Ordering of form additions make no difference
        return self.__add__(other)

    @overload
    def __add__(self, other: Form | ZeroBaseForm | Zero | float) -> Form: ...

    @overload
    def __add__(self, other: BaseForm | Zero | float) -> BaseForm: ...

    def __add__(self, other: BaseForm | Zero | float) -> BaseForm:
        """Add."""
        if isinstance(other, Form):
            # Add integrals from both forms
            return Form(list(chain(self.integrals(), other.integrals())))

        if isinstance(other, ZeroBaseForm):
            # Simplify addition with ZeroBaseForm
            return self

        elif isinstance(other, BaseForm):
            # Create form sum if form is of other type
            return FormSum((self, 1), (other, 1))

        elif isinstance(other, int | float) and other == 0:
            # Allow adding 0 or 0.0 as a no-op, needed for sum([a,b])
            return self

        elif isinstance(other, Zero) and not (other.ufl_shape or other.ufl_free_indices):
            # Allow adding ufl Zero as a no-op, needed for sum([a,b])
            return self

        else:
            # Let python protocols do their job if we don't handle it
            return NotImplemented

    @overload
    def __sub__(self, other: Form | ZeroBaseForm | Zero | float) -> Form: ...

    @overload
    def __sub__(self, other: BaseForm | Zero | float) -> BaseForm: ...

    def __sub__(self, other: BaseForm | Zero | float) -> BaseForm:
        """Subtract other form from this one."""
        return self + (-other)

    @overload
    def __rsub__(self, other: Form | ZeroBaseForm | float) -> Form: ...

    @overload
    def __rsub__(self, other: BaseForm | float) -> BaseForm: ...

    def __rsub__(self, other: BaseForm | float) -> BaseForm:
        """Subtract this form from other."""
        return other + (-self)

    def __neg__(self) -> Form:
        """Negate all integrals in form.

        This enables the handy "-form" syntax for e.g. the
        linearized system (J, -F) from a nonlinear form F.
        """
        return Form([-itg for itg in self.integrals()])

    def __rmul__(self, scalar: Expr | complex) -> Form:
        """Multiply all integrals in form with constant scalar value."""
        # This enables the handy "0*form" or "dt*form" syntax
        if is_scalar_constant_expression(scalar):
            return Form([scalar * itg for itg in self.integrals()])
        return NotImplemented

    # Unlike BaseForm.__call__, which takes the action on its one argument.
    def __call__(  # type: ignore[override]
        self,
        *args: Expr | BaseForm | complex,
        **kwargs: Mapping[Any, Expr | BaseForm | complex] | None,
    ) -> Form:
        """UFL form operator: Evaluate form by replacing arguments and coefficients.

        Replaces form.arguments() with given positional arguments in
        same number and ordering. Number of positional arguments must
        be 0 or equal to the number of Arguments in the form.

        The optional keyword argument coefficients can be set to a dict
        to replace Coefficients with expressions of matching shapes.

        Example:
          V = FiniteElement("CG", triangle, 1)
          v = TestFunction(V)
          u = TrialFunction(V)
          f = Coefficient(V)
          g = Coefficient(V)
          a = g*inner(grad(u), grad(v))*dx
          M = a(f, f, coefficients={ g: 1 })

        Is equivalent to M == grad(f)**2*dx.
        """
        repdict: dict[Any, Any] = {}

        if args:
            arguments = self.arguments()
            if len(arguments) != len(args):
                raise ValueError(f"Need {len(arguments)} arguments to form(), got {len(args)}.")
            repdict.update(zip(arguments, args))

        coefficients = kwargs.pop("coefficients", None)
        if kwargs:
            raise ValueError(f"Unknown kwargs {list(kwargs)}")

        if coefficients is not None:
            coeffs = self.coefficients()
            for f in coefficients:
                if f in coeffs:
                    repdict[f] = coefficients[f]
                else:
                    warnings.warn(f"Coefficient {ufl_err_str(f)} is not in form.")
        if repdict:
            from ufl.algorithms.replace import replace

            return replace(self, repdict)
        else:
            return self

    # --- String conversion functions, for UI purposes only ---

    def __str__(self) -> str:
        """Compute shorter string representation of form. This can be huge for complicated forms."""
        # Warning used for making sure we don't use this in the general pipeline:
        # warning("Calling str on form is potentially expensive and
        # should be avoided except during debugging.") Not caching this
        # because it can be huge
        s = "\n  +  ".join(map(str, self.integrals()))
        return s or "<empty Form>"

    def __repr__(self) -> str:
        """Compute repr string of form. This can be huge for complicated forms."""
        # Warning used for making sure we don't use this in the general pipeline:
        # warning("Calling repr on form is potentially expensive and
        # should be avoided except during debugging.") Not caching this
        # because it can be huge
        itgs = ", ".join(map(repr, self.integrals()))
        r = "Form([" + itgs + "])"
        return r

    # --- Analysis functions, precomputation and caching of various quantities

    def _analyze_domains(self) -> None:
        """Analyze domains."""
        # Collect integration domains.
        self._integration_domains = sort_domains(
            join_domains([itg.ufl_domain() for itg in self._integrals])
        )
        # Collect domains in extra_domain_integral_type_map.
        domains_in_extra_domain_integral_type_map = join_domains(
            [d for itg in self._integrals for d in itg.extra_domain_integral_type_map()]
        )
        domains_in_extra_domain_integral_type_map -= set(self._integration_domains)
        # Collect domains in integrands.
        domains_in_integrands: set[AbstractDomain] = set()
        for o in chain(
            self.arguments(), self.coefficients(), self.constants(), self.geometric_quantities()
        ):
            # An argument or coefficient is an Expr, or a Coargument or Cofunction, which
            # extract_unique_domain handles as well.
            domain = extract_unique_domain(o, expand_mesh_sequence=False)  # type: ignore[arg-type]
            if domain is not None:
                domains_in_integrands.update(domain.meshes)
        domains_in_integrands -= set(self._integration_domains)
        all_domains = self._integration_domains + sort_domains(
            join_domains(domains_in_extra_domain_integral_type_map | domains_in_integrands)
        )
        # Let problem solving environments access all domains via
        # self._domain_numbering.keys() (wrapped in extract_domains()).
        self._domain_numbering = {d: i for i, d in enumerate(all_domains)}

    def _analyze_subdomain_data(self) -> None:
        """Analyze subdomain data."""
        integration_domains = self.ufl_domains()
        integrals = self.integrals()

        # Make clear data structures to collect subdomain data in
        subdomain_data: dict[AbstractDomain, dict[str, list[Any]]] = {}
        for domain in integration_domains:
            subdomain_data[domain] = {}

        for integral in integrals:
            # Get integral properties
            domain = integral.ufl_domain()
            it = integral.integral_type()
            sd = integral.subdomain_data()

            # Collect subdomain data
            if subdomain_data[domain].get(it) is None:
                subdomain_data[domain][it] = [sd]
            else:
                subdomain_data[domain][it].append(sd)
        self._subdomain_data = subdomain_data

    def _analyze_form_arguments(self) -> None:
        """Analyze which Argument and Coefficient objects can be found in the form."""
        from ufl.algorithms.analysis import extract_terminals_with_domain

        arguments, coefficients, geometric_quantities = extract_terminals_with_domain(self)

        # Define canonical numbering of arguments and coefficients
        self._arguments = tuple(sorted(set(arguments), key=lambda x: x.number()))
        self._coefficients = tuple(sorted(set(coefficients), key=lambda x: x.count()))
        self._geometric_quantities = geometric_quantities  # sorted by (type, domain)

    def _analyze_base_form_operators(self) -> None:
        """Analyze which BaseFormOperator objects can be found in the form."""
        from ufl.algorithms.analysis import extract_base_form_operators

        base_form_ops = extract_base_form_operators(self)
        self._base_form_operators = tuple(sorted(base_form_ops, key=lambda x: x.count()))

    def _compute_renumbering(self) -> dict[Any, int]:
        """Compute renumbering."""
        dn = self.domain_numbering()
        tn = self.terminal_numbering()
        renumbering: dict[Any, int] = {}
        renumbering.update(dn)
        renumbering.update(tn)
        return renumbering

    def _compute_signature(self) -> None:
        """Compute signature."""
        from ufl.algorithms.signature import compute_form_signature

        self._signature = compute_form_signature(self, self._compute_renumbering())


_FormT = TypeVar("_FormT", bound=BaseForm | Expr | complex)


def as_form(form: _FormT) -> _FormT:
    """Convert to form if not a form, otherwise return form."""
    if not isinstance(form, BaseForm) and form != 0:
        raise ValueError(f"Unable to convert object to a UFL form: {ufl_err_str(form)}")
    return form


@ufl_type
class FormSum(BaseForm):
    """Form sum.

    Description of a weighted sum of variational forms and form-like objects
    components is the list of Forms to be summed
    arg_weights is a list of tuples of component index and weight
    """

    __slots__ = (
        "_arguments",
        "_coefficients",
        "_components",
        "_domain_numbering",
        "_domains",
        "_hash",
        "_weights",
        "ufl_operands",
    )
    _components: list[BaseForm]
    _weights: list[Expr | complex]
    _hash: int | None

    def __new__(  # type: ignore[misc]
        cls, *args: tuple[BaseForm, Expr | complex], **kwargs: Any
    ) -> BaseForm:
        """Create a new FormSum."""
        # All the components are `ZeroBaseForm`
        if all(component == 0 for component, _ in args):
            # Assume that the arguments of all the components have
            # consistent with each other  and select the first one to
            # define the arguments of `ZeroBaseForm`.
            # This might not always be true but `ZeroBaseForm`'s
            # arguments are not checked anywhere because we can't
            # reliably always infer them.
            ((arg, _), *_) = args
            arguments = arg.arguments()
            return ZeroBaseForm(arguments)

        # Simplify FormSum((a, 1)) -> a
        if len(args) == 1:
            a, w = args[0]
            if bool(w == 1):
                return a

        return super().__new__(cls)

    def __init__(self, *components: tuple[BaseForm, Expr | complex]) -> None:
        """Initialise."""
        BaseForm.__init__(self)

        # Remove `ZeroBaseForm` components
        filtered_components = [(component, w) for component, w in components if component != 0]

        weights: list[Expr | complex] = []
        full_components: list[BaseForm] = []
        for component, w in filtered_components:
            if isinstance(component, FormSum):
                full_components.extend(component.components())
                weights.extend([w * wc for wc in component.weights()])
            else:
                full_components.append(component)
                weights.append(w)

        self._arguments = None
        self._coefficients = None
        self._domains = None
        self._domain_numbering = None
        self._hash = None
        self._weights = weights
        self._components = full_components
        self._sum_variational_components()
        self.ufl_operands = tuple(self._components)

    def components(self) -> list[BaseForm]:
        """Get components."""
        return self._components

    def weights(self) -> list[Expr | complex]:
        """Get weights."""
        return self._weights

    def _ufl_expr_reconstruct_(self, *operands: Any) -> BaseForm:
        """Return a new FormSum with new components and the same weights."""
        return FormSum(*zip(operands, self._weights))

    def _sum_variational_components(self) -> None:
        """Sum variational components."""
        var_forms: Form | None = None
        other_components: list[BaseForm] = []
        new_weights: list[Expr | complex] = []
        for i, component in enumerate(self._components):
            if isinstance(component, Form):
                if var_forms:
                    var_forms = var_forms + (self._weights[i] * component)
                else:
                    var_forms = self._weights[i] * component
            else:
                other_components.append(component)
                new_weights.append(self._weights[i])
        if var_forms:
            other_components.insert(0, var_forms)
            new_weights.insert(0, 1)
        self._components = other_components
        self._weights = new_weights

    def _analyze_form_arguments(self) -> None:
        """Return all ``Argument`` objects found in form."""
        from ufl.argument import Coargument

        arguments: list[ufl.argument.BaseArgument] = []
        coefficients: list[ufl.coefficient.BaseCoefficient] = []
        for component in self._components:
            arguments.extend(component.arguments())
            coefficients.extend(component.coefficients())

        def argument_key(a: ufl.argument.BaseArgument) -> tuple[int, bool, int | None]:
            """Sort by number, then a Coargument first, then by part, with no part first.

            A Coargument in V* brings an Argument in V with the same number, and it
            sorts first, as in its own arguments.
            """
            part = -1 if a.part() is None else a.part()
            return a.number(), not isinstance(a, Coargument), part

        # Define canonical numbering of arguments and coefficients.
        self._arguments = tuple(sorted(set(arguments), key=argument_key))
        self._coefficients = tuple(sorted(set(coefficients), key=lambda x: x.count()))

    def _analyze_domains(self) -> None:
        """Analyze which domains can be found in FormSum."""
        self._domains = collect_domains(self.components())

    def ufl_domains(self) -> tuple[AbstractDomain, ...]:
        """Return all domains found in the base form."""
        if self._domains is None:
            self._analyze_domains()
        assert self._domains is not None
        return self._domains

    def __hash__(self) -> int:
        """Hash."""
        if self._hash is None:
            self._hash = hash(
                tuple((hash(c), hash(w)) for c, w in zip(self.components(), self.weights()))
            )
        return self._hash

    def equals(self, other: object) -> bool:
        """Evaluate ``bool(lhs_form == rhs_form)``."""
        if type(other) is not FormSum:
            return False
        if self is other:
            return True
        return (
            len(self.components()) == len(other.components())
            and all(a == b for a, b in zip(self.components(), other.components()))
            and all(a == b for a, b in zip(self.weights(), other.weights()))
        )

    def empty(self) -> bool:
        """Returns whether the FormSum has no components."""
        return len(self.components()) == 0

    def __str__(self) -> str:
        """Compute shorter string representation of form. This can be huge for complicated forms."""
        # Warning used for making sure we don't use this in the general pipeline:
        # warning("Calling str on form is potentially expensive and
        # should be avoided except during debugging.")
        # Not caching this because it can be huge
        s = "\n  +  ".join(f"{w}*{c}" for c, w in zip(self.components(), self.weights()))
        return s or "<empty FormSum>"

    def __repr__(self) -> str:
        """Compute repr string of form. This can be huge for complicated forms."""
        # Warning used for making sure we don't use this in the general pipeline:
        # warning("Calling repr on form is potentially expensive and
        # should be avoided except during debugging.")
        # Not caching this because it can be huge
        itgs = ", ".join(f"{w!r}*{c!r}" for c, w in zip(self.components(), self.weights()))
        r = "FormSum([" + itgs + "])"
        return r


@ufl_type
class ZeroBaseForm(BaseForm):
    """Description of a zero base form.

    ZeroBaseForm is idempotent with respect to assembly and is mostly
    used for sake of simplifying base-form expressions.
    """

    # Not an Expr, so this doesn't come from the ufl_type() decorator.
    # ufl_operands are the placeholder Arguments, which are themselves
    # real terminals, so generic traversal (e.g. traverse_unique_terminals)
    # should descend into them rather than stop here.
    _ufl_is_terminal_ = False

    __slots__ = (
        "_arguments",
        # --- Dict that external frameworks can place framework-specific
        #     data in to be carried with the form
        #     Never use this internally in ufl!
        "_cache",
        "_coefficients",
        "_domains",
        "_hash",
        "_signature",
        # Pyadjoint compatibility
        "form",
        "ufl_operands",
    )
    _arguments: tuple[ufl.argument.BaseArgument, ...]
    _hash: int | None
    _signature: str | None

    def __init__(self, arguments: Iterable[ufl.argument.BaseArgument]) -> None:
        """Initialise."""
        BaseForm.__init__(self)
        arguments = tuple(arguments)
        self._arguments = arguments
        # Every argument is an Argument or a Coargument, so an Expr or a BaseForm.
        self.ufl_operands = arguments  # type: ignore[assignment]
        self._hash = None
        self._signature = None
        self._domains = None
        self._cache: dict[typing.Any, typing.Any] = {}
        self.form = None

    def _ufl_expr_reconstruct_(self, *operands: Any) -> BaseForm:
        """Return a new object of the same type with new operands."""
        return type(self)(operands)

    def _analyze_form_arguments(self) -> None:
        """Analyze form arguments."""
        # `self._arguments` is already set in `BaseForm.__init__`
        self._coefficients = ()

    def _analyze_domains(self) -> None:
        """Analyze which domains can be found in ZeroBaseForm."""
        self._domains = collect_domains(self.ufl_operands)

    def ufl_domains(self) -> tuple[AbstractDomain, ...]:
        """Return all domains found in the base form."""
        if self._domains is None:
            self._analyze_domains()
        assert self._domains is not None
        return self._domains

    def empty(self) -> bool:
        """Returns whether the ZeroBaseForm has no components, which is always true."""
        return True

    def integrals(self) -> tuple[Integral, ...]:
        """Return the integrals of the form. A ZeroBaseForm has none."""
        return ()

    def terminal_numbering(self) -> dict[Counted, int]:
        """Return an empty numbering, since a ZeroBaseForm has no terminals to number."""
        return {}

    def constants(self) -> Sequence[Constant]:
        """Return the constants of the form. A ZeroBaseForm has none."""
        return ()

    def signature(self) -> str:
        """Return a signature for use with JIT caches."""
        if self._signature is None:
            renumbering = {domain: i for i, domain in enumerate(self.ufl_domains())}
            data = tuple(
                argument._ufl_signature_data_(renumbering) for argument in self.arguments()
            )
            self._signature = hashlib.sha512(str(data).encode("utf-8")).hexdigest()
        return self._signature

    def __ne__(self, other: object) -> bool:
        """Overwrite BaseForm.__neq__ which relies on `equals`."""
        return not self == other

    def equals(self, other: object) -> bool:
        """Check whether the other object is a ZeroBaseForm with equal arguments, or zero."""
        return self == other

    def __eq__(self, other: object) -> bool:  # type: ignore[override]
        """Check equality."""
        if type(other) is ZeroBaseForm:
            if self is other:
                return True
            return self._arguments == other._arguments
        elif isinstance(other, int | float):
            return other == 0
        else:
            return False

    def __hash__(self) -> int:
        """Hash."""
        if self._hash is None:
            self._hash = hash(("ZeroBaseForm", hash(self._arguments)))
        return self._hash

    def __str__(self) -> str:
        """Format as a string."""
        return "ZeroBaseForm({})".format(", ".join(str(arg) for arg in self._arguments))

    def __repr__(self) -> str:
        """Representation."""
        return "ZeroBaseForm({})".format(", ".join(repr(arg) for arg in self._arguments))
