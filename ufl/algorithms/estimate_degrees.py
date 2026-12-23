"""Algorithms for estimating polynomial degrees of expressions."""

# Copyright (C) 2008-2016 Martin Sandve Alnæs and Anders Logg
#
# This file is part of UFL (https://www.fenicsproject.org)
#
# SPDX-License-Identifier:    LGPL-3.0-or-later
#
# Modified by Anders Logg, 2009-2010
# Modified by Jan Blechta, 2012
# Modified by Pablo Brubeck, Jørgen S. Dokken 2026

import warnings
from functools import singledispatchmethod

import ufl.classes
from ufl.algorithms.analysis import extract_component_element
from ufl.argument import Argument
from ufl.checks import is_cellwise_constant
from ufl.coefficient import Coefficient
from ufl.constantvalue import IntValue
from ufl.core.expr import Expr
from ufl.core.multiindex import FixedIndex
from ufl.corealg.dag_traverser import DAGTraverser
from ufl.domain import extract_domains, extract_unique_domain
from ufl.form import Form
from ufl.integral import Integral
from ufl.utils.indexflattening import flatten_multiindex, shape_to_strides

_Degree = int | tuple[int, ...] | None
"""A polynomial degree, one per direction on tensor product cells, or None without a degree."""


_COEFFICIENT_MODIFIERS = (
    ufl.classes.Indexed,
    ufl.classes.Grad,
    ufl.classes.ReferenceGrad,
    ufl.classes.ReferenceValue,
    ufl.classes.Restricted,
)
"""Operators that select, differentiate or restrict a coefficient and have a degree of their own."""


_DEGREE_ZERO_TYPES = (ufl.classes.Condition, ufl.classes.CellAvg, ufl.classes.FacetAvg)
"""Operators whose operands do not contribute to the degree."""


def _nonpolynomial_part(o: Expr) -> Expr | None:
    """Return the part of ``o`` that is not polynomial in its operands, if any.

    For a division this is the denominator, because the numerator enters linearly.
    """
    if isinstance(o, ufl.classes.Division):
        return o.ufl_operands[1]
    if isinstance(o, ufl.classes.Power):
        exponent = o.ufl_operands[1]
        return None if isinstance(exponent, IntValue) and exponent.value() >= 0 else o
    if isinstance(o, ufl.classes.MathFunction | ufl.classes.BesselFunction | ufl.classes.Atan2):
        return o
    return None


class SumDegreeEstimator(DAGTraverser):
    """Sum degree estimator.

    This algorithm is exact for a few operators and heuristic for many.
    """

    def __init__(self, default_degree, element_replace_map):
        """Initialise."""
        super().__init__()
        self.default_degree = default_degree
        self.element_replace_map = element_replace_map

    # --- Helper functions shared by several rules

    def _reduce_degree(self, v, f):
        """Reduce the estimated degree by one.

        This is used when derivatives are taken. It does not reduce the degree when
        TensorProduct elements or quadrilateral elements are involved.
        """
        # Can have multiple domains e.g. in mixed cell type problems.
        cells = set(d.ufl_cell() for d in extract_domains(v))
        if isinstance(f, int) and all(cell.is_simplex for cell in cells):
            return max(f - 1, 0)
        else:
            return f

    def _add_degrees(self, v, *ops):
        """Apply to _add_degrees."""
        if any(isinstance(o, tuple) for o in ops):
            # we can add a slight hack here to handle things
            # like adding 0 to (3, 3) [by expanding
            # 0 to (0, 0) when making tempops]
            tempops = [foo if isinstance(foo, tuple) else (foo, foo) for foo in ops]
            return tuple(map(sum, zip(*tempops)))
        else:
            return sum(ops)

    def _max_degrees(self, v, *ops):
        """Apply to _max_degrees."""
        if any(isinstance(o, tuple) for o in ops):
            tempops = [foo if isinstance(foo, tuple) else (foo, foo) for foo in ops]
            return tuple(map(max, zip(*tempops)))
        else:
            return max(ops + (0,))

    def integrand_degree(self, integrand: Expr) -> _Degree:
        """Return the degree of an integrand, with room to differentiate it.

        A form and its derivatives use the same quadrature, so the degree estimated here
        must also suffice for the derivatives.

        - Polynomials need nothing extra. The derivative of ``u**k`` is ``k*u**(k-1)*v``,
          where the direction ``v`` replaces a factor ``u``, so the degree is preserved.
        - The derivative of a non-polynomial ``f(u)`` is ``f'(u)*v``, where ``v`` is an
          extra factor. We assume that ``f'(u)`` has the degree of ``f(u)``, and require at
          least the degree of ``f(u)*v``, with ``v`` in the space of ``u``.

        For example, ``exp(u)*dx`` gets the degree of ``exp(u)*v*dx``. With ``u`` of degree
        p this is 2*p + 2. The estimate p + 2 for ``exp(u)`` alone does not integrate the
        product ``v*w`` in the second derivative, and can make the Hessian singular.

        This is a lower bound for the whole integrand, and not an increment for each
        function. Nested functions do not accumulate it, and ``exp(u)*v*dx`` already
        satisfies it.

        The bound also applies to integrands with arguments. The action of a form replaces
        an argument by a coefficient, which must not change the degree.
        """
        degree = self(integrand)
        if isinstance(integrand, ufl.classes.Derivative):
            return degree
        degrees = [degree]
        stack, visited = [integrand], set()
        while stack:
            o = stack.pop()
            if o in visited or isinstance(o, _DEGREE_ZERO_TYPES):
                continue
            visited.add(o)
            stack.extend(o.ufl_operands)
            f = _nonpolynomial_part(o)
            if f is not None:
                degrees.append(self._add_degrees(o, self(f), self._coefficient_degree(f)))
        return self._max_degrees(integrand, *degrees)

    def _coefficient_degree(self, f: Expr) -> _Degree:
        """Return the degree of a test function for the derivative of ``f``.

        This is the largest degree of a coefficient in ``f``. Spatial derivatives count, so
        a function of ``grad(u)`` gets the degree of ``grad(v)``.
        """
        degrees = []
        stack, visited = [f], set()
        while stack:
            o = stack.pop()
            if o in visited:
                continue
            visited.add(o)
            base = o
            while isinstance(base, _COEFFICIENT_MODIFIERS):
                base = base.ufl_operands[0]
            if isinstance(base, Coefficient):
                degrees.append(self(o))
            else:
                stack.extend(o.ufl_operands)
        return self._max_degrees(f, *degrees)

    def _not_handled(self, v, *args):
        """Apply to _not_handled."""
        raise ValueError(f"Missing degree handler for type {type(v).__name__}")

    # --- Default rule for operators without a specific handler

    @singledispatchmethod
    def process(self, o: ufl.classes.Expr) -> _Degree:
        """Process ``o``."""
        return super().process(o)

    @process.register
    @DAGTraverser.postorder
    def _(self, o: ufl.classes.Expr, *ops: _Degree) -> _Degree:
        """Apply to expr.

        For most operators we take the max degree of its operands.
        """
        warnings.warn(f"Missing degree estimation handler for type {type(o).__name__}")
        return self._add_degrees(o, *ops)

    # --- Terminals; these are cutoff rules, i.e. they have no operands to
    # --- process and therefore are not decorated with ``postorder``

    # Constant values and constants are constant.
    @process.register
    def _(self, o: ufl.classes.ConstantValue | ufl.classes.Constant) -> int:
        return 0

    @process.register
    def _(self, o: ufl.classes.GeometricQuantity) -> _Degree:
        """Apply to geometric_quantity.

        Some geometric quantities are cellwise constant. Others are
        nonpolynomial and thus hard to estimate.
        """
        if is_cellwise_constant(o):
            return 0
        else:
            # As a heuristic, just returning domain degree to bump up degree somewhat
            domain = extract_unique_domain(o)
            assert domain is not None
            return domain.ufl_coordinate_element().embedded_superdegree

    @process.register
    def _(self, o: ufl.classes.SpatialCoordinate) -> _Degree:
        """Apply to spatial_coordinate.

        A coordinate provides additional degrees depending on coordinate field of domain.
        """
        domain = extract_unique_domain(o)
        assert domain is not None
        return domain.ufl_coordinate_element().embedded_superdegree

    @process.register
    def _(self, o: ufl.classes.CellCoordinate) -> int:
        """Apply to cell_coordinate.

        A coordinate provides one additional degree.
        """
        return 1

    @process.register
    def _(self, o: Argument) -> _Degree:
        """Apply to argument.

        A form argument provides a degree depending on the element,
        or the default degree if the element has no degree.
        """
        # For a mixed element this is the max degree over all sub-elements;
        # the Indexed rule refines this to the accessed sub-element's own
        # degree when the specific component is known.
        return o.ufl_element().embedded_superdegree

    @process.register
    def _(self, o: Coefficient) -> _Degree:
        """Apply to coefficient.

        A form argument provides a degree depending on the element,
        or the default degree if the element has no degree.
        """
        e = o.ufl_element()
        e = self.element_replace_map.get(e, e)
        # See the comment in the Argument rule above.
        d = e.embedded_superdegree
        if d is None:
            d = self.default_degree
        return d

    # Utility types with no degree concept
    @process.register
    def _(self, o: ufl.classes.MultiIndex | ufl.classes.Label) -> None:
        return None

    # --- Operators

    @process.register
    @DAGTraverser.postorder
    def _(self, o: ufl.classes.Interpolate, *ops: _Degree) -> _Degree:
        """Apply to interpolate.

        An interpolated field has the polynomial degree of its target element.
        """
        e = o.target_space.ufl_element()
        e = self.element_replace_map.get(e, e)
        d = e.embedded_superdegree
        if d is None:
            d = self.default_degree
        return d

    # Fall-through types: the degree of the single operand is unchanged.
    @process.register
    @DAGTraverser.postorder
    def _(
        self,
        o: ufl.classes.ReferenceValue
        | ufl.classes.Transposed
        | ufl.classes.PositiveRestricted
        | ufl.classes.NegativeRestricted
        | ufl.classes.Conj
        | ufl.classes.Real
        | ufl.classes.Imag,
        a: _Degree,
    ) -> _Degree:
        return a

    # Indexing and similar types: the degree of the first operand is
    # unchanged, the index carries no degree.
    @process.register
    @DAGTraverser.postorder
    def _(
        self,
        o: ufl.classes.Variable | ufl.classes.IndexSum | ufl.classes.ComponentTensor,
        a: _Degree,
        ii: _Degree,
    ) -> _Degree:
        return a

    @process.register
    @DAGTraverser.postorder
    def _(self, o: ufl.classes.Indexed, A: _Degree, ii: _Degree) -> _Degree:
        """Apply to indexed.

        A fixed-index component of a mixed-element Argument or
        Coefficient may belong to a lower-degree sub-element than the
        whole mixed element, so look up that sub-element's own degree
        instead of falling back to A, the whole element's degree.
        """
        op = o.ufl_operands[0]
        multiindex = o.ufl_operands[1]
        if isinstance(op, (Argument, Coefficient)) and all(
            isinstance(idx, FixedIndex) for idx in multiindex
        ):
            element = op.ufl_element()
            if isinstance(op, Coefficient):
                element = self.element_replace_map.get(element, element)
            if element.num_sub_elements > 0 and len(multiindex) == len(op.ufl_shape):
                component = flatten_multiindex(
                    [int(idx) for idx in multiindex], shape_to_strides(op.ufl_shape)
                )
                domain = extract_unique_domain(op, expand_mesh_sequence=False)
                sub_element = extract_component_element(element, domain, component)
                if sub_element is not element:
                    d = sub_element.embedded_superdegree
                    return self.default_degree if d is None else d
        return A

    # A sum takes the max degree of its operands, and so does a list tensor:
    @process.register
    @DAGTraverser.postorder
    def _(self, o: ufl.classes.Sum | ufl.classes.ListTensor, *ops: _Degree) -> _Degree:
        return self._max_degrees(o, *ops)

    # A product accumulates the degrees of its operands:
    @process.register
    @DAGTraverser.postorder
    def _(
        self,
        o: ufl.classes.Product
        # Handling these types although they should not occur... please
        # apply preprocessing before using this algorithm:
        | ufl.classes.Inner
        | ufl.classes.Dot
        | ufl.classes.Outer
        | ufl.classes.Cross,
        *ops: _Degree,
    ) -> _Degree:
        return self._add_degrees(o, *ops)

    # TODO: Need a new algorithm which considers direction of
    # derivatives of form arguments A spatial derivative reduces the
    # degree with one
    @process.register
    @DAGTraverser.postorder
    def _(
        self,
        o: ufl.classes.Grad
        | ufl.classes.ReferenceGrad
        # Handling these types although they should not occur... please
        # apply preprocessing before using this algorithm:
        | ufl.classes.NablaGrad
        | ufl.classes.Div
        | ufl.classes.ReferenceDiv
        | ufl.classes.NablaDiv
        | ufl.classes.Curl
        | ufl.classes.ReferenceCurl,
        f: _Degree,
    ) -> _Degree:
        return self._reduce_degree(o, f)

    # Explicitly not handling these types, please apply preprocessing
    # before using this algorithm. The base types cover the compounds
    # (Trace, Determinant, Cofactor, Inverse, Deviatoric, Skew, Sym) and
    # the derivatives (VariableDerivative and the CompoundDerivative
    # types not handled above).
    @process.register
    @DAGTraverser.postorder
    def _(
        self, o: ufl.classes.CompoundTensorOperator | ufl.classes.Derivative, *ops: _Degree
    ) -> _Degree:
        return self._not_handled(o, *ops)

    @process.register
    @DAGTraverser.postorder
    def _(self, o: ufl.classes.CellAvg | ufl.classes.FacetAvg, a: _Degree) -> int:
        """Apply to cell_avg and facet_avg.

        Cell and facet averages of a function are always cellwise constant.
        """
        return 0

    @process.register
    @DAGTraverser.postorder
    def _(self, o: ufl.classes.Abs, a: _Degree) -> _Degree:
        """Apply to abs.

        This is a heuristic, correct if there is no.
        """
        if a == 0:
            return a
        else:
            return a

    @process.register
    @DAGTraverser.postorder
    def _(self, o: ufl.classes.Division, *ops: _Degree) -> _Degree:
        """Apply to division.

        Using the sum here is a heuristic. Consider e.g. (x+1)/(x-1).
        """
        return self._add_degrees(o, *ops)

    @process.register
    @DAGTraverser.postorder
    def _(self, o: ufl.classes.Power, a: _Degree, b: _Degree) -> _Degree:
        """Apply to power.

        If b is a positive integer: degree(a**b) == degree(a)*b
        otherwise use the heuristic: degree(a**b) == degree(a) + 2.
        """
        _f, g = o.ufl_operands

        if isinstance(g, IntValue):
            gi = g.value()
            if gi >= 0:
                assert a is not None
                if isinstance(a, int):
                    return a * gi
                else:
                    return tuple(foo * gi for foo in a)

        # Something to a non-(positive integer) power, e.g. float,
        # negative integer, Coefficient, etc.
        return self._add_degrees(o, a, 2)

    @process.register
    @DAGTraverser.postorder
    def _(self, o: ufl.classes.Atan2, a: _Degree, b: _Degree) -> _Degree:
        """Apply to atan2.

        Using the heuristic:
        degree(atan2(const,const)) == 0
        degree(atan2(a,b)) == max(degree(a),degree(b))+2
        which can be wildly inaccurate but at least gives a somewhat
        high integration degree.
        """
        if a or b:
            return self._add_degrees(o, self._max_degrees(o, a, b), 2)
        else:
            return self._max_degrees(o, a, b)

    @process.register
    @DAGTraverser.postorder
    def _(self, o: ufl.classes.MathFunction, a: _Degree) -> _Degree:
        """Apply to math_function.

        Using the heuristic:
        degree(sin(const)) == 0
        degree(sin(a)) == degree(a)+2
        which can be wildly inaccurate but at least gives a somewhat
        high integration degree.
        """
        if a:
            return self._add_degrees(o, a, 2)
        else:
            return a

    @process.register
    @DAGTraverser.postorder
    def _(self, o: ufl.classes.BesselFunction, nu: _Degree, x: _Degree) -> _Degree:
        """Apply to bessel_function.

        Using the heuristic
        degree(bessel_*(const)) == 0
        degree(bessel_*(x)) == degree(x)+2
        which can be wildly inaccurate but at least gives a somewhat
        high integration degree.
        """
        if x:
            return self._add_degrees(o, x, 2)
        else:
            return x

    @process.register
    @DAGTraverser.postorder
    def _(self, o: ufl.classes.Condition, *ops: _Degree) -> None:
        return None

    @process.register
    @DAGTraverser.postorder
    def _(self, o: ufl.classes.Conditional, c: _Degree, t: _Degree, f: _Degree) -> _Degree:
        """Apply to conditional.

        Degree of condition does not influence degree of values which conditional takes. So
        heuristicaly taking max of true degree and false degree. This will be exact in cells
        where condition takes single value. For improving accuracy of quadrature near
        condition transition surface quadrature order must be adjusted manually.
        """
        return self._max_degrees(o, t, f)

    @process.register
    @DAGTraverser.postorder
    def _(self, o: ufl.classes.MinValue | ufl.classes.MaxValue, a: _Degree, r: _Degree) -> _Degree:
        """Apply to min_value and max_value.

        Same as conditional.
        """
        return self._max_degrees(o, a, r)

    @process.register
    def _(self, o: ufl.classes.CoefficientDerivative) -> _Degree:
        """Apply to coefficient_derivative.

        A form and its derivative must have the same quadrature, so that the derivative of
        the discrete form is the discretised derivative. The degree of the direction is
        ignored for this reason.
        """
        return self.integrand_degree(o.ufl_operands[0])

    @process.register
    def _(self, o: ufl.classes.CoordinateDerivative) -> _Degree:
        """Apply to coordinate_derivative.

        We use the heuristic that a shape derivative in direction V
        introduces terms V and grad(V) into the integrand. Hence we add the
        degree of the deformation to the estimate.
        """
        integrand, _, direction, _ = o.ufl_operands
        return self._add_degrees(o, self.integrand_degree(integrand), self(direction))

    @process.register
    @DAGTraverser.postorder
    def _(self, o: ufl.classes.ExprList | ufl.classes.ExprMapping, *ops: _Degree) -> _Degree:
        return self._max_degrees(o, *ops)


def estimate_total_polynomial_degree(e, default_degree=1, element_replace_map={}):
    """Estimate total polynomial degree of integrand.

    NB: Although some compound types are supported here,
    some derivatives and compounds must be preprocessed
    prior to degree estimation. In generic code, this algorithm
    should only be applied after preprocessing.

    For coefficients defined on an element with unspecified degree
    (None), the degree is set to the given default degree.
    """
    de = SumDegreeEstimator(default_degree, element_replace_map)
    if isinstance(e, Form):
        if not e.integrals():
            raise ValueError("Form has no integrals.")
        degrees = [de.integrand_degree(it.integrand()) for it in e.integrals()]
    elif isinstance(e, Integral):
        degrees = [de.integrand_degree(e.integrand())]
    else:
        degrees = [de(e)]
    degree = max(degrees) if degrees else default_degree
    return degree
