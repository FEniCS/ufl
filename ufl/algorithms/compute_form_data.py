"""This module provides the compute_form_data function.

Form compilers will typically call compute_form_dataprior to code
generation to preprocess/simplify a raw input form given by a user.
"""
# Copyright (C) 2008-2016 Martin Sandve Alnæs
#
# This file is part of UFL (https://www.fenicsproject.org)
#
# SPDX-License-Identifier:    LGPL-3.0-or-later

from ufl.algorithms.apply_algebra_lowering import apply_algebra_lowering

# These are the main symbolic processing steps:
from ufl.algorithms.apply_derivatives import (
    apply_coordinate_derivatives,
    apply_derivatives,
    apply_spatial_and_variable_derivatives,
)
from ufl.algorithms.apply_function_pullbacks import (
    apply_function_pullbacks,
)
from ufl.algorithms.apply_geometry_lowering import apply_geometry_lowering
from ufl.algorithms.apply_integral_scaling import apply_integral_scaling
from ufl.algorithms.cancel_jacobian_products import cancel_jacobian_products
from ufl.algorithms.comparison_checker import do_comparison_check

# See TODOs at the call sites of these below:
from ufl.algorithms.domain_analysis import (
    build_integral_data,
    group_form_integrals,
    merge_integrals_with_same_integrand,
)
from ufl.algorithms.estimate_degrees import estimate_total_polynomial_degree
from ufl.algorithms.formdata import FormData
from ufl.algorithms.remove_complex_nodes import remove_complex_nodes
from ufl.algorithms.remove_component_tensors import remove_component_tensors
from ufl.classes import Form, Jacobian, JacobianDeterminant, JacobianInverse
from ufl.coefficient import Coefficient


def attach_estimated_degrees(form):
    """Attach estimated polynomial degree to a form's integrals.

    Args:
        form: The Form` to inspect.

    Returns:
        A new Form with estimate degrees attached.
    """
    integrals = form.integrals()

    new_integrals = []
    for integral in integrals:
        md = {}
        md.update(integral.metadata())
        degree = estimate_total_polynomial_degree(integral.integrand())
        md["estimated_polynomial_degree"] = degree
        new_integrals.append(integral.reconstruct(metadata=md))
    return Form(new_integrals)


def preprocess_form(form, complex_mode):
    """Preprocess a form.

    Coefficient and coordinate derivatives are left in the form, so that the degree of
    the undifferentiated integrand can still be estimated.
    """
    # Note: Default behaviour here will process form the way that is
    # currently expected by vanilla FFC

    # Check that the form does not try to compare complex quantities:
    # if the quantites being compared are 'provably' real, wrap them
    # with Real, otherwise throw an error.
    if complex_mode:
        form = do_comparison_check(form)

    # Lower abstractions for tensor-algebra types into index notation,
    # reducing the number of operators later algorithms and form
    # compilers need to handle
    form = apply_algebra_lowering(form)

    # After lowering to index notation, remove any complex nodes that
    # have been introduced but are not wanted when working in real mode,
    # allowing for purely real forms to be written
    if not complex_mode:
        form = remove_complex_nodes(form)

    # Spatial and variable derivatives are part of the integrand that the
    # user wrote, and a form and its coefficient derivative share them.
    form = apply_spatial_and_variable_derivatives(form)

    return form


def lower_geometry(expression, preserve_types=(), do_cancel_jacobian_products=False):
    """Lower geometric quantities, and expand the derivatives that this produces.

    Args:
        expression: The Form or Expr to lower.
        preserve_types: Geometric quantities to preserve.
        do_cancel_jacobian_products: Cancel contractions of the Jacobian
            with its inverse before the inverse is expanded.

    Returns:
        The lowered expression.
    """
    # Keep the Jacobian, its inverse, and its determinant as opaque
    # terminals while derivatives are expanded, so that contractions
    # of the Jacobian with its inverse can be cancelled out before the
    # inverse is expanded into individual matrix entries.
    opaque_types = set(preserve_types)
    if do_cancel_jacobian_products:
        opaque_types |= {Jacobian, JacobianInverse, JacobianDeterminant}

    # Derivatives introduce new inverse Jacobians, which need a second pass
    for _ in range(2):
        expression = apply_geometry_lowering(expression, opaque_types)
        expression = apply_derivatives(expression)

    if do_cancel_jacobian_products:
        # Component tensors hide the contractions
        expression = remove_component_tensors(expression)
        expression = cancel_jacobian_products(expression)
        # Lower the Jacobian quantities that were preserved above
        expression = apply_geometry_lowering(expression, set(preserve_types))
        expression = apply_derivatives(expression)
    return expression


def compute_form_data(
    form: Form,
    do_apply_function_pullbacks: bool = False,
    do_apply_integral_scaling: bool = False,
    do_apply_geometry_lowering: bool = False,
    preserve_geometry_types: tuple[type, ...] = (),
    do_cancel_jacobian_products: bool = False,
    do_apply_default_restrictions: bool = True,
    do_apply_restrictions: bool = True,
    do_estimate_degrees: bool = True,
    do_append_everywhere_integrals: bool = True,
    do_replace_functions: bool = False,
    coefficients_to_split: tuple[Coefficient, ...] | None = None,
    complex_mode: bool = False,
    do_remove_component_tensors: bool = False,
) -> FormData:
    """Compute form data.

    Args:
        form: The form to compute form data for.
        do_apply_function_pullbacks: Apply pull-back to reference cell
            for coefficients, including Piola and symmetry transforms
            if required.
        do_apply_integral_scaling: Apply scaling of moving the integral
            from physical to reference frame.
        do_apply_geometry_lowering: Lower the representation of geometrical
            quantities to a smaller subset of quantities
        preserve_geometry_types: Set of quantities not to lower, and keep
            at its present stage for the form-compiler.
        do_cancel_jacobian_products: Delay the expansion of the Jacobian
            inverse into individual matrix entries, and cancel out index
            contractions of the Jacobian with its inverse.  This
            simplifies the expressions that Piola-mapped elements
            generate, before lowering the surviving Jacobian quantities
            as usual.
        do_apply_default_restrictions: Apply default restrictions, defined in
            {py:mod}`ufl.algorithms.apply_restrictions` to integrals if no
            restriction has been set.
        do_apply_restrictions: Apply restrictions towards terminal nodes.
        do_replace_functions: Replace functions with with its cannonically numbered
            function or thos provided in coefficients_to_split.
        coefficients_to_split: Sequence of coefficients to split over a MeshSequence.
        do_estimate_degrees: Estimate polynomial degree of integrands.
        do_append_everywhere_integrals: If True append every `dx` integral to each `dx(i)`
            integral defined in the form.
        do_remove_component_tensors: Remove component-tensor if true.
        complex_mode: If false remove complex nodes from the form.
    """
    # --- Store untouched form for reference.
    # The user of FormData may get original arguments,
    # original coefficients, and form signature from this object.
    # But be aware that the set of original coefficients are not
    # the same as the ones used in the final UFC form.
    # See 'reduced_coefficients' below.
    original_form = form

    # --- Pass form integrands through some symbolic manipulation

    form = preprocess_form(form, complex_mode)

    # --- Group form integrals
    # TODO: Refactor this, it's rather opaque what this does
    # TODO: Is self.original_form.ufl_domains() right here?
    #       It will matter when we start including 'num_domains' in ufc form.
    form = group_form_integrals(
        form,
        original_form.ufl_domains(),
        do_append_everywhere_integrals=do_append_everywhere_integrals,
    )

    # Estimate polynomial degree of integrands now, before applying
    # any pullbacks and geometric lowering.  Otherwise quad degrees
    # blow up horrifically.  Coefficient derivatives are not expanded
    # yet, so that a form and its derivative get the same degree.
    if do_estimate_degrees:
        form = attach_estimated_degrees(form)

    # Apply coefficient derivatives before function pullbacks, because
    # they are more complicated to derive after coefficients are
    # rewritten, and in particular for user-defined coefficient
    # relations it just gets too messy
    form = apply_derivatives(form)

    # Terms that vanish under differentiation can leave the same
    # integrand on several subdomains
    form = merge_integrals_with_same_integrand(form.integrals())

    if do_apply_function_pullbacks:
        # Rewrite coefficients and arguments in terms of their
        # reference cell values with Piola transforms and symmetry
        # transforms injected where needed, and evaluate interpolations
        # on the reference cell of their target element.
        # Decision: Not supporting grad(dolfin.Expression) without a
        #           Domain.  Current dolfin works if Expression has a
        #           cell but this should be changed to a mesh.
        form = apply_function_pullbacks(form)

    # Scale integrals to reference cell frames
    if do_apply_integral_scaling:
        form = apply_integral_scaling(form)

    # Lower abstractions for geometric quantities into a smaller set
    # of quantities, allowing the form compiler to deal with a smaller
    # set of types and treating geometric quantities like any other
    # expressions w.r.t. loop-invariant code motion etc.
    if do_apply_geometry_lowering:
        form = lower_geometry(form, preserve_geometry_types, do_cancel_jacobian_products)
    elif do_apply_function_pullbacks:
        # Pullbacks can rewrite expressions inside derivatives
        form = apply_derivatives(form)

    form = apply_coordinate_derivatives(form)

    # If in real mode, remove any complex nodes introduced during form processing.
    if not complex_mode:
        form = remove_complex_nodes(form)

    # Remove component tensors
    if do_remove_component_tensors:
        form = remove_component_tensors(form)
    integral_data = build_integral_data(form.integrals())
    return FormData(
        original_form,
        integral_data,
        do_apply_default_restrictions=do_apply_default_restrictions,
        do_apply_restrictions=do_apply_restrictions,
        do_replace_functions=do_replace_functions,
        coefficients_to_split=coefficients_to_split,
        complex_mode=complex_mode,
    )
