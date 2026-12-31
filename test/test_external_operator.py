"""Test ExternalOperator object."""

__authors__ = "Nacime Bouziani"
__date__ = "2019-03-26"

import pytest
from utils import FiniteElement, LagrangeElement

from ufl import (
    Action,
    Argument,
    Coargument,
    Coefficient,
    Constant,
    FunctionSpace,
    Identity,
    Mesh,
    TestFunction,
    TrialFunction,
    action,
    adjoint,
    as_matrix,
    as_ufl,
    as_vector,
    conj,
    cos,
    derivative,
    det,
    diff,
    dot,
    ds,
    dx,
    grad,
    inner,
    replace,
    sin,
    tr,
    triangle,
    variable,
    zero,
)
from ufl.algorithms import expand_coefficient_derivatives, expand_derivatives
from ufl.algorithms.analysis import extract_type
from ufl.algorithms.apply_algebra_lowering import apply_algebra_lowering
from ufl.algorithms.apply_derivatives import apply_derivatives
from ufl.algorithms.renumbering import renumber_indices
from ufl.algorithms.restructure_base_form import restructure_base_form
from ufl.argument import BaseArgument
from ufl.coefficient import Cofunction
from ufl.core.external_operator import ExternalOperator
from ufl.core.interpolate import Interpolate
from ufl.differentiation import BaseFormDerivative, BaseFormOperatorDerivative, Derivative
from ufl.domain import extract_unique_domain
from ufl.form import BaseForm, FormSum, ZeroBaseForm
from ufl.pullback import identity_pullback
from ufl.sobolevspace import H1


@pytest.fixture
def domain_2d():
    return Mesh(LagrangeElement(triangle, 1, (2,)))


@pytest.fixture
def V1(domain_2d):
    f1 = FiniteElement("CG", triangle, 1, (), identity_pullback, H1)
    return FunctionSpace(domain_2d, f1)


@pytest.fixture
def V2(domain_2d):
    f1 = FiniteElement("CG", triangle, 2, (), identity_pullback, H1)
    return FunctionSpace(domain_2d, f1)


@pytest.fixture
def V3(domain_2d):
    f1 = FiniteElement("CG", triangle, 3, (), identity_pullback, H1)
    return FunctionSpace(domain_2d, f1)


@pytest.fixture
def V4(domain_2d):
    f1 = FiniteElement("CG", triangle, 4, (), identity_pullback, H1)
    return FunctionSpace(domain_2d, f1)


@pytest.fixture
def V5(domain_2d):
    f1 = FiniteElement("CG", triangle, 5, (), identity_pullback, H1)
    return FunctionSpace(domain_2d, f1)


def test_properties(V1):
    u = Coefficient(V1, count=0)
    r = Coefficient(V1, count=1)

    e = ExternalOperator(u, r, function_space=V1)

    assert e.ufl_function_space() == V1
    assert e.ufl_operands[0] == u
    assert e.ufl_operands[1] == r
    assert e.derivatives == (0, 0)
    assert e.ufl_shape == ()
    assert f"; {V1!r}; " in repr(e)

    e2 = ExternalOperator(u, r, function_space=V1, derivatives=(3, 4))
    assert e2.derivatives == (3, 4)
    assert e2.ufl_shape == ()

    # Test __str__
    s = Coefficient(V1, count=2)
    t = Coefficient(V1, count=3)
    v0 = Coargument(V1.dual(), 0)
    v1 = Argument(V1, 1)

    e = ExternalOperator(u, function_space=V1)
    assert str(e) == "e(w_0; v_0)"

    e = ExternalOperator(u, function_space=V1, derivatives=(1,))
    assert str(e) == "∂e(w_0; v_0)/∂o1"

    e = ExternalOperator(
        u, r, 2 * s, t, function_space=V1, derivatives=(1, 0, 1, 2), argument_slots=(v0, v1)
    )
    assert str(e) == "∂e(w_0, w_1, 2 * w_2, w_3; v_1, v_0)/∂o1∂o3∂o4∂o4"


@pytest.mark.parametrize("input_shape", [(), (2,), (2, 2)])
@pytest.mark.parametrize("output_shape", [(), (2,), (2, 2)])
def test_derivative_shape(domain_2d, input_shape, output_shape):
    W = FunctionSpace(domain_2d, LagrangeElement(triangle, 2, input_shape))
    V = FunctionSpace(domain_2d, LagrangeElement(triangle, 1, output_shape))
    u = Coefficient(W)
    N = ExternalOperator(u, function_space=V)
    vstar = Coargument(V.dual(), 0)
    first, second = Argument(W, 1), Argument(W, 2)

    jacobian = expand_derivatives(derivative(N, u))
    expected = N._ufl_expr_reconstruct_(u, derivatives=(1,), argument_slots=(vstar, first))
    assert jacobian == expected
    assert jacobian.ufl_shape == output_shape
    assert jacobian.arguments() == (vstar, first)

    hessian = expand_derivatives(derivative(jacobian, u))
    expected = N._ufl_expr_reconstruct_(u, derivatives=(2,), argument_slots=(vstar, first, second))
    assert hessian == expected
    assert hessian.ufl_shape == output_shape
    assert hessian.arguments() == (vstar, first, second)


def _replace_external_partials(expression, partials):
    """Substitute known UFL partial derivatives for a single-operand external operator."""
    replacements = {}
    for operator in extract_type(expression, ExternalOperator):
        (operand,) = operator.ufl_operands
        (order,) = operator.derivatives
        value = partials[order](operand)
        for direction in operator.argument_slots()[1:]:
            value = dot(value, direction) if direction.ufl_shape else value * direction
        replacements[operator] = value
    return replace(expression, replacements)


def test_diff_external_operator_wrt_coefficient(V1):
    u = Coefficient(V1)
    energy = ExternalOperator(u, function_space=V1)
    partial = expand_derivatives(diff(energy, u))
    assert partial.ufl_shape == ()
    (operator,) = extract_type(partial, ExternalOperator)
    assert operator.ufl_operands == (u,)
    assert operator.derivatives == (1,)

    # Use the partial derivative of the model energy u**3 / 3.
    assert _replace_external_partials(partial, {1: lambda u: u**2}) == u**2


def test_diff_external_energy_through_deformation_invariant(domain_2d, V1):
    V = FunctionSpace(domain_2d, LagrangeElement(triangle, 2, (2,)))
    u = Coefficient(V)
    v, du = TestFunction(V), TrialFunction(V)
    F = variable(Identity(2) + grad(u))
    invariant = tr(F.T * F) - 2
    volumetric = (det(F) - 1) ** 2 / 2
    energy = ExternalOperator(invariant, function_space=V1)

    stress = expand_derivatives(diff(energy + volumetric, F))
    reference_stress = diff(invariant**2 / 4 + volumetric, F)
    assert stress.ufl_shape == (2, 2)

    residual = expand_derivatives(inner(stress, grad(v)) * dx)
    reference = expand_derivatives(inner(reference_stress, grad(v)) * dx)
    tangent = expand_derivatives(derivative(residual, u, du))
    reference_tangent = expand_derivatives(derivative(reference, u, du))
    assert residual.arguments() == (v,)
    assert tangent.arguments() == (v, du)

    # Evaluate the two integrands at the same deformation and test and trial gradients.
    point = {
        grad(u): as_matrix(((0.2, 0.3), (-0.4, 0.1))),
        grad(v): as_matrix(((0.7, -0.6), (0.5, 0.4))),
        grad(du): as_matrix(((0.6, 0.8), (-0.7, 0.5))),
    }
    partials = {1: lambda s: s / 2, 2: lambda s: as_ufl(0.5)}
    for actual, expected in ((residual, reference), (tangent, reference_tangent)):
        actual = _replace_external_partials(actual, partials)
        (actual_integral,) = replace(actual, point).integrals()
        (expected_integral,) = replace(expected, point).integrals()
        assert float(actual_integral.integrand()) == pytest.approx(
            float(expected_integral.integrand())
        )


def test_diff_external_operator_wrt_vector_variable(domain_2d):
    W = FunctionSpace(domain_2d, LagrangeElement(triangle, 1, (3,)))
    V = FunctionSpace(domain_2d, LagrangeElement(triangle, 1, (2,)))
    u = Coefficient(W)
    z = variable(u)
    N = ExternalOperator(z, function_space=V)

    partial = expand_derivatives(diff(N, z))
    assert partial.ufl_shape == (2, 3)

    # Substitute the Jacobian of N(z) = (z[0] * z[1], z[1]**2 + 2 * z[2]).
    def jacobian(z):
        return as_matrix(((z[1], z[0], 0), (0, 2 * z[1], 2)))

    actual = replace(_replace_external_partials(partial, {1: jacobian}), {u: as_vector((1, 2, 3))})
    for i, row in enumerate(((2, 1, 0), (0, 4, 2))):
        for j, value in enumerate(row):
            assert float(actual[i, j]) == value


def test_diff_external_operator_wrt_independent_variable(domain_2d):
    W = FunctionSpace(domain_2d, LagrangeElement(triangle, 1, (3,)))
    V = FunctionSpace(domain_2d, LagrangeElement(triangle, 1, (2,)))
    u = Coefficient(W)
    z = variable(Coefficient(W))
    N = ExternalOperator(u, function_space=V)

    assert expand_derivatives(diff(N, z)) == zero(2, 3)


def test_equality_compares_all_argument_slots(V1):
    """Operators that differ only in the number of argument slots are not equal."""
    u = Coefficient(V1)
    vstar, uhat = Argument(V1.dual(), 0), Argument(V1, 1)

    def operator(*slots):
        return ExternalOperator(u, function_space=V1, derivatives=(1,), argument_slots=slots)

    assert operator(vstar, uhat) == operator(vstar, uhat)
    assert operator(vstar) != operator(vstar, uhat)
    assert not operator(vstar).equals(operator(vstar, uhat))


def test_dual_slot_must_be_a_base_form(V1):
    u = Coefficient(V1)

    with pytest.raises(ValueError, match="dual slot must be a BaseForm"):
        ExternalOperator(u, function_space=V1, argument_slots=(u,))


def test_unique_domain_of_external_operator(domain_2d, V1):
    source_domain = Mesh(domain_2d.ufl_coordinate_element())
    source = FunctionSpace(source_domain, V1.ufl_element())
    operands = (Coefficient(source), Coefficient(source))
    operator = ExternalOperator(*operands, function_space=V1)
    assert extract_unique_domain(operator) == domain_2d

    contracted = ExternalOperator(
        *operands, function_space=V1, argument_slots=(Cofunction(V1.dual()),)
    )
    assert extract_unique_domain(contracted) == source_domain
    assert contracted.ufl_element() is None


def test_function_space_subclass(V1):
    class LibraryFunctionSpace(FunctionSpace):
        def __eq__(self, other):
            return type(self) is type(other) and super().__eq__(other)

        __hash__ = FunctionSpace.__hash__

    V = LibraryFunctionSpace(V1.ufl_domain(), V1.ufl_element())
    N = ExternalOperator(Coefficient(V1), function_space=V)
    assert N.ufl_function_space().dual() == V.dual()


def test_unique_domain_of_operator_with_several_operands(V1):
    u, w = Coefficient(V1), Coefficient(V1)
    N = ExternalOperator(u, w, function_space=V1)
    assert extract_unique_domain(N) == V1.ufl_domain()

    N = ExternalOperator(1, u * dx, function_space=V1)
    assert extract_unique_domain(N) == V1.ufl_domain()


def test_form(V1, V2):
    u = Coefficient(V1)
    m = Coefficient(V1)
    u_hat = TrialFunction(V1)
    v = TestFunction(V1)

    # F = N * v * dx
    N = ExternalOperator(u, m, function_space=V2)
    F = N * v * dx
    actual = derivative(F, u, u_hat)

    (vstar,) = N.arguments()

    # dF/du[u_hat] = dN/du[u_hat] * v * dx
    dNdu = N._ufl_expr_reconstruct_(u, m, derivatives=(1, 0), argument_slots=(vstar, u_hat))
    assert apply_derivatives(actual) == dNdu * v * dx

    # Restructured: Action(dF/dN, dN/du[u_hat])
    N_hat = Argument(V2, 1)
    assert restructure_base_form(apply_derivatives(actual)) == Action(N_hat * v * dx, dNdu)

    # F = N * u * v * dx
    N = ExternalOperator(u, m, function_space=V1)
    F = N * u * v * dx
    actual = derivative(F, u, u_hat)

    (vstar,) = N.arguments()

    # dF/du[u_hat] = ∂F/∂u[u_hat] + ∂F/∂N[dN/du[u_hat]]
    dNdu = N._ufl_expr_reconstruct_(u, m, derivatives=(1, 0), argument_slots=(vstar, u_hat))
    assert apply_derivatives(actual) == (u_hat * N + dNdu * u) * v * dx

    # Restructured: ∂F/∂u[u_hat] + Action(∂F/∂N, dN/du[u_hat])
    N_hat = Argument(V1, 1)
    expected = u_hat * N * v * dx + Action(N_hat * u * v * dx, dNdu)
    assert restructure_base_form(apply_derivatives(actual)) == expected


def test_form_dual_slot_argument_is_contracted(V1, V2):
    u = Coefficient(V1)
    v = TestFunction(V2)
    dual_slot = inner(u, v) * dx

    operator = ExternalOperator(u, function_space=V2, argument_slots=(dual_slot,))

    assert operator.arguments() == ()

    with pytest.raises(ValueError, match="contracted argument"):
        ExternalOperator(u, function_space=V1, argument_slots=(dual_slot,))

    cofunction = Cofunction(V2.dual())
    with pytest.raises(ValueError, match="contracted argument"):
        ExternalOperator(u, function_space=V1, argument_slots=(cofunction,))


def test_derivative_in_argument_0_keeps_the_contracted_argument(V1, V2, V3, V4):
    u = Coefficient(V4)
    w = Argument(V1, 0)
    free = Argument(V2, 1)
    dual_slot = inner(Argument(V3, 2), free) * dx
    N = ExternalOperator(u, function_space=V3, argument_slots=(dual_slot,))

    derivative_form = expand_derivatives(derivative(N, u, w))

    # The output of N stays in V3, so V3 stays contracted.
    assert derivative_form.argument_slots()[0] == dual_slot
    assert derivative_form.arguments() == (w, free)


@pytest.mark.parametrize(
    "primal_number, free_number, contracted_number, direction_number",
    [(0, 1, 2, 3), (None, 0, 1, 2), (1, 0, 1, 2)],
)
def test_derivative_through_a_form_dual_slot_keeps_the_contracted_argument(
    V1, V2, V3, V4, primal_number, free_number, contracted_number, direction_number
):
    g = Coefficient(V4)
    direction = Argument(V4, direction_number)
    free = Argument(V2, free_number)
    dual_slot = g * inner(Argument(V3, contracted_number), free) * dx
    slots = (dual_slot,)
    expected = {free, direction}
    if primal_number is not None:
        primal = Argument(V1, primal_number)
        slots = (dual_slot, primal)
        expected.add(primal)
    N = ExternalOperator(Coefficient(V1), function_space=V3, argument_slots=slots)

    derivative_form = expand_derivatives(derivative(N, g, direction))

    assert set(derivative_form.arguments()) == expected


def test_derivative_of_contracted_dual_slot(V1, V2):
    u = Coefficient(V1)
    f = Coefficient(V2)
    form = inner(f, TestFunction(V2)) * dx
    cofunction = Cofunction(V2.dual())
    uhat = TestFunction(V1)

    form_operator = ExternalOperator(u, function_space=V2, argument_slots=(form,))
    cofunction_operator = ExternalOperator(u, function_space=V2, argument_slots=(cofunction,))

    assert (
        derivative(form_operator, u, uhat).arguments()
        == derivative(cofunction_operator, u, uhat).arguments()
        == (uhat,)
    )


def test_contracted_derivative_in_integrand(V1, V2):
    u = Coefficient(V1)
    N = ExternalOperator(u, function_space=V2, argument_slots=(Cofunction(V2.dual()),))

    # The derivative of N is a form, which an integrand cannot contain.
    with pytest.raises(ValueError, match="contracted"):
        expand_derivatives(derivative(N**2 * dx, u))


@pytest.mark.parametrize("max_rank", [1, 2])
def test_differentiation_procedure_action(V1, V2, max_rank):
    s = Coefficient(V1)
    u = Coefficient(V2)
    m = Coefficient(V2)

    # External operators
    N1 = ExternalOperator(u, m, function_space=V1)
    N2 = ExternalOperator(cos(s), function_space=V1)

    # Check arguments and argument slots
    assert len(N1.arguments()) == 1
    assert len(N2.arguments()) == 1
    assert N1.arguments() == N1.argument_slots()
    assert N2.arguments() == N2.argument_slots()

    # Check coefficients
    assert N1.coefficients() == (u, m)
    assert N2.coefficients() == (s,)

    # Get v*
    (vstar_N1,) = N1.arguments()
    (vstar_N2,) = N2.arguments()
    assert vstar_N1.ufl_function_space().dual() == V1
    assert vstar_N2.ufl_function_space().dual() == V1

    u_hat = Argument(V1, 1)
    s_hat = Argument(V2, 1)
    w = Coefficient(V1)
    r = Coefficient(V2)

    # Bilinear forms
    a1 = inner(N1, m) * dx
    Ja1 = derivative(a1, u, u_hat)
    Ja1 = expand_derivatives(Ja1)

    a2 = inner(N2, m) * dx
    Ja2 = derivative(a2, s, s_hat)
    Ja2 = expand_derivatives(Ja2)

    # Ja = dF/dN[dN/du(..; v*, u_hat)]
    dN1du = N1._ufl_expr_reconstruct_(u, m, derivatives=(1, 0), argument_slots=(vstar_N1, u_hat))
    assert Ja1 == conj(m) * dN1du * dx
    if max_rank == 1:
        # The Form fills the dual slot of the rank-two operator.
        slots = (conj(m) * TestFunction(V1) * dx, u_hat)
        expected = dN1du._ufl_expr_reconstruct_(u, m, argument_slots=slots)
    else:
        # The operator stays in the integrand, with u_hat keeping its number.
        expected = conj(m) * dN1du * dx
    assert restructure_base_form(Ja1, max_composed_rank=max_rank) == expected
    dN1du_action = Action(dN1du, w)

    dN2du = N2._ufl_expr_reconstruct_(
        cos(s), derivatives=(1,), argument_slots=(vstar_N2, -sin(s) * s_hat)
    )
    assert Ja2 == conj(m) * dN2du * dx
    if max_rank == 1:
        slots = (conj(m) * TestFunction(V1) * dx, -sin(s) * s_hat)
        expected = dN2du._ufl_expr_reconstruct_(cos(s), argument_slots=slots)
    else:
        expected = conj(m) * dN2du * dx
    assert restructure_base_form(Ja2, max_composed_rank=max_rank) == expected
    dN2du_action = Action(dN2du, r)

    # Check shape
    assert dN1du.ufl_shape == ()
    assert dN2du.ufl_shape == ()

    # Get v*s
    vstar_dN1du, _ = dN1du.arguments()
    vstar_dN2du, _ = dN2du.arguments()
    assert vstar_dN1du.ufl_function_space().dual() == V1  # shape: (2,)
    assert vstar_dN2du.ufl_function_space().dual() == V1  # shape: (2,)

    # Check derivatives
    assert dN1du.derivatives == (1, 0)
    assert dN2du.derivatives == (1,)

    # Check arguments
    assert dN1du.arguments() == (vstar_dN1du, u_hat)
    assert dN1du_action.arguments() == (vstar_dN1du,)

    assert dN2du.arguments() == (vstar_dN2du, s_hat)
    assert dN2du_action.arguments() == (vstar_dN2du,)

    # Check argument slots
    assert dN1du.argument_slots() == (vstar_dN1du, u_hat)
    assert dN2du.argument_slots() == (vstar_dN2du, -sin(s) * s_hat)


def test_extractions(domain_2d, V1):
    from ufl.algorithms.analysis import (
        extract_arguments,
        extract_base_form_operators,
        extract_coefficients,
        extract_constants,
        extract_terminals_with_domain,
    )

    u = Coefficient(V1)
    c = Constant(domain_2d)

    e = ExternalOperator(u, c, function_space=V1)
    (vstar_e,) = e.arguments()

    assert extract_coefficients(e) == [u]
    assert extract_arguments(e) == [vstar_e]
    assert extract_terminals_with_domain(e) == ([vstar_e], [u], [])
    assert extract_constants(e) == [c]
    assert extract_base_form_operators(e) == [e]

    F = e * dx

    assert extract_coefficients(F) == [u]
    assert extract_arguments(e) == [vstar_e]
    assert extract_terminals_with_domain(e) == ([vstar_e], [u], [])
    assert extract_constants(F) == [c]
    assert F.base_form_operators() == (e,)

    u_hat = Argument(V1, 1)
    e = ExternalOperator(u, function_space=V1, derivatives=(1,), argument_slots=(vstar_e, u_hat))

    assert extract_coefficients(e) == [u]
    assert extract_arguments(e) == [vstar_e, u_hat]
    assert extract_terminals_with_domain(e) == ([vstar_e, u_hat], [u], [])
    assert extract_base_form_operators(e) == [e]

    F = e * dx

    assert extract_coefficients(F) == [u]
    assert extract_arguments(e) == [vstar_e, u_hat]
    assert extract_terminals_with_domain(e) == ([vstar_e, u_hat], [u], [])
    assert F.base_form_operators() == (e,)

    w = Coefficient(V1)
    e2 = ExternalOperator(w, e, function_space=V1)
    (vstar_e2,) = e2.arguments()

    assert extract_coefficients(e2) == [u, w]
    assert extract_arguments(e2) == [vstar_e2, u_hat]
    assert extract_terminals_with_domain(e2) == ([vstar_e2, u_hat], [u, w], [])
    assert extract_base_form_operators(e2) == [e, e2]

    F = e2 * dx

    assert extract_coefficients(e2) == [u, w]
    assert extract_arguments(e2) == [vstar_e2, u_hat]
    assert extract_terminals_with_domain(e2) == ([vstar_e2, u_hat], [u, w], [])
    assert F.base_form_operators() == (e, e2)


def test_adjoint_action_jacobian(V1, V2, V3):
    u = Coefficient(V1)
    m = Coefficient(V2)

    # N(u, m; v*)
    N = ExternalOperator(u, m, function_space=V3)

    # Arguments for the Gateaux-derivative
    def u_hat(number):
        return Argument(V1, number)  # V1: degree 1 # dFdu.arguments()[-1]

    def m_hat(number):
        return Argument(V2, number)  # V2: degree 2 # dFdm.arguments()[-1]

    # Coefficients for the action
    w = Coefficient(V1)  # for u
    p = Coefficient(V2)  # for m

    v2 = TestFunction(V2)
    v3 = TestFunction(V3)
    form_base_expressions = (N * dx, N * v2 * dx, N * v3 * dx)  # , N)

    for F in form_base_expressions:
        # Get test function
        v_F = F.arguments()
        n_arg = len(v_F)

        # Differentiate
        dFdu = expand_derivatives(derivative(F, u, u_hat(n_arg)))
        dFdm = expand_derivatives(derivative(F, m, m_hat(n_arg)))

        assert dFdu.arguments() == v_F + (u_hat(n_arg),)
        assert dFdm.arguments() == v_F + (m_hat(n_arg),)

        # Action
        action_dFdu = action(dFdu, w)
        action_dFdm = action(dFdm, p)

        assert action_dFdu.arguments() == v_F + ()
        assert action_dFdm.arguments() == v_F + ()

        # If we have 2 arguments
        if len(v_F):
            # Adjoint
            dFdu_adj = adjoint(dFdu)
            dFdm_adj = adjoint(dFdm)

            V = v_F[0].ufl_function_space()
            assert dFdu_adj.arguments() == (TestFunction(V1), TrialFunction(V))
            assert dFdm_adj.arguments() == (TestFunction(V2), TrialFunction(V))

            # Action of the adjoint
            q = Coefficient(V)
            action_dFdu_adj = action(dFdu_adj, q)
            action_dFdm_adj = action(dFdm_adj, q)

            assert action_dFdu_adj.arguments() == (TestFunction(V1),)
            assert action_dFdm_adj.arguments() == (TestFunction(V2),)


def test_multiple_external_operators(V1, V2):
    u = Coefficient(V1)
    m = Coefficient(V1)
    w = Coefficient(V2)

    v = TestFunction(V1)
    v_hat = TrialFunction(V1)
    w_hat = TrialFunction(V2)

    # N1(u, m; v*)
    N1 = ExternalOperator(u, m, function_space=V1)

    # N2(w; v*)
    N2 = ExternalOperator(w, function_space=V2)

    # N3(u; v*)
    N3 = ExternalOperator(u, function_space=V1)

    # N4(N1, u; v*)
    N4 = ExternalOperator(N1, u, function_space=V1)

    # N5(N4(N1, u); v*)
    N5 = ExternalOperator(N4, u, function_space=V1)

    # --- F = < N1(u, m; v*), v > + <N2(w; v*), v> + <N3(u; v*), v> --- #

    F = (inner(N1, v) + inner(N2, v) + inner(N3, v)) * dx

    # Only N1 and N3 depend on u, so dF/du = <dN1/du, v> + <dN3/du, v>.
    dFdu = expand_derivatives(derivative(F, u))
    dN1du = N1._ufl_expr_reconstruct_(
        u, m, derivatives=(1, 0), argument_slots=N1.arguments() + (v_hat,)
    )
    dN3du = N3._ufl_expr_reconstruct_(u, derivatives=(1,), argument_slots=N3.arguments() + (v_hat,))
    assert dFdu == apply_algebra_lowering((inner(dN1du, v) + inner(dN3du, v)) * dx)

    # Restructured: dF/du = Action(dF/dN1, dN1/du) + Action(dF/dN3, dN3/du), where
    # dF/dN[Nhat] = <Nhat, v>, with Nhat numbered after the outer test function v.
    dFdN = apply_algebra_lowering(inner(v_hat, v) * dx)
    expected = Action(dFdN, dN1du) + Action(dFdN, dN3du)
    assert restructure_base_form(dFdu) == expected

    dFdm = expand_derivatives(derivative(F, m))
    dN1dm = N1._ufl_expr_reconstruct_(
        u, m, derivatives=(0, 1), argument_slots=N1.arguments() + (v_hat,)
    )
    assert dFdm == apply_algebra_lowering(inner(dN1dm, v) * dx)

    dFdw = expand_derivatives(derivative(F, w))
    dN2dw = N2._ufl_expr_reconstruct_(w, derivatives=(1,), argument_slots=N2.arguments() + (w_hat,))
    assert dFdw == apply_algebra_lowering(inner(dN2dw, v) * dx)

    # --- F = < N4(N1(u, m), u; v*), v > --- #

    F = inner(N4, v) * dx

    # The chain rule is dN4/du = ∂N4/∂N1[dN1/du] + ∂N4/∂u.
    def dN4dN1(dN1):
        return N4._ufl_expr_reconstruct_(
            N1, u, derivatives=(1, 0), argument_slots=N4.arguments() + (dN1,)
        )

    dN4du_partial = N4._ufl_expr_reconstruct_(
        N1, u, derivatives=(0, 1), argument_slots=N4.arguments() + (v_hat,)
    )
    dN4du = dN4dN1(dN1du) + dN4du_partial

    dFdu = expand_derivatives(derivative(F, u))
    assert dFdu == apply_algebra_lowering(inner(dN4du, v) * dx)

    # N4 has no direct m-dependence.
    dFdm = expand_derivatives(derivative(F, m))
    assert dFdm == apply_algebra_lowering(inner(dN4dN1(dN1dm), v) * dx)

    # --- F = < N1(u, m; v*), v > + <N2(w; v*), v> + <N3(u; v*), v> + <
    # N4(N1(u, m), u; v*), v > --- #

    F = (inner(N1, v) + inner(N2, v) + inner(N3, v) + inner(N4, v)) * dx

    dFdu = expand_derivatives(derivative(F, u))
    expected = (inner(dN1du, v) + inner(dN3du, v) + inner(dN4du, v)) * dx
    assert dFdu == apply_algebra_lowering(expected)

    dFdm = expand_derivatives(derivative(F, m))
    expected = (inner(dN1dm, v) + inner(dN4dN1(dN1dm), v)) * dx
    assert dFdm == apply_algebra_lowering(expected)

    dFdw = expand_derivatives(derivative(F, w))
    assert dFdw == apply_algebra_lowering(inner(dN2dw, v) * dx)

    # --- F = < N5(N4(N1(u, m), u), u; v*), v > + < N1(u, m; v*), v > +
    # < u * N5(N4(N1(u, m), u), u; v*), v >--- #

    F = (inner(N5, v) + inner(N1, v) + inner(u * N5, v)) * dx

    # Here dN5/du = ∂N5/∂N4[dN4/du] + ∂N5/∂u, and dN4/du was expanded above.
    dN5du_via_N4 = N5._ufl_expr_reconstruct_(
        N4, u, derivatives=(1, 0), argument_slots=N5.arguments() + (dN4du,)
    )
    dN5du_partial = N5._ufl_expr_reconstruct_(
        N4, u, derivatives=(0, 1), argument_slots=N5.arguments() + (v_hat,)
    )
    dN5du = dN5du_via_N4 + dN5du_partial

    dFdu = expand_derivatives(derivative(F, u))
    expected = (inner(dN5du, v) + inner(dN1du, v) + inner(v_hat * N5 + u * dN5du, v)) * dx
    assert dFdu == apply_algebra_lowering(expected)

    # dN5/dN4 acts on the sum dN4/du whole.
    dFdu = expand_derivatives(derivative(inner(N5, v) * dx, u))
    assert dFdu == apply_algebra_lowering(inner(dN5du, v) * dx)

    dN5dN4 = N5._ufl_expr_reconstruct_(
        N4, u, derivatives=(1, 0), argument_slots=N5.arguments() + (v_hat,)
    )
    dN4du_sum = Action(dN4dN1(v_hat), dN1du) + dN4du_partial
    expected = Action(dFdN, Action(dN5dN4, dN4du_sum)) + Action(dFdN, dN5du_partial)
    assert restructure_base_form(dFdu) == expected

    # The same dN1/du occurs in dN4/du and in the integrand.
    dFdu = expand_derivatives(derivative((inner(N4, v) + inner(N1, v)) * dx, u))
    expected = (inner(dN4du, v) + inner(dN1du, v)) * dx
    assert dFdu == apply_algebra_lowering(expected)

    # Move dN1/du out once, for both terms.
    expected = Action(dFdN + Action(dFdN, dN4dN1(v_hat)), dN1du) + Action(dFdN, dN4du_partial)
    assert restructure_base_form(dFdu) == expected


def test_adjoint_derivative(V1, V2):
    u = Coefficient(V1)
    w = Coefficient(V2)
    v1 = TestFunction(V1)
    u2 = TrialFunction(V2)
    N = ExternalOperator(w, function_space=V1)
    A = adjoint(Action(N * u2 * v1 * dx, Interpolate(TrialFunction(V2), Coargument(V2.dual(), 0))))
    assert isinstance(A, BaseForm)

    # The adjoint does not depend on u, so its derivative vanishes.
    dA = expand_derivatives(derivative(A, u))
    assert isinstance(dA, ZeroBaseForm)
    assert dA.arguments() == (*A.arguments(), Argument(V1, 2))

    # The adjoint of the 3-form derivative is not defined.
    with pytest.raises(NotImplementedError, match="Cannot differentiate an Adjoint"):
        expand_derivatives(derivative(A, w))


def test_base_form_derivative_lowers_compound_algebra(V1):
    u = Coefficient(V1)
    v = TestFunction(V1)
    N = ExternalOperator(u, function_space=V1)
    F = inner(N, v) * dx

    def dJ(F):
        return expand_derivatives(derivative(Action(F, u), u))

    assert dJ(F) == dJ(apply_algebra_lowering(F))


def test_ZeroDerivative(V1):
    u = Coefficient(V1, count=1)
    N = ExternalOperator(Coefficient(V1, count=0), function_space=V1)
    dN1 = expand_derivatives(derivative(N, u))
    assert isinstance(dN1, ZeroBaseForm)


def test_dual_slot_derivative(V1, V2):
    u = Coefficient(V1)
    u_hat = Argument(V1, 1)
    v = TestFunction(V2)
    vstar = inner(u, v) * dx
    N = ExternalOperator(u, function_space=V2, argument_slots=(vstar,))

    dNdu = ExternalOperator(
        u,
        function_space=V2,
        derivatives=(1,),
        argument_slots=(vstar, u_hat),
    )
    # N is linear in its dual slot, so the product rule gives N(u; Dv*).
    dvstar = inner(u_hat, Argument(V2, 2)) * dx
    N_dvstar = ExternalOperator(u, function_space=V2, argument_slots=(dvstar,))
    expected = dNdu + N_dvstar

    dN = derivative(N, u, u_hat)
    assert isinstance(dN, BaseFormOperatorDerivative)
    assert expand_derivatives(dN) == expected


def test_dual_slot_second_derivative(V1, V2):
    u = Coefficient(V1)
    u1 = Argument(V1, 1)
    u2 = Argument(V1, 2)
    v = TestFunction(V2)
    vstar = inner(u, v) * dx
    N = ExternalOperator(u, function_space=V2, argument_slots=(vstar,))

    def dN(slots, n):
        return ExternalOperator(u, function_space=V2, derivatives=(n,), argument_slots=slots)

    # D^2 N(u; v*(u))[u1, u2] = d2N(u; v*)[u1, u2] + dN(u; Dv*[u2])[u1] + dN(u; Dv*[u1])[u2]
    expected = {
        dN((vstar, u1, u2), 2),
        dN((inner(u2, Argument(V2, 3)) * dx, u1), 1),
        dN((inner(u1, Argument(V2, 2)) * dx, u2), 1),
    }
    d2N = expand_derivatives(derivative(derivative(N, u, u1), u, u2))
    assert set(d2N.components()) == expected
    assert all(c.arguments() == (u1, u2) for c in d2N.components())


def test_chain_rule_skips_underived_integrals(V1):
    u = Coefficient(V1)
    v = TestFunction(V1)
    N = ExternalOperator(u, function_space=V1)
    dJ = derivative(N**2 * dx, u)
    F = u * v * dx

    # F is not differentiated, so it does not contribute to dJ/dN.
    assert expand_derivatives(dJ + F) == expand_derivatives(dJ) + F


def test_action_derivative_wrt_base_form_operator(V1):
    u = Coefficient(V1)
    v = TestFunction(V1)
    N = ExternalOperator(u, function_space=V1)
    A = Action(inner(u, v) * dx, N)

    # N is not a coefficient of A, but A depends on N through the right slot.
    dA = derivative(A, N, v)
    # The Leibniz rule is applied when the derivative is expanded.
    assert isinstance(dA, BaseFormDerivative)
    assert expand_derivatives(dA) == inner(u, v) * dx


def test_derivative_wrt_composed_operator(V1, V2):
    u = Coefficient(V1)
    f = Coefficient(V1)
    v = TestFunction(V1)
    N = ExternalOperator(u, function_space=V1)

    # N(u; F) is F composed with N, and F is linear, so dN(u; F)/dN[v] = F[v].
    F = inner(u, v) * dx
    NF = N._ufl_expr_reconstruct_(u, argument_slots=(F,))
    assert expand_derivatives(derivative(NF, N, v)) == F
    assert expand_derivatives(derivative(NF, N, f)) == inner(u, f) * dx

    # The free argument of a 2-form in the dual slot stays free.
    A = inner(TrialFunction(V1), TestFunction(V2)) * dx
    NA = N._ufl_expr_reconstruct_(u, argument_slots=(A,))
    assert expand_derivatives(derivative(NA, N, f)) == inner(f, TestFunction(V2)) * dx

    # An operator into another space is not N.
    M = Interpolate(u, V2)
    assert expand_derivatives(derivative(NF, M, TestFunction(V2))) == 0


def test_chain_rule_for_each_derivative(V1):
    u = Coefficient(V1)
    w = Coefficient(V1)
    v = TestFunction(V1)
    uhat = TrialFunction(V1)
    N = ExternalOperator(u, function_space=V1)
    M = ExternalOperator(w, function_space=V1)
    dF = derivative(N * v * dx, u, uhat)
    dG = derivative(M * v * ds, w, uhat)

    # Each derivative applies the chain rule through its own base form operators.
    assert expand_derivatives(dF + dG) == expand_derivatives(dF) + expand_derivatives(dG)


def test_operator_nested_in_slots_of_slots(V1):
    u = Coefficient(V1)
    v = TestFunction(V1)
    N1 = ExternalOperator(u, function_space=V1)
    N3 = ExternalOperator(ExternalOperator(N1, function_space=V1), function_space=V1)

    # dN1/du is in the integrand and in the slot of dN2/dN1 in the slot of dN3/dN2.
    dF = expand_derivatives(derivative(N1 * v * dx + N3 * v * dx, u))
    dF1 = expand_derivatives(derivative(N1 * v * dx, u))
    dF3 = expand_derivatives(derivative(N3 * v * dx, u))
    assert dF == dF1 + dF3


def test_chain_rule_only_differentiates_its_derivative(V1):
    u = Coefficient(V1)
    w = Coefficient(V1)
    v = TestFunction(V1)
    uhat = TrialFunction(V1)
    N = ExternalOperator(u, function_space=V1)
    dF = derivative(N * w * v * dx, u, uhat)
    dG = derivative(w**2 * N * v * ds, w, uhat)

    # dG depends on N(u), but it is not differentiated with respect to u.
    assert expand_derivatives(dF + dG) == expand_derivatives(dF) + expand_derivatives(dG)


def test_action_derivative_through_composition(V1):
    u = Coefficient(V1)
    w = Coefficient(V1)
    v = TestFunction(V1)
    uhat = TrialFunction(V1)
    M = ExternalOperator(u, function_space=V1)
    N = ExternalOperator(M, function_space=V1)
    F = w * v * dx

    # D[Action(F, N(M(u)))] = Action(F, dN/dM[dM/du])
    dMdu = M._ufl_expr_reconstruct_(u, derivatives=(1,), argument_slots=M.arguments() + (uhat,))
    dNdM = N._ufl_expr_reconstruct_(M, derivatives=(1,), argument_slots=N.arguments() + (dMdu,))
    dA = expand_derivatives(derivative(Action(F, N), u, uhat))
    assert dA == Action(F, dNdM)


def test_coefficient_derivatives(V1):
    u = Coefficient(V1)
    g = Coefficient(V1)
    v = TestFunction(V1)
    uhat = TrialFunction(V1)
    N = ExternalOperator(u, function_space=V1)

    # The given derivative of N replaces the derivative of its operator.
    dF = derivative(N * v * dx, u, uhat, coefficient_derivatives={N: g})
    assert expand_derivatives(dF) == g * uhat * v * dx


def test_derivative_in_coefficient_direction(V1):
    u = Coefficient(V1)
    h = Coefficient(V1)
    N = ExternalOperator(u**2, function_space=V1)
    F = N * dx

    tangent = expand_derivatives(derivative(F, u, h))
    assert tangent == expand_derivatives(action(derivative(F, u, TrialFunction(V1)), h))
    assert tangent.arguments() == ()


@pytest.mark.parametrize("max_rank", [1, 2])
def test_functional_derivative(V1, max_rank):
    u = Coefficient(V1)
    v0 = TestFunction(V1)
    N = ExternalOperator(u, function_space=V1)
    J = N**2 * dx

    # dJ/du[v0] = 2 * dN/du[v0] * N * dx
    dJdu = expand_derivatives(derivative(J, u))
    dNdu = N._ufl_expr_reconstruct_(u, derivatives=(1,), argument_slots=(*N.arguments(), v0))
    assert dJdu == as_ufl(2) * dNdu * N * dx
    assert dJdu.arguments() == (v0,)

    if max_rank == 1:
        # The Form fills the dual slot of the rank-two operator.
        slots = (2 * v0 * N * dx, v0)
        expected = N._ufl_expr_reconstruct_(u, derivatives=(1,), argument_slots=slots)
    else:
        # The operator stays in the integrand.
        expected = as_ufl(2) * dNdu * N * dx
    assert restructure_base_form(dJdu, max_composed_rank=max_rank) == expected


def test_derivative_through_external_operator_gradient(V1, V2):
    u = Coefficient(V1)
    v = TestFunction(V2)
    du = TrialFunction(V1)
    N = ExternalOperator(u, function_space=V2)
    F = inner(grad(N), grad(v)) * dx

    J = expand_derivatives(derivative(F, u, du))
    dN = ExternalOperator(
        u, function_space=V2, derivatives=(1,), argument_slots=(*N.argument_slots(), du)
    )
    expected = apply_algebra_lowering(inner(grad(dN), grad(v)) * dx)
    assert renumber_indices(J) == renumber_indices(expected)
    assert J.arguments() == (v, du)


@pytest.mark.parametrize("max_rank", [1, 2])
def test_functional_hessian_through_composition(V1, max_rank):
    u = Coefficient(V1)
    M = ExternalOperator(u, function_space=V1)
    N = ExternalOperator(M, function_space=V1)
    H = derivative(derivative(N * dx, u), u)

    def a(number):
        return Argument(V1, number)

    def c(number):
        return Coargument(V1.dual(), number)

    def dM(n, *slots):
        return M._ufl_expr_reconstruct_(u, derivatives=(n,), argument_slots=slots)

    def dN(n, *slots):
        return N._ufl_expr_reconstruct_(M, derivatives=(n,), argument_slots=slots)

    # H[v0, v1] = d2N/dM2[dM/du[v0], dM/du[v1]] + dN/dM[d2M/du2[v0, v1]],
    # with both terms kept in the integrand.
    d2N = dN(2, c(0), dM(1, c(0), a(0)), dM(1, c(0), a(1)))
    d2M = dN(1, c(0), dM(2, c(0), a(0), a(1)))
    H = expand_derivatives(H)
    expected = (d2N + d2M) * dx
    assert H == expected
    assert H.arguments() == (a(0), a(1))

    # dF/dN = v * dx fills the dual slots of the rank-three operators.
    L = TestFunction(V1) * dx
    d2N = dN(2, L, dM(1, c(0), a(0)), dM(1, c(0), a(1)))
    d2M = dN(1, L, dM(2, c(0), a(0), a(1)))
    expected = FormSum((d2N, 1), (d2M, 1))
    assert restructure_base_form(H, max_composed_rank=max_rank) == expected


def test_extraction_external_operator_composition(V1, V2, V3, V4, V5):
    from ufl.algorithms.analysis import extract_arguments

    u5 = Coefficient(V5)
    u4 = ExternalOperator(u5, function_space=V4)
    u3 = ExternalOperator(u4, function_space=V3)
    u2 = ExternalOperator(u3, function_space=V2)
    u1 = ExternalOperator(u2, function_space=V1)

    assert u4.ufl_function_space() == V4
    assert u3.ufl_function_space() == V3
    assert u2.ufl_function_space() == V2
    assert u1.ufl_function_space() == V1

    u1 = Cofunction(V1.dual())
    arg2 = Argument(V2, 0)
    e1 = ExternalOperator(arg2, function_space=V1, argument_slots=(u1, arg2))

    arg3 = Argument(V3, 0)
    e2 = ExternalOperator(arg3, function_space=V2, argument_slots=(e1, arg3))

    arg4 = Argument(V4, 0)
    e3 = ExternalOperator(arg4, function_space=V3, argument_slots=(e2, arg4))

    arg5 = Argument(V5, 0)
    e4 = ExternalOperator(arg5, function_space=V4, argument_slots=(e3, arg5))

    args = extract_arguments(e4)

    assert e1.ufl_function_space() == V2.dual()
    assert e1.ufl_element() == V2.ufl_element()
    assert e2.ufl_function_space() == V3.dual()
    assert e3.ufl_function_space() == V4.dual()
    assert e4.ufl_function_space() == V5.dual()

    assert set(args) == {arg2, arg3, arg4, arg5, Argument(V1, 0)}


@pytest.mark.parametrize("tensor_algebra", [False, True])
def test_expand_coefficient_derivatives_in_operator_slot(V1, tensor_algebra):
    u = Coefficient(V1)
    h = Coefficient(V1)
    N = ExternalOperator(u, function_space=V1)
    (vstar,) = N.argument_slots()
    expression = u**2
    expected = 2 * h * u
    if tensor_algebra:
        expression = inner(grad(u), grad(h))
        expected = inner(grad(h), grad(h))
    expression = N._ufl_expr_reconstruct_(
        u, derivatives=(1,), argument_slots=(vstar, derivative(expression, u, h))
    )
    expected = N._ufl_expr_reconstruct_(
        u,
        derivatives=(1,),
        argument_slots=(vstar, apply_algebra_lowering(expected, preserve_types=(Derivative,))),
    )

    actual = expand_coefficient_derivatives(expression)
    assert actual.ufl_operands == expected.ufl_operands
    assert tuple(renumber_indices(slot) for slot in actual.argument_slots()) == tuple(
        renumber_indices(slot) for slot in expected.argument_slots()
    )


def test_extract_arguments_of_operator_with_interpolate_direction(V1):
    # The Interpolate is an operand of the outer Interpolate through dN,
    # and it must not be reported as one of the arguments.
    direction = Interpolate(TrialFunction(V1), V1)
    vstar = Argument(V1.dual(), 0)
    dN = ExternalOperator(
        Coefficient(V1), function_space=V1, derivatives=(1,), argument_slots=(vstar, direction)
    )

    assert extract_type(Interpolate(dN, V1), BaseArgument) == {vstar, TrialFunction(V1)}


def test_derivative_through_nested_operators_and_interpolations(V1):
    u = Coefficient(V1)
    v = TestFunction(V1)
    uhat = TrialFunction(V1)
    Iu = Interpolate(u, V1)
    N1 = ExternalOperator(Iu, function_space=V1)
    M = Interpolate(N1, V1)
    N2 = ExternalOperator(M, function_space=V1)

    J = expand_derivatives(derivative(inner(N2, v) * dx, u, uhat))

    assert J.arguments() == (v, uhat)

    # J[v, uhat] = F[dN2/dM[I[dN1/dI[I[uhat]]]]], with F[Nhat] = <Nhat, v> * dx
    vstar = Argument(V1.dual(), 0)
    Iuhat = Interpolate(uhat, V1)
    dN1 = N1._ufl_expr_reconstruct_(Iu, derivatives=(1,), argument_slots=(vstar, Iuhat))
    dN2 = N2._ufl_expr_reconstruct_(
        M, derivatives=(1,), argument_slots=(vstar, Interpolate(dN1, V1))
    )
    assert J == apply_algebra_lowering(inner(dN2, v) * dx)

    dN1 = N1._ufl_expr_reconstruct_(Iu, derivatives=(1,), argument_slots=(vstar, uhat))
    dN2 = N2._ufl_expr_reconstruct_(M, derivatives=(1,), argument_slots=(vstar, uhat))
    F = apply_algebra_lowering(inner(uhat, v) * dx)
    assert restructure_base_form(J) == Action(F, Action(dN2, Action(Iuhat, Action(dN1, Iuhat))))


def test_contracted_external_operator(domain_2d, V1):
    # The operator is built from its target space. A Cofunction in the dual slot
    # hides that target, and _ufl_expr_reconstruct_ passes it on when the slots change.
    target = FunctionSpace(domain_2d, LagrangeElement(triangle, 1, (2,)))
    u = Coefficient(V1)
    phi = Cofunction(target.dual())
    assert ExternalOperator(u, function_space=target).ufl_shape == (2,)

    contracted = ExternalOperator(u, function_space=target, argument_slots=(phi,))
    assert contracted.ufl_function_space() is None
    assert contracted.ufl_shape == ()

    rebuilt = contracted._ufl_expr_reconstruct_(u, argument_slots=(Coargument(target.dual(), 0),))
    assert rebuilt.ufl_function_space() == target
    assert rebuilt.ufl_shape == (2,)

    # Differentiating with respect to the Cofunction rebuilds it in the same way
    (dN,) = extract_type(expand_derivatives(derivative(contracted, phi)), ExternalOperator)
    assert isinstance(dN.argument_slots()[0], Coargument)
    assert dN.ufl_function_space() == target
    assert dN.ufl_shape == (2,)
