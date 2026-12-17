__authors__ = "India Marsden"
__date__ = "2020-12-28"

import pytest
from utils import LagrangeElement

from ufl import (
    Action,
    Adjoint,
    Argument,
    Coargument,
    Coefficient,
    Cofunction,
    Constant,
    FormSum,
    FunctionSpace,
    Interpolate,
    Matrix,
    Mesh,
    MixedFunctionSpace,
    TestFunction,
    TestFunctions,
    TrialFunction,
    action,
    adjoint,
    derivative,
    dx,
    grad,
    inner,
    interval,
    tetrahedron,
    triangle,
)
from ufl.algorithms.ad import expand_derivatives
from ufl.algorithms.analysis import extract_type
from ufl.algorithms.restructure_base_form import restructure_base_form
from ufl.constantvalue import Zero
from ufl.differentiation import BaseFormDerivative, CoefficientDerivative
from ufl.domain import extract_domains
from ufl.duals import is_dual, is_primal
from ufl.form import BaseForm, Form, ZeroBaseForm


def test_mixed_functionspace(self):
    # Domains
    domain_3d = Mesh(LagrangeElement(tetrahedron, 1, (3,)))
    domain_2d = Mesh(LagrangeElement(triangle, 1, (2,)))
    domain_1d = Mesh(LagrangeElement(interval, 1, (1,)))
    # Finite elements
    f_1d = LagrangeElement(interval, 1)
    f_2d = LagrangeElement(triangle, 1)
    f_3d = LagrangeElement(tetrahedron, 1)
    # Function spaces
    V_3d = FunctionSpace(domain_3d, f_3d)
    V_2d = FunctionSpace(domain_2d, f_2d)
    V_1d = FunctionSpace(domain_1d, f_1d)

    # MixedFunctionSpace = V_3d x V_2d x V_1d
    V = MixedFunctionSpace(V_3d, V_2d, V_1d)
    # Check sub spaces
    assert is_primal(V_3d)
    assert is_primal(V_2d)
    assert is_primal(V_1d)
    assert is_primal(V)

    # Get dual of V_3
    V_dual = V_3d.dual()

    #  Test dual functions on MixedFunctionSpace = V_dual x V_2d x V_1d
    V = MixedFunctionSpace(V_dual, V_2d, V_1d)
    V_mixed_dual = MixedFunctionSpace(V_dual, V_2d.dual(), V_1d.dual())

    assert is_dual(V_dual)
    assert not is_dual(V)
    assert is_dual(V_mixed_dual)


def test_empty_adjoint():
    domain_2d = Mesh(LagrangeElement(triangle, 1, (2,)))
    f_2d = LagrangeElement(triangle, 1)
    V = FunctionSpace(domain_2d, f_2d)
    u = Coefficient(V)
    f = Coefficient(V)
    J = inner(u, f) * dx
    d2Jdu2 = derivative(derivative(J, u), u)
    d2Jdu2_adj = adjoint(d2Jdu2)
    assert d2Jdu2_adj.empty()


def test_dual_coefficients():
    domain_2d = Mesh(LagrangeElement(triangle, 1, (2,)))
    f_2d = LagrangeElement(triangle, 1)
    V = FunctionSpace(domain_2d, f_2d)
    V_dual = V.dual()

    v = Coefficient(V, count=1)
    u = Coefficient(V_dual, count=1)
    w = Cofunction(V_dual)

    assert is_primal(v)
    assert not is_dual(v)

    assert is_dual(u)
    assert not is_primal(u)

    assert is_dual(w)
    assert not is_primal(w)

    with pytest.raises(ValueError):
        Cofunction(V)


def test_dual_arguments():
    domain_2d = Mesh(LagrangeElement(triangle, 1, (2,)))
    f_2d = LagrangeElement(triangle, 1)
    V = FunctionSpace(domain_2d, f_2d)
    V_dual = V.dual()

    v = Argument(V, 1)
    u = Argument(V_dual, 2)
    w = Coargument(V_dual, 3)

    assert is_primal(v)
    assert not is_dual(v)

    assert is_dual(u)
    assert not is_primal(u)

    assert is_dual(w)
    assert not is_primal(w)

    with pytest.raises(ValueError):
        Coargument(V, 4)


def test_addition():
    domain_2d = Mesh(LagrangeElement(triangle, 1, (2,)))
    f_2d = LagrangeElement(triangle, 1)
    V = FunctionSpace(domain_2d, f_2d)
    V_dual = V.dual()

    fvector_2d = LagrangeElement(triangle, 1, (2,))
    W = FunctionSpace(domain_2d, fvector_2d)

    u = TrialFunction(V)
    v = TestFunction(V)

    # linear 1-form
    L = v * dx
    a = Cofunction(V_dual)
    res = L + a
    assert isinstance(res, FormSum)
    assert res

    L = u * v * dx
    a = Matrix(V, V)
    res = L + a
    assert isinstance(res, FormSum)
    assert res

    # Check BaseForm._add__ simplification
    res += ZeroBaseForm((v, u))
    assert res == a + L
    # Check Form._add__ simplification
    L += ZeroBaseForm((v,))
    assert L == u * v * dx
    # Check BaseForm._add__ simplification
    res = ZeroBaseForm((v, u))
    res += a
    assert res == a
    # Check __neg__
    res = L
    res -= ZeroBaseForm((v,))
    assert res == L

    # Simplification with respect to ufl.Zero
    a_W = Matrix(W, W)
    res = a_W + Zero(W.value_shape)
    assert res == a_W


def test_zero_base_form_list_arguments():
    # ZeroBaseForm should accept any iterable of arguments, not just tuples,
    # since `_arguments` must be hashable (e.g. for use in `set`/`dict` or
    # traversal caches).
    domain_2d = Mesh(LagrangeElement(triangle, 1, (2,)))
    f_2d = LagrangeElement(triangle, 1)
    V = FunctionSpace(domain_2d, f_2d)

    v = TestFunction(V)

    f = ZeroBaseForm([v])
    assert f.arguments() == (v,)
    assert hash(f) == hash(ZeroBaseForm((v,)))


def test_zero_base_form_signature():
    domain_2d = Mesh(LagrangeElement(triangle, 1, (2,)))
    f_2d = LagrangeElement(triangle, 1)
    V = FunctionSpace(domain_2d, f_2d)

    v = TestFunction(V)
    f = ZeroBaseForm((v,))

    assert f.signature() == ZeroBaseForm((v,)).signature()
    assert isinstance(f.signature(), str)

    W = FunctionSpace(domain_2d, LagrangeElement(triangle, 2))
    w = TestFunction(W)
    assert f.signature() != ZeroBaseForm((w,)).signature()


def test_zero_base_form_reconstruct():
    # ZeroBaseForm._ufl_expr_reconstruct_ inherited BaseForm's default,
    # `type(self)(*operands)`, which unpacks `ufl_operands` into positional
    # args. That's wrong for a constructor taking a single `arguments`
    # collection: with one argument, `tuple(bare_argument)` raised
    # NotImplementedError trying to iterate it; with more than one, it
    # raised TypeError from the extra positional args.
    domain_2d = Mesh(LagrangeElement(triangle, 1, (2,)))
    f_2d = LagrangeElement(triangle, 1)
    V = FunctionSpace(domain_2d, f_2d)

    v = TestFunction(V)
    u = TrialFunction(V)

    f1 = ZeroBaseForm((v,))
    assert f1._ufl_expr_reconstruct_(v) == ZeroBaseForm((v,))

    f2 = ZeroBaseForm((v, u))
    assert f2._ufl_expr_reconstruct_(v, u) == ZeroBaseForm((v, u))


def test_matrix_subclass_equality():
    class AssembledMatrix(Matrix):
        """An assembled operator supplied by another package."""

    mesh = Mesh(LagrangeElement(triangle, 1, (2,)))
    V = FunctionSpace(mesh, LagrangeElement(triangle, 1))
    matrix = AssembledMatrix(V.dual(), V)
    same = AssembledMatrix(V.dual(), V, count=matrix.count())
    different = AssembledMatrix(V.dual(), V)
    base = Matrix(V.dual(), V, count=matrix.count())

    assert matrix == matrix
    assert not (matrix != matrix)
    assert matrix == same
    assert same == matrix
    assert hash(matrix) == hash(same)
    assert len({matrix, same}) == 1
    assert matrix != different
    assert different != matrix
    assert not matrix.equals(base)
    assert not base.equals(matrix)
    assert matrix != AssembledMatrix(V, V, count=matrix.count())


def test_scalar_mult():
    domain_2d = Mesh(LagrangeElement(triangle, 1, (2,)))
    f_2d = LagrangeElement(triangle, 1)
    V = FunctionSpace(domain_2d, f_2d)
    V_dual = V.dual()

    # linear 1-form
    a = Cofunction(V_dual)
    res = 2 * a
    assert isinstance(res, FormSum)
    assert res

    a = Matrix(V, V)
    res = 2 * a
    assert isinstance(res, FormSum)
    assert res


def test_adjoint():
    domain_2d = Mesh(LagrangeElement(triangle, 1, (2,)))
    f_2d = LagrangeElement(triangle, 1)
    V = FunctionSpace(domain_2d, f_2d)
    a = Matrix(V, V)

    adj = adjoint(a)
    res = 2 * adj
    assert isinstance(res, FormSum)
    assert res

    res = adjoint(2 * a)
    assert isinstance(res, Adjoint)
    # Keep the matrix sum factored: distributing would add adjoint operations.
    res = restructure_base_form(res)
    assert res == Adjoint(2 * a)

    # Adjoint(Adjoint(.)) = Id
    assert adjoint(adj) == a


def test_action():
    domain_2d = Mesh(LagrangeElement(triangle, 1, (2,)))
    f_2d = LagrangeElement(triangle, 1)
    V = FunctionSpace(domain_2d, f_2d)
    domain_1d = Mesh(LagrangeElement(interval, 1, (1,)))
    f_1d = LagrangeElement(interval, 1)
    U = FunctionSpace(domain_1d, f_1d)

    a = Matrix(V, U)
    b = Matrix(V, U.dual())
    u = Coefficient(U)
    u_a = Argument(U, 0)
    v = Coefficient(V)
    ustar = Cofunction(U.dual())
    u_form = u_a * dx

    res = action(a, u)
    assert res
    assert len(res.arguments()) < len(a.arguments())
    assert isinstance(res, Action)

    repeat = action(res, v)
    assert repeat
    assert len(repeat.arguments()) < len(res.arguments())

    res = restructure_base_form(action(2 * a, u))
    assert isinstance(res, FormSum)
    assert isinstance(res.components()[0], Action)

    res = action(b, u_form)
    assert res
    assert len(res.arguments()) < len(b.arguments())

    with pytest.raises(TypeError):
        res = action(a, v)

    with pytest.raises(TypeError):
        res = action(a, ustar)

    b2 = Matrix(V, U.dual())
    ustar2 = Cofunction(U.dual())
    # Assemble the rank-one FormSum before taking its Action.
    res = restructure_base_form(action(b, ustar + ustar2))
    assert res == Action(b, ustar + ustar2)
    # A matrix FormSum distributes to avoid assembling the matrix sum.
    res = restructure_base_form(action(b + b2, ustar))
    assert res == Action(b, ustar) + Action(b2, ustar)

    a2 = Matrix(V, U)
    u2 = Coefficient(U)
    u3 = Coefficient(U)
    # Check Action left-distributivity with Sum
    # Add 3 Coefficients to check composition of Sum works fine since u
    # + u2 + u3 => Sum(u, Sum(u2, u3))
    res = restructure_base_form(action(a, u + u2 + u3))
    assert res == Action(a, u3) + Action(a, u) + Action(a, u2)
    # Check Action right-distributivity with Sum
    res = restructure_base_form(action(a + a2, u))
    assert res == Action(a, u) + Action(a2, u)

    # `action` must expand derivatives even when the top-level object is a
    # FormSum (not just a bare Form), so that a CoefficientDerivative left
    # over from an affine residual (here `F - b`, with `b` a Cofunction
    # independent of `w`) does not survive unexpanded inside the resulting
    # Action (regression test for compute_form_action choking on a
    # CoefficientDerivative reachable only through a FormSum).
    w = Coefficient(U)
    dw = Argument(U, 1)
    F = inner(w**3, u_a) * dx
    residual = F - ustar
    J = derivative(residual, w, dw)
    assert isinstance(J, FormSum)
    dw2 = Coefficient(U)
    Jw = action(J, dw2)
    assert isinstance(Jw, Form)
    assert not extract_type(Jw, CoefficientDerivative)


def test_differentiation():
    domain_2d = Mesh(LagrangeElement(triangle, 1, (2,)))
    f_2d = LagrangeElement(triangle, 1)
    V = FunctionSpace(domain_2d, f_2d)
    domain_1d = Mesh(LagrangeElement(interval, 1, (1,)))
    f_1d = LagrangeElement(interval, 1)
    U = FunctionSpace(domain_1d, f_1d)

    u = Coefficient(U)
    v = Argument(U, 0)
    vstar = Argument(U.dual(), 0)

    # -- Cofunction -- #
    w = Cofunction(U.dual())
    dwdu = expand_derivatives(derivative(w, u))
    assert isinstance(dwdu, ZeroBaseForm)
    assert dwdu.arguments() == (
        Argument(w.ufl_function_space().dual(), 0),
        Argument(u.ufl_function_space(), 1),
    )
    # Check compatibility with int/float
    assert dwdu == 0

    dwdw = expand_derivatives(derivative(w, w, vstar))
    assert dwdw == vstar

    dudw = expand_derivatives(derivative(u, w))
    # du/dw is a ufl.Zero and not a ZeroBaseForm
    # as we are not differentiating a BaseForm
    assert isinstance(dudw, Zero)
    assert dudw == 0

    # -- Coargument -- #
    dvstardu = expand_derivatives(derivative(vstar, u))
    assert isinstance(dvstardu, ZeroBaseForm)
    assert dvstardu.arguments() == vstar.arguments() + (Argument(u.ufl_function_space(), 1),)
    # Check compatibility with int/float
    assert dvstardu == 0

    # -- Matrix -- #
    M = Matrix(V, U)
    dMdu = expand_derivatives(derivative(M, u))
    assert isinstance(dMdu, ZeroBaseForm)
    assert dMdu.arguments() == M.arguments() + (Argument(u.ufl_function_space(), 2),)
    # Check compatibility with int/float
    assert dMdu == 0
    assert dMdu.empty()

    # Second derivative of a Matrix: differentiating an already-zero
    # ZeroBaseForm must not raise (regression test for a missing
    # GateauxDerivativeRuleset rule for ZeroBaseForm).
    d2Mdu2 = expand_derivatives(derivative(derivative(M, u), u))
    assert isinstance(d2Mdu2, ZeroBaseForm)
    # One new direction Argument is picked up per differentiation, on top
    # of the two Arguments of M.
    assert d2Mdu2.arguments()[:2] == M.arguments()
    assert len(d2Mdu2.arguments()) == 4
    assert d2Mdu2.empty()

    # -- Action -- #
    Ac = Action(w, u)
    dAcdu = expand_derivatives(derivative(Ac, u))
    # Since dw/du = 0
    assert dAcdu == Action(w, v)

    # -- Form sum -- #
    uhat = Argument(U, 1)
    what = Argument(U, 2)
    Fs = M + inner(u * uhat, v) * dx
    dFsdu = expand_derivatives(derivative(Fs, u))
    # Distribute differentiation over FormSum components
    assert dFsdu == inner(what * uhat, v) * dx

    # A FormSum whose components all vanish under differentiation must
    # collapse to a properly shaped ZeroBaseForm rather than a bare `0`
    # that silently drops the arguments (regression test for
    # map_integrands losing arguments via `sum([])`).
    p = Coefficient(U)
    b1 = Cofunction(U.dual())
    b2 = Cofunction(U.dual())
    residual = b1 - b2
    dresidualdp = expand_derivatives(derivative(residual, p, uhat))
    assert isinstance(dresidualdp, ZeroBaseForm)
    assert dresidualdp.arguments() == b1.arguments() + (uhat,)
    assert dresidualdp.empty()


def test_action_derivative():
    domain = Mesh(LagrangeElement(triangle, 1, (2,)))
    V = FunctionSpace(domain, LagrangeElement(triangle, 1))
    u = Coefficient(V)
    w = Coefficient(V)
    h = Coefficient(V)
    v = TestFunction(V)
    L = u**2 * inner(w, v) * dx
    A = Action(L, w)
    du = Argument(V, 0)

    # The argument of the direction is numbered after the arguments of the Action,
    # and not after the argument of the 1-form that the Action contracts.
    for dA in (derivative(A, u), derivative(A, u, du)):
        assert expand_derivatives(dA).arguments() == (du,)

    # A coefficient direction adds no argument.
    assert expand_derivatives(derivative(A, u, h)).arguments() == ()

    # The derivative also reaches a coefficient in the right slot.
    assert expand_derivatives(derivative(Action(L, u), u)).arguments() == (du,)
    assert expand_derivatives(derivative(Action(L, u), u, h)).arguments() == ()

    # The derivative of c(u) with respect to the Cofunction c is u, as an element of V**.
    c = Cofunction(V.dual())
    assert expand_derivatives(derivative(Action(c, u), c)) == u
    # As an element of V**, u acts on a Cofunction t, giving t(u).
    t = Cofunction(V.dual())
    assert action(expand_derivatives(derivative(Action(c, u), c)), t) == Action(u, t)
    # The derivative acts on t before it is expanded.
    dAt = Action(derivative(Action(c, u), c), t)
    assert dAt.arguments() == ()
    assert expand_derivatives(dAt) == Action(u, t)


def test_cofunction_derivative_domains():
    # The direction of a derivative by a Cofunction is a Coargument.
    # It is a leaf of the expression, like the Cofunction.
    domain = Mesh(LagrangeElement(triangle, 1, (2,)))
    V = FunctionSpace(domain, LagrangeElement(triangle, 1))
    w = Coefficient(V)
    c = Cofunction(V.dual())
    dc = Coargument(V.dual(), 0)
    dFdc = derivative(Action(c, w), c, dc)
    assert extract_domains(dFdc) == (domain,)


def test_form_sum_coargument_argument_order():
    # A Coargument in V* is the identity map V* x V -> R.
    # It has one argument in V* and one in V, with the same number.
    # In a FormSum, the Argument in V comes last for every hash order.
    # An Action can then contract it with a Coefficient in V.
    domain = Mesh(LagrangeElement(triangle, 1, (2,)))
    for degree in range(1, 9):
        V = FunctionSpace(domain, LagrangeElement(triangle, degree))
        dc = Coargument(V.dual(), 0)
        assert dc.arguments() == (dc, Argument(V, 0))
        assert FormSum((dc, -1)).arguments() == dc.arguments()

        # The derivative of -c(w) with respect to the Cofunction c,
        # in the direction dc, is the 1-form -dc(w) on V*.
        u = Coefficient(V)
        w = Coefficient(V)
        v = TestFunction(V)
        c = Cofunction(V.dual())
        F = inner(u, v) * dx - c
        dF = expand_derivatives(derivative(Action(F, w), c, dc))
        assert dF.arguments() == (dc,)


def test_form_sum_argument_part_order():
    # The Argument of a Cofunction has no part, and sorts before the parts of a mixed space.
    domain = Mesh(LagrangeElement(triangle, 1, (2,)))
    for degree in range(1, 9):
        V = FunctionSpace(domain, LagrangeElement(triangle, degree))
        Q = FunctionSpace(domain, LagrangeElement(triangle, degree + 1))
        v, q = TestFunctions(MixedFunctionSpace(V, Q))
        F = Coefficient(V) * v * dx + Coefficient(Q) * q * dx
        G = FormSum((F, 1), (Cofunction(V.dual()), -1))
        assert G.arguments() == (Argument(V, 0), v, q)


def test_cofunction_mixed_derivative():
    # The residual F = a(u; v) - c is affine in the Cofunction c.
    # Thus its mixed second derivative by c and u is zero.
    # This is also true when a contains a derivative of u.
    domain = Mesh(LagrangeElement(triangle, 1, (2,)))
    V = FunctionSpace(domain, LagrangeElement(triangle, 1))
    u = Coefficient(V)
    w = Coefficient(V)
    du = Coefficient(V)
    v = TestFunction(V)
    c = Cofunction(V.dual())
    dc = Coargument(V.dual(), 0)
    F = u * u.dx(0) * v.dx(0) * dx - c
    dFdc = derivative(Action(F, w), c, dc)
    assert expand_derivatives(dFdc).arguments() == (dc,)
    d2F = expand_derivatives(derivative(dFdc, u, du))
    assert isinstance(d2F, ZeroBaseForm)
    assert d2F.arguments() == (dc,)


def test_form_sum_reconstruct():
    # A traversal that changes a component of a FormSum keeps its weight.
    domain = Mesh(LagrangeElement(triangle, 1, (2,)))
    V = FunctionSpace(domain, LagrangeElement(triangle, 1))
    u = Coefficient(V)
    w = Coefficient(V)
    v = TestFunction(V)
    c = Cofunction(V.dual())
    dc = Coargument(V.dual(), 0)
    a = inner(grad(u), grad(v)) * dx
    b = inner(u, v) * dx
    F = FormSum((a, 2), (c, -3))
    assert F._ufl_expr_reconstruct_(*F.ufl_operands) == F
    _, cw = F.weights()
    G = F._ufl_expr_reconstruct_(b, c)
    assert G.components() == [b, c]
    assert G.weights()[1] == cw

    # Algebra lowering replaces the inner product in the Form component.
    dF = expand_derivatives(derivative(Action(a - c, w), c, dc))
    assert dF.arguments() == (dc,)


def test_zero_base_form_mult():
    domain_2d = Mesh(LagrangeElement(triangle, 1, (2,)))
    f_2d = LagrangeElement(triangle, 1)
    V = FunctionSpace(domain_2d, f_2d)
    v = Argument(V, 0)
    Z = ZeroBaseForm((v, v))

    u = Coefficient(V)

    Zu = Z @ u
    assert Zu == action(Z, u)
    assert action(Zu, u) == ZeroBaseForm(())


def test_base_form_call():
    domain_2d = Mesh(LagrangeElement(triangle, 1, (2,)))
    f_2d = LagrangeElement(triangle, 1)
    V = FunctionSpace(domain_2d, f_2d)

    # Check duality pairing
    f = Coefficient(V)
    c = Cofunction(V.dual())
    assert c(f) == action(c, f)


def _all_subclasses(cls):
    for subclass in cls.__subclasses__():
        yield subclass
        yield from _all_subclasses(subclass)


def test_base_forms_implement_required_methods():
    """No BaseForm type of UFL falls back to a default that raises NotImplementedError."""
    types = {c for c in _all_subclasses(BaseForm) if c.__module__.startswith("ufl.")}
    assert {Form, FormSum, Action, Adjoint, Matrix, Cofunction, Coargument} < types
    for cls in types:
        assert cls._analyze_form_arguments is not BaseForm._analyze_form_arguments, cls
        assert cls.equals is not BaseForm.equals, cls
        assert (
            cls.ufl_domains is not BaseForm.ufl_domains
            or cls._analyze_domains is not BaseForm._analyze_domains
        ), cls


def test_incomplete_base_form():
    class Incomplete(BaseForm):
        __slots__ = ("_arguments", "_coefficients", "_domains")

        def __init__(self):
            super().__init__()
            self._domains = None

    form = Incomplete()
    for method in (form.arguments, form.coefficients, form.ufl_domains):
        with pytest.raises(NotImplementedError, match="Incomplete"):
            method()
    with pytest.raises(NotImplementedError, match="Incomplete"):
        form.equals(form)


def test_base_form_domains():
    """The domains of every base form are a sorted tuple."""
    mesh0, mesh1 = (Mesh(LagrangeElement(triangle, 1, (2,))) for _ in range(2))
    V0, V1 = (FunctionSpace(mesh, LagrangeElement(triangle, 1)) for mesh in (mesh0, mesh1))
    A = Matrix(V1, V0)
    f = Coefficient(V0)
    c = Cofunction(V0.dual())

    for form in (A, Adjoint(A), Action(A, f), FormSum((A, 1), (A, 2))):
        assert form.ufl_domains() == (mesh0, mesh1)
    for form in (c, Coargument(V0.dual(), 0), Interpolate(f, V0), ZeroBaseForm((Argument(V0, 0),))):
        assert form.ufl_domains() == (mesh0,)

    # The direction of a derivative can bring in another domain
    for direction, domains in [(Coefficient(V0), (mesh0,)), (Coefficient(V1), (mesh0, mesh1))]:
        dc = derivative(c, f, direction)
        assert isinstance(dc, BaseFormDerivative)
        assert dc.ufl_domains() == domains
        assert (2 * dc).ufl_domains() == domains


def test_base_form_function_spaces():
    """The function spaces are those of the arguments, whatever the operands are."""
    domain = Mesh(LagrangeElement(triangle, 1, (2,)))
    V = FunctionSpace(domain, LagrangeElement(triangle, 1))
    Q = FunctionSpace(domain, LagrangeElement(triangle, 2))
    a = TrialFunction(Q) * TestFunction(V) * dx
    f = Coefficient(Q)
    A = Matrix(V, Q)

    for form in (A, a):
        assert Action(form, f).ufl_function_spaces() == (V,)
        assert Action(form, Interpolate(f, Q)).ufl_function_spaces() == (V,)
        assert Adjoint(form).ufl_function_spaces() == (V, Q)
    assert Action(A, Matrix(Q.dual(), V)).ufl_function_spaces() == (V, V)


def test_equals_of_operators_and_zero():
    domain = Mesh(LagrangeElement(triangle, 1, (2,)))
    V = FunctionSpace(domain, LagrangeElement(triangle, 1))
    f, g = Coefficient(V), Coefficient(V)
    assert Interpolate(f, V).equals(Interpolate(f, V))
    assert not Interpolate(f, V).equals(Interpolate(g, V))
    v, u = TestFunction(V), TrialFunction(V)
    assert ZeroBaseForm((v,)).equals(ZeroBaseForm((v,)))
    assert not ZeroBaseForm((v,)).equals(ZeroBaseForm((v, u)))


def test_constant_scales_base_form_derivative():
    """A constant scales the derivative of a base form from either side."""
    domain = Mesh(LagrangeElement(triangle, 1, (2,)))
    V = FunctionSpace(domain, LagrangeElement(triangle, 1))
    f = Coefficient(V)
    derivative_form = derivative(Cofunction(V.dual()), f)
    assert isinstance(derivative_form, BaseFormDerivative)
    k = Constant(domain)
    for scaled in (k * derivative_form, derivative_form * k):
        assert isinstance(scaled, FormSum)
        assert scaled.weights() == [k]
        assert scaled.components() == [derivative_form]
