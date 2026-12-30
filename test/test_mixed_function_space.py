__authors__ = "Cecile Daversin Catty"
__date__ = "2019-03-26 -- 2019-03-26"

import copy

import pytest
from utils import LagrangeElement, MixedElement

from ufl import (
    Argument,
    Coefficient,
    Coefficients,
    Cofunction,
    Constant,
    FunctionSpace,
    Measure,
    Mesh,
    MeshSequence,
    MixedFunctionSpace,
    TestFunction,
    TestFunctions,
    TrialFunctions,
    action,
    dx,
    grad,
    inner,
    interval,
    lhs,
    replace,
    rhs,
    tetrahedron,
    triangle,
)
from ufl.algorithms import expand_derivatives, renumbering
from ufl.algorithms.formsplitter import extract_blocks
from ufl.algorithms.formtransformations import compute_form_adjoint
from ufl.argument import Arguments, Coargument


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
    assert V.num_sub_spaces() == 3
    assert V.ufl_sub_space(0) == V_3d
    assert V.ufl_sub_space(1) == V_2d
    assert V.ufl_sub_space(2) == V_1d

    # Arguments from MixedFunctionSpace
    (u_3d, u_2d, u_1d) = TrialFunctions(V)
    (v_3d, v_2d, v_1d) = TestFunctions(V)

    # Measures
    dx3 = Measure("dx", domain=domain_3d)
    dx2 = Measure("dx", domain=domain_2d)
    dx1 = Measure("dx", domain=domain_1d)

    # Mixed variational form
    # LHS
    a_11 = u_1d * v_1d * dx1
    a_22 = u_2d * v_2d * dx2
    a_33 = u_3d * v_3d * dx3
    a_21 = u_2d * v_1d * dx1
    a_12 = u_1d * v_2d * dx1
    a_32 = u_3d * v_2d * dx2
    a_23 = u_2d * v_3d * dx2
    a_31 = u_3d * v_1d * dx1
    a_13 = u_1d * v_3d * dx1
    a = a_11 + a_22 + a_33 + a_21 + a_12 + a_32 + a_23 + a_31 + a_13
    # RHS
    f_1 = v_1d * dx1
    f_2 = v_2d * dx2
    f_3 = v_3d * dx3
    f = f_1 + f_2 + f_3

    # Check extract_block algorithm
    # LHS
    assert extract_blocks(a, 0, 0) == a_33
    assert extract_blocks(a, 0, 1) == a_23
    assert extract_blocks(a, 0, 2) == a_13
    assert extract_blocks(a, 1, 0) == a_32
    assert extract_blocks(a, 1, 1) == a_22
    assert extract_blocks(a, 1, 2) == a_12
    assert extract_blocks(a, 2, 0) == a_31
    assert extract_blocks(a, 2, 1) == a_21
    assert extract_blocks(a, 2, 2) == a_11
    # RHS
    assert extract_blocks(f, 0) == f_3
    assert extract_blocks(f, 1) == f_2
    assert extract_blocks(f, 2) == f_1

    # Test dual space method
    V_dual = V.dual()
    assert V_dual.num_sub_spaces() == 3
    assert V_dual.ufl_sub_space(0) == V_3d.dual()
    assert V_dual.ufl_sub_space(1) == V_2d.dual()
    assert V_dual.ufl_sub_space(2) == V_1d.dual()

    V_dual = V.dual(0, 2)
    assert V_dual.num_sub_spaces() == 3
    assert V_dual.ufl_sub_space(0) == V_3d.dual()
    assert V_dual.ufl_sub_space(1) == V_2d
    assert V_dual.ufl_sub_space(2) == V_1d.dual()


def test_lhs_rhs():
    V = LagrangeElement(interval, 1)
    domain = Mesh(LagrangeElement(interval, 1, (1,)))
    space0 = FunctionSpace(domain, V)
    space1 = FunctionSpace(domain, V)
    mixed_space = MixedFunctionSpace(space0, space1)

    def mass(u, v):
        return inner(u, v) * dx

    def mixed(u, v):
        return inner(u.dx(0), v) * dx

    def stiffness(u, v):
        return inner(grad(u), grad(v)) * dx

    def source1(f, v):
        return f * v * dx

    def source2(f, v):
        return f * v.dx(0) * dx

    u, p = TrialFunctions(mixed_space)
    v, q = TestFunctions(mixed_space)
    f = Constant(domain)
    g = Constant(domain)
    F = mass(u, v) + mixed(u, q) + stiffness(p, q) + source1(f, v) + source2(g, q)
    a = lhs(F)
    a_blocked = extract_blocks(a)
    L = rhs(F)
    L_blocked = extract_blocks(L)

    assert a_blocked[0][0] == mass(u, v)
    assert a_blocked[0][1] is None
    assert a_blocked[1][0] == mixed(u, q)
    assert renumbering.renumber_indices(a_blocked[1][1]) == renumbering.renumber_indices(
        expand_derivatives(stiffness(p, q))
    )

    assert L_blocked[0] == -source1(f, v)
    assert L_blocked[1] == -source2(g, q)


def test_action():
    V = LagrangeElement(interval, 1)
    domain = Mesh(LagrangeElement(interval, 1, (1,)))
    space0 = FunctionSpace(domain, V)
    space1 = FunctionSpace(domain, V)
    mixed_space = MixedFunctionSpace(space0, space1)

    def mass(u, v):
        return inner(u, v) * dx

    def stiffness(u, v):
        return inner(grad(u), grad(v)) * dx

    def source1(f, v):
        return inner(f, v) * dx

    def source2(f, v):
        return inner(f, v.dx(0)) * dx

    u, _ = TrialFunctions(mixed_space)
    v, q = TestFunctions(mixed_space)
    f = Constant(domain)
    g = Constant(domain)
    F = mass(u, v) + stiffness(u, q) + source1(f, v) + source2(g, q)
    assert len(F.coefficients()) == 0
    F_reduced = action(F)
    F_reduced_renumbered = renumbering.renumber_indices(expand_derivatives(F_reduced))
    assert len(F_reduced_renumbered.coefficients()) == 1
    inserted_coeff = F_reduced_renumbered.coefficients()[0]
    # Create reference solution
    Fh = mass(inserted_coeff, v) + stiffness(inserted_coeff, q) + source1(f, v) + source2(g, q)

    Fr1 = renumbering.renumber_indices(expand_derivatives(Fh))
    assert Fr1 == F_reduced_renumbered

    # Repeat action, reduce to scalar
    coefficients = [Coefficient(space0), Coefficient(space1)]
    J = action(F_reduced, coefficients)
    J_renumbered = renumbering.renumber_indices(expand_derivatives(J))

    # Reference J
    J_exp = renumbering.renumber_indices(expand_derivatives(F))
    J_ref = replace(J_exp, {u: inserted_coeff, v: coefficients[0], q: coefficients[1]})
    # Verify
    assert J_renumbered == J_ref


def test_adjoint():
    V = LagrangeElement(triangle, 1)
    V2 = LagrangeElement(triangle, 2)
    domain = Mesh(LagrangeElement(triangle, 1, (2,)))
    space0 = FunctionSpace(domain, V)
    space1 = FunctionSpace(domain, V2)
    mixed_space = MixedFunctionSpace(space0, space1)

    u, p = TrialFunctions(mixed_space)
    du, dp = TestFunctions(mixed_space)
    c = Coefficient(space0)
    Jh00 = inner(grad(u), grad(du)) * dx
    Jh01 = -inner(p.dx(1), du.dx(0)) * dx
    Jh10 = inner(c * dp.dx(0), u) * dx
    Jh11 = inner(p, dp) * dx
    Jh = Jh00 + Jh01 + Jh10 + Jh11
    Jh_adj = compute_form_adjoint(Jh)
    blocked_adj = extract_blocks(Jh_adj)

    ref_adj = [
        [compute_form_adjoint(Jh00), compute_form_adjoint(Jh10)],
        [compute_form_adjoint(Jh01), compute_form_adjoint(Jh11)],
    ]

    for i in range(2):
        for j in range(2):
            assert ref_adj[i][j] == blocked_adj[i][j]


def test_adjoint_mixed_reordered_arguments():
    V = LagrangeElement(triangle, 1)
    V2 = LagrangeElement(triangle, 2)
    domain = Mesh(LagrangeElement(triangle, 1, (2,)))
    space0 = FunctionSpace(domain, V)
    space1 = FunctionSpace(domain, V2)
    mixed_space = MixedFunctionSpace(space0, space1)

    u, p = TrialFunctions(mixed_space)
    du, dp = TestFunctions(mixed_space)
    c = Coefficient(space0)

    Jh00 = inner(grad(u), grad(du)) * dx
    Jh01 = -inner(p.dx(1), du.dx(0)) * dx
    Jh10 = inner(c * dp.dx(0), u) * dx
    Jh11 = inner(p, dp) * dx
    Jh = Jh00 + Jh01 + Jh10 + Jh11

    # Explicitly create the swapped arguments for both subspaces
    new_u0 = Argument(mixed_space, number=du.number(), part=u.part())
    new_v0 = Argument(mixed_space, number=u.number(), part=du.part())

    new_u1 = Argument(mixed_space, number=dp.number(), part=p.part())
    new_v1 = Argument(mixed_space, number=p.number(), part=dp.part())

    # reordered_arguments expects a sequence of pairs: (new_u, new_v) per subspace
    reordered = ((new_u0, new_v0), (new_u1, new_v1))

    # Compute adjoint using explicitly provided mappings
    Jh_adj = compute_form_adjoint(Jh, reordered_arguments=reordered)
    blocked_adj = extract_blocks(Jh_adj)

    # Reference using the default implicit generation
    ref_adj = [
        [compute_form_adjoint(Jh00), compute_form_adjoint(Jh10)],
        [compute_form_adjoint(Jh01), compute_form_adjoint(Jh11)],
    ]

    for i in range(2):
        for j in range(2):
            assert ref_adj[i][j] == blocked_adj[i][j]


def test_mixed_functionspace_domain():
    domain = Mesh(LagrangeElement(triangle, 1, (2,)))
    V = FunctionSpace(domain, LagrangeElement(triangle, 2))
    Q = FunctionSpace(domain, LagrangeElement(triangle, 1))
    W = MixedFunctionSpace(V, Q)
    assert W.ufl_domains() == (domain,)
    assert W.ufl_domain() == domain

    other_domain = Mesh(LagrangeElement(triangle, 1, (2,)))
    U = FunctionSpace(other_domain, LagrangeElement(triangle, 1))
    W2 = MixedFunctionSpace(V, U)
    assert set(W2.ufl_domains()) == {domain, other_domain}
    with pytest.raises(ValueError, match="multiple domains"):
        W2.ufl_domain()


def test_mixed_functionspace_mesh_sequence_domain():
    mesh0 = Mesh(LagrangeElement(triangle, 1, (2,)))
    mesh1 = Mesh(LagrangeElement(triangle, 1, (2,)))
    meshes = MeshSequence([mesh0, mesh1])
    P1 = LagrangeElement(triangle, 1)
    V = FunctionSpace(meshes, MixedElement([P1, P1], make_cell_sequence=True))
    Q = FunctionSpace(mesh0, P1)
    # A mixed space has the domain of its sub-spaces, and a mesh of the
    # sequence is part of the sequence
    for W in [MixedFunctionSpace(V), MixedFunctionSpace(V, Q)]:
        assert W.ufl_domains() == (meshes,)
        assert W.ufl_domain() == meshes


def test_functions_in_mixed_function_space():
    """A single function cannot be in a MixedFunctionSpace, but one per sub space can."""
    mesh = Mesh(LagrangeElement(triangle, 1, (2,)))
    V = FunctionSpace(mesh, LagrangeElement(triangle, 1))
    Q = FunctionSpace(mesh, LagrangeElement(triangle, 2))
    W = MixedFunctionSpace(V, Q.dual())

    with pytest.raises(ValueError, match="use TestFunctions/TrialFunctions"):
        TestFunction(W)
    with pytest.raises(ValueError, match="use Coefficients"):
        Coefficient(W)

    assert [f.ufl_function_space() for f in Coefficients(W)] == [V, Q.dual()]


def test_coefficients_mixed_function_space():
    domain = Mesh(LagrangeElement(triangle, 1, (2,)))
    V = FunctionSpace(domain, LagrangeElement(triangle, 1))
    Q = FunctionSpace(domain, LagrangeElement(triangle, 2))
    f, c = Coefficients(MixedFunctionSpace(V, Q.dual()))
    assert isinstance(f, Coefficient)
    assert f.ufl_function_space() == V
    assert isinstance(c, Cofunction)
    assert c.ufl_function_space() == Q.dual()


def test_argument_of_mixed_space():
    """An argument created from a MixedFunctionSpace and a part knows the mixed space."""
    domain = Mesh(LagrangeElement(triangle, 1, (2,)))
    V = FunctionSpace(domain, LagrangeElement(triangle, 1))
    Q = FunctionSpace(domain, LagrangeElement(triangle, 2))
    W = MixedFunctionSpace(V, Q)
    v, q = TestFunctions(W)
    assert q == Argument(W, 0, 1)
    assert q.ufl_function_space() == Q
    assert q.mixed_space == W
    assert q.reconstruct(number=1) == TrialFunctions(W)[1]
    assert copy.deepcopy(q) == q

    # The same part of a different mixed space, or without one, is a different argument
    assert v != TestFunctions(MixedFunctionSpace(V, Q, Q))[0]
    assert v != Argument(V, 0, 0)
    assert Argument(V, 0, 0).mixed_space is None

    with pytest.raises(ValueError, match="give the part"):
        Argument(W, 0)


def test_arguments_of_mixed_space_subclass():
    """An argument with a part of a subclass is on the sub-space, as for its base."""

    class MarkedMixedSpace(MixedFunctionSpace):
        pass

    class ShapedMixedSpace(MixedFunctionSpace):
        value_shape = (2,)

    domain = Mesh(LagrangeElement(triangle, 1, (2,)))
    V = FunctionSpace(domain, LagrangeElement(triangle, 1))
    Q = FunctionSpace(domain, LagrangeElement(triangle, 2))
    for space in (MarkedMixedSpace(V, Q), ShapedMixedSpace(V, Q)):
        _, q = TestFunctions(space)
        assert q == Argument(space, 0, 1)
        assert q.ufl_function_space() == Q
        assert q.mixed_space == space

    # A subclass is not the space of an argument itself, even with a value shape
    for space in (MarkedMixedSpace(V, Q), ShapedMixedSpace(V, Q)):
        with pytest.raises(ValueError, match="give the part"):
            Argument(space, 0)


def test_arguments_of_dual_mixed_space():
    """An argument on a dual mixed space is a coargument that knows the mixed space."""
    domain = Mesh(LagrangeElement(triangle, 1, (2,)))
    V = FunctionSpace(domain, LagrangeElement(triangle, 1))
    Q = FunctionSpace(domain, LagrangeElement(triangle, 2))
    W_dual = MixedFunctionSpace(V, Q).dual()
    _, c = Arguments(W_dual, 0)
    assert isinstance(c, Coargument)
    assert c.mixed_space == W_dual
    assert c.ufl_function_space() == Q.dual()
    assert c.equals(Argument(W_dual, 0, 1))
    assert copy.deepcopy(c).equals(c)


def test_mixed_spaces_compare_as_their_sub_spaces():
    """A copy of a sub-space with its own identity gives a different mixed space."""

    class IdentifiedSpace(FunctionSpace):
        __eq__ = object.__eq__
        __hash__ = object.__hash__

    domain = Mesh(LagrangeElement(triangle, 1, (2,)))
    element = LagrangeElement(triangle, 1)
    V = IdentifiedSpace(domain, element)
    V_copy = IdentifiedSpace(domain, element)
    assert MixedFunctionSpace(V, V_copy) == MixedFunctionSpace(V, V_copy)
    assert MixedFunctionSpace(V, V_copy) != MixedFunctionSpace(V_copy, V)
    assert (
        TestFunctions(MixedFunctionSpace(V, V_copy))[0]
        != TestFunctions(MixedFunctionSpace(V, V))[0]
    )

    # Spaces without an identity of their own compare by domain and element
    Q = FunctionSpace(domain, element)
    assert MixedFunctionSpace(Q, Q) == MixedFunctionSpace(Q, FunctionSpace(domain, element))
