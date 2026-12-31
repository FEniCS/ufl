__authors__ = "David Ham"
__date__ = "2014-03-04"

from math import inf

import pytest
from utils import FiniteElement, LagrangeElement, MixedElement

from ufl import (
    H1,
    H2,
    L2,
    Coefficient,
    FunctionSpace,
    H1Curl,
    H1Div,
    HCurl,
    HDiv,
    HGradCurl,
    HInf,
    Mesh,
    MeshSequence,
    SpatialCoordinate,
    as_vector,
    curl,
    div,
    exterior_derivative,
    grad,
    i,
    split,
    tetrahedron,
    triangle,
    zero,
)
from ufl.pullback import (
    contravariant_piola,
    covariant_piola,
    double_contravariant_piola,
    identity_pullback,
)
from ufl.sobolevspace import (
    DirectionalSobolevSpace,
    SobolevSpace,  # noqa: F401
)

# Construct directional Sobolev spaces, with varying smoothness in
# spatial coordinates
H0dx0dy = DirectionalSobolevSpace((0, 0))
H1dx1dy = DirectionalSobolevSpace((1, 1))
H2dx2dy = DirectionalSobolevSpace((2, 2))
Hinfdxinfdy = DirectionalSobolevSpace((inf, inf))
H1dx = DirectionalSobolevSpace((1, 0))
H1dy = DirectionalSobolevSpace((0, 1))
H000 = DirectionalSobolevSpace((0, 0, 0))
H1dz = DirectionalSobolevSpace((0, 0, 1))
H1dh = DirectionalSobolevSpace((1, 1, 0))
H2dhH1dz = DirectionalSobolevSpace((2, 2, 1))

# TODO: Add construction of all elements with periodic table notation here.


def test_inclusion():
    assert H2 < H1  # Inclusion
    assert not H2 > H1  # Not included
    assert HDiv <= HDiv  # Reflexivity
    assert H2 < L2  # Transitivity
    assert H1 > H2
    assert L2 > H1


def test_hgradcurl_inclusion():
    assert H1Curl < HGradCurl < HCurl < L2
    assert H2 < HGradCurl
    assert not H1 <= HGradCurl
    assert not HGradCurl <= H1
    assert not HDiv <= HGradCurl
    assert H2dx2dy <= HGradCurl
    assert not H1dx1dy <= HGradCurl


def test_directional_space_relations():
    assert H0dx0dy == L2
    assert H1dx1dy == H1
    assert H2dx2dy == H2
    assert H000 == L2
    assert H000 != H0dx0dy
    assert H1dz < H000
    assert H1dh < H000
    assert H2dhH1dz < H000
    assert not H000 <= H1
    assert not H000 <= HDiv
    assert H1dx1dy <= HDiv
    assert H1dx1dy <= HCurl
    assert H2dx2dy <= H1dx1dy
    assert H2dhH1dz < H1
    assert Hinfdxinfdy <= HInf
    assert Hinfdxinfdy < H2dx2dy
    assert H1dz > H2dhH1dz
    assert H1dh < L2
    assert H1dz < L2
    assert L2 > H1dx
    assert L2 > H1dy
    assert not H1dh <= HDiv
    assert not H1dh <= HCurl


def test_repr():
    assert eval(repr(H2)) == H2


@pytest.mark.skip(reason="Containment of mixed elements in Sobolev spaces is not defined")
def test_contains_mixed():
    pass


def test_contains_l2():
    l2_elements = [
        FiniteElement("Discontinuous Lagrange", triangle, 0, (), identity_pullback, L2),
        FiniteElement("Discontinuous Lagrange", triangle, 1, (), identity_pullback, L2),
        FiniteElement("Discontinuous Lagrange", triangle, 2, (), identity_pullback, L2),
    ]
    for l2_element in l2_elements:
        assert l2_element in L2
        assert l2_element in H0dx0dy
        assert l2_element not in H1
        assert l2_element not in H1dx1dy
        assert l2_element not in HCurl
        assert l2_element not in HDiv
        assert l2_element not in H2
        assert l2_element not in H2dx2dy


def test_contains_h1():
    h1_elements = [
        # Standard Lagrange elements:
        LagrangeElement(triangle, 1),
        LagrangeElement(triangle, 2),
        # Some special elements:
        FiniteElement("MTW", triangle, 3, (2,), contravariant_piola, H1),
        FiniteElement("Hermite", triangle, 3, (), "custom", H1),
    ]
    for h1_element in h1_elements:
        assert h1_element in H1
        assert h1_element in H1dx1dy
        assert h1_element in HDiv
        assert h1_element in HCurl
        assert h1_element in L2
        assert h1_element in H0dx0dy
        assert h1_element not in H2
        assert h1_element not in H2dx2dy


def test_contains_h2():
    h2_elements = [
        FiniteElement("ARG", triangle, 5, (), "custom", H2),
        FiniteElement("MOR", triangle, 2, (), "custom", H2),
    ]
    for h2_element in h2_elements:
        assert h2_element in H2
        assert h2_element in H2dx2dy
        assert h2_element in H1
        assert h2_element in H1dx1dy
        assert h2_element in HDiv
        assert h2_element in HCurl
        assert h2_element in L2
        assert h2_element in H0dx0dy


def test_contains_hinf():
    hinf_elements = [FiniteElement("Real", triangle, 0, (), identity_pullback, HInf)]
    for hinf_element in hinf_elements:
        assert hinf_element in HInf
        assert hinf_element in H2
        assert hinf_element in H2dx2dy
        assert hinf_element in H1
        assert hinf_element in H1dx1dy
        assert hinf_element in HDiv
        assert hinf_element in HCurl
        assert hinf_element in L2
        assert hinf_element in H0dx0dy


def test_contains_hdiv():
    hdiv_elements = [
        FiniteElement("Raviart-Thomas", triangle, 1, (2,), contravariant_piola, HDiv),
        FiniteElement("BDM", triangle, 1, (2,), contravariant_piola, HDiv),
        FiniteElement("BDFM", triangle, 2, (2,), contravariant_piola, HDiv),
    ]
    for hdiv_element in hdiv_elements:
        assert hdiv_element in HDiv
        assert hdiv_element in L2
        assert hdiv_element in H0dx0dy
        assert hdiv_element not in H1
        assert hdiv_element not in H1dx1dy
        assert hdiv_element not in HCurl
        assert hdiv_element not in H2
        assert hdiv_element not in H2dx2dy


def test_contains_hcurl():
    hcurl_elements = [
        FiniteElement("N1curl", triangle, 1, (2,), covariant_piola, HCurl),
        FiniteElement("N2curl", triangle, 1, (2,), covariant_piola, HCurl),
    ]
    for hcurl_element in hcurl_elements:
        assert hcurl_element in HCurl
        assert hcurl_element in L2
        assert hcurl_element in H0dx0dy
        assert hcurl_element not in H1
        assert hcurl_element not in H1dx1dy
        assert hcurl_element not in HDiv
        assert hcurl_element not in H2
        assert hcurl_element not in H2dx2dy


def test_contains_hgradcurl():
    element = FiniteElement("HZZ", tetrahedron, 1, (3,), covariant_piola, HGradCurl)
    assert element in HGradCurl
    assert element in HCurl
    assert element in L2
    assert element not in H1
    assert element not in HDiv
    assert element not in H1Curl
    assert element not in H1dx1dy


def test_exterior_derivative_hgradcurl():
    # H1 -> H(grad curl) -> H1 -> L2: the exterior derivative on H(grad curl) is the curl.
    mesh = Mesh(LagrangeElement(tetrahedron, 1, (3,)))
    element = FiniteElement("HZZ", tetrahedron, 1, (3,), covariant_piola, HGradCurl)
    u = Coefficient(FunctionSpace(mesh, element))
    assert exterior_derivative(u) == curl(u)


def test_exterior_derivative_smooth_spaces():
    # H2 -> H1(curl) -> H1 -> L2 and the H1(div) spaces use the operator of their complex.
    mesh = Mesh(LagrangeElement(tetrahedron, 1, (3,)))

    def coefficient(shape, pullback, space):
        element = FiniteElement("X", tetrahedron, 1, shape, pullback, space)
        return Coefficient(FunctionSpace(mesh, element))

    u = coefficient((), identity_pullback, H2)
    assert exterior_derivative(u) == grad(u)
    u = coefficient((3,), covariant_piola, H1Curl)
    assert exterior_derivative(u) == curl(u)
    u = coefficient((3,), contravariant_piola, H1Div)
    assert exterior_derivative(u) == div(u)


def test_exterior_derivative_l2():
    # L2 ends the complex, so the exterior derivative vanishes and keeps the shape of the argument.
    mesh = Mesh(LagrangeElement(tetrahedron, 1, (3,)))
    for shape in [(), (3,)]:
        element = FiniteElement("DG", tetrahedron, 0, shape, identity_pullback, L2)
        u = Coefficient(FunctionSpace(mesh, element))
        assert exterior_derivative(u) == zero(shape)


def test_exterior_derivative_split():
    """Each piece of a mixed function uses the Sobolev space of its own sub element."""
    mesh = Mesh(LagrangeElement(triangle, 1, (2,)))
    p1 = LagrangeElement(triangle, 1)
    dg = FiniteElement("DG", triangle, 0, (), identity_pullback, L2)
    rt = FiniteElement("RT", triangle, 1, (2,), contravariant_piola, HDiv)
    ned = FiniteElement("N1curl", triangle, 1, (2,), covariant_piola, HCurl)
    expected = {p1: grad, dg: lambda f: zero(f.ufl_shape), rt: div, ned: curl}
    for elements in ([rt, p1, dg], [dg, p1, rt], [p1, ned, rt], [rt, rt, dg]):
        w = Coefficient(FunctionSpace(mesh, MixedElement(elements)))
        for element, piece in zip(elements, split(w), strict=True):
            assert exterior_derivative(piece) == expected[element](piece)

    # Nested mixed element
    w = Coefficient(FunctionSpace(mesh, MixedElement([p1, MixedElement([dg, rt])])))
    assert exterior_derivative(w[1]) == zero()
    piece = as_vector([w[2], w[3]])
    assert exterior_derivative(piece) == div(piece)


@pytest.mark.parametrize("space, d", [(H1, grad), (H2, grad), (L2, lambda f: zero(f.ufl_shape))])
def test_exterior_derivative_scalar_forms(space, d):
    """A function in L2, H1 or H2 is a form in each component, so any of them have a derivative."""
    mesh = Mesh(LagrangeElement(triangle, 1, (2,)))

    def coefficient(shape, sub_elements=()):
        element = FiniteElement("X", triangle, 1, shape, identity_pullback, space, sub_elements)
        return Coefficient(FunctionSpace(mesh, element))

    x = coefficient(()).ufl_element()
    for u in (coefficient((3,)), coefficient((3,), [x] * 3)):
        for f in (u, u[0], u[2], as_vector([u[0], u[1]]), as_vector([u[2], u[0]])):
            assert exterior_derivative(f) == d(f)
        f = as_vector([u[1], coefficient(())])
        assert exterior_derivative(f) == d(f)
    for t in (coefficient((2, 2)), coefficient((2, 2), [x] * 4)):
        for f in (t, t[0, 1], t[1, :]):
            assert exterior_derivative(f) == d(f)


def test_exterior_derivative_mesh_sequence():
    """Each piece of a mixed function on a mesh sequence is on the mesh of its own sub element."""
    meshes = [Mesh(LagrangeElement(triangle, 1, (2,)), ufl_id=k) for k in (100, 101)]
    rt = FiniteElement("RT", triangle, 1, (2,), contravariant_piola, HDiv)
    element = MixedElement([rt, LagrangeElement(triangle, 1)], make_cell_sequence=True)
    u, p = split(Coefficient(FunctionSpace(MeshSequence(meshes), element)))
    assert exterior_derivative(u) == div(u)
    assert exterior_derivative(p) == grad(p)


def test_exterior_derivative_tensor_valued_hdiv():
    """Each row of a tensor-valued H(div) function is a form, so the derivative acts on the rows."""
    mesh = Mesh(LagrangeElement(triangle, 1, (2,)))
    rt = FiniteElement("RT", triangle, 1, (2,), contravariant_piola, HDiv)
    stress = FiniteElement("AWc", triangle, 2, (2, 2), double_contravariant_piola, HDiv)
    rows = FiniteElement("RTxRT", triangle, 1, (2, 2), contravariant_piola, HDiv, [rt, rt])
    for element in (stress, rows):
        sigma = Coefficient(FunctionSpace(mesh, element))
        assert sigma.ufl_shape == (2, 2)
        assert exterior_derivative(sigma) == div(sigma)

    w = Coefficient(FunctionSpace(mesh, MixedElement([stress, LagrangeElement(triangle, 1)])))
    sigma = split(w)[0]
    assert sigma.ufl_shape == (2, 2)
    assert exterior_derivative(sigma) == div(sigma)


def test_exterior_derivative_undefined():
    """A part of a vector-valued form, or a mix of forms, has no exterior derivative."""
    mesh = Mesh(LagrangeElement(triangle, 1, (2,)))
    rt = FiniteElement("RT", triangle, 1, (2,), contravariant_piola, HDiv)
    dg = FiniteElement("DG", triangle, 0, (), identity_pullback, L2)
    w = Coefficient(FunctionSpace(mesh, MixedElement([rt, rt, dg])))
    nested = Coefficient(FunctionSpace(mesh, MixedElement([MixedElement([dg, rt]), dg])))
    u = Coefficient(FunctionSpace(mesh, LagrangeElement(triangle, 1, (3,))))
    p = Coefficient(FunctionSpace(mesh, MixedElement([LagrangeElement(triangle, 1), dg])))
    for f in (
        w,
        p,
        w[0],
        w[1],
        as_vector([w[1], w[2]]),
        as_vector([w[3], w[4]]),
        as_vector([w[1], w[0]]),
        as_vector([nested[2], nested[3]]),
        as_vector([nested[1], w[1]]),
        as_vector([u[0], w[1]]),
        as_vector([u[0], w[4]]),
        as_vector([2 * w[0], w[1]]),
        as_vector([w[0], 1]),
        (w + w)[4],
        2 * w,
        w[i],
        SpatialCoordinate(mesh),
    ):
        with pytest.raises(ValueError, match="Unable to determine element"):
            exterior_derivative(f)


def test_incomparable_spaces():
    for a, b in [(HDiv, HCurl), (HCurl, HDiv), (H1dx, H1dy), (H1dy, H1dx)]:
        assert not a < b
        assert not a <= b
        assert not a > b
        assert not a >= b
    assert not DirectionalSobolevSpace((2, 0)) < H1


def test_named_space_compared_with_directional_space():
    assert H2 < DirectionalSobolevSpace((1, 1))
    assert HDiv < DirectionalSobolevSpace((0, 0))
    assert not L2 < DirectionalSobolevSpace((0, 0))
    assert L2 <= DirectionalSobolevSpace((0, 0))
    assert not HDiv < DirectionalSobolevSpace((1, 0))
    assert DirectionalSobolevSpace((1, 1)) > H2


def test_mixed_incomparable_spaces():
    rt = FiniteElement("Raviart-Thomas", triangle, 1, (2,), contravariant_piola, HDiv)
    n1curl = FiniteElement("N1curl", triangle, 1, (2,), covariant_piola, HCurl)
    for elements in ([rt, n1curl], [n1curl, rt]):
        mixed = MixedElement(elements)
        assert mixed.sobolev_space == L2
        assert mixed not in HDiv
        assert mixed not in HCurl


def test_unknown_directional_comparison():
    from ufl import HEin

    with pytest.raises(NotImplementedError):
        DirectionalSobolevSpace((1, 1)) < HEin
