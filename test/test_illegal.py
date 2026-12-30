import pytest
from utils import LagrangeElement

from ufl import (
    Argument,
    Coefficient,
    Constant,
    FunctionSpace,
    Mesh,
    as_ufl,
    bessel_I,
    bessel_J,
    bessel_K,
    bessel_Y,
    triangle,
)
from ufl.classes import FloatValue, IntValue, Zero

# TODO: Add more illegal expressions to check!


@pytest.fixture
def selement():
    return LagrangeElement(triangle, 1)


@pytest.fixture
def velement():
    return LagrangeElement(triangle, 1, (2,))


@pytest.fixture
def domain():
    return Mesh(LagrangeElement(triangle, 1, (2,)))


@pytest.fixture
def sspace(domain, selement):
    return FunctionSpace(domain, selement)


@pytest.fixture
def vspace(domain, velement):
    return FunctionSpace(domain, velement)


@pytest.fixture
def a(sspace):
    return Argument(sspace, 2)


@pytest.fixture
def b(sspace):
    return Argument(sspace, 3)


@pytest.fixture
def v(vspace):
    return Argument(vspace, 4)


@pytest.fixture
def u(vspace):
    return Argument(vspace, 5)


@pytest.fixture
def f(sspace):
    return Coefficient(sspace)


@pytest.fixture
def g(sspace):
    return Coefficient(sspace)


@pytest.fixture
def vf(vspace):
    return Coefficient(vspace)


@pytest.fixture
def vg(vspace):
    return Coefficient(vspace)


def test_mul_v_u(v, u):
    with pytest.raises(BaseException):
        v * u


def test_mul_vf_u(vf, u):
    with pytest.raises(BaseException):
        vf * u


def test_mul_vf_vg(vf, vg):
    with pytest.raises(BaseException):
        vf * vg


def test_add_a_v(a, v):
    with pytest.raises(BaseException):
        a + v


def test_add_vf_b(vf, b):
    with pytest.raises(BaseException):
        vf + b


def test_add_vectorexpr_b(vg, v, u, vf, b):
    tmp = vg + v + u + vf
    with pytest.raises(BaseException):
        tmp + b


@pytest.mark.parametrize("bessel", [bessel_I, bessel_J, bessel_K, bessel_Y])
def test_bessel_order_must_be_a_real_number(bessel, domain, f):
    # The order is stored as an int literal if it is integral, else as a float literal.
    for nu, order in ((0, Zero()), (1, IntValue(1)), (2.0, IntValue(2)), (1.5, FloatValue(1.5))):
        assert bessel(nu, f).ufl_operands[0] == order
        assert bessel(as_ufl(nu), f).ufl_operands[0] == order

    for nu in (1 + 2j, f, Constant(domain)):
        with pytest.raises(ValueError, match="Expecting a real number for nu"):
            bessel(nu, f)
