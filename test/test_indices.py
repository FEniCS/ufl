import pytest
from utils import LagrangeElement

import ufl.algorithms
import ufl.classes
from ufl import (
    Argument,
    Coefficient,
    Cofunction,
    FunctionSpace,
    Mesh,
    TestFunction,
    TrialFunction,
    as_matrix,
    as_tensor,
    as_vector,
    cos,
    dx,
    exp,
    i,
    indices,
    interval,
    j,
    k,
    l,
    outer,
    sin,
    triangle,
)
from ufl.classes import ComponentTensor, FixedIndex, IndexSum, MultiIndex, Zero
from ufl.index_combination_utils import remove_indices

# TODO: add more expressions to test as many possible combinations of
# index notation as feasible...


def test_vector_indices(self):
    element = LagrangeElement(triangle, 1, (2,))
    domain = Mesh(LagrangeElement(triangle, 1, (2,)))
    space = FunctionSpace(domain, element)
    u = Argument(space, 2)
    f = Coefficient(space)
    u[i] * f[i] * dx
    u[j] * f[j] * dx


def test_tensor_indices(self):
    element = LagrangeElement(triangle, 1, (2, 2))
    domain = Mesh(LagrangeElement(triangle, 1, (2,)))
    space = FunctionSpace(domain, element)
    u = Argument(space, 2)
    f = Coefficient(space)
    u[i, j] * f[i, j] * dx
    u[j, i] * f[i, j] * dx
    u[j, i] * f[j, i] * dx
    with pytest.raises(BaseException):
        (u[i, i] + f[j, i]) * dx


def test_indexed_sum1(self):
    element = LagrangeElement(triangle, 1, (2,))
    domain = Mesh(LagrangeElement(triangle, 1, (2,)))
    space = FunctionSpace(domain, element)
    u = Argument(space, 2)
    f = Coefficient(space)
    a = u[i] + f[i]
    with pytest.raises(BaseException):
        a * dx


def test_indexed_sum2(self):
    element = LagrangeElement(triangle, 1, (2,))
    domain = Mesh(LagrangeElement(triangle, 1, (2,)))
    space = FunctionSpace(domain, element)
    v = Argument(space, 2)
    u = Argument(space, 3)
    f = Coefficient(space)
    a = u[j] + f[j] + v[j] + 2 * v[j] + exp(u[i] * u[i]) / 2 * f[j]
    with pytest.raises(BaseException):
        a * dx


def test_indexed_sum3(self):
    element = LagrangeElement(triangle, 1, (2,))
    domain = Mesh(LagrangeElement(triangle, 1, (2,)))
    space = FunctionSpace(domain, element)
    u = Argument(space, 2)
    f = Coefficient(space)
    with pytest.raises(BaseException):
        u[i] + f[j]


def test_indexed_function1(self):
    element = LagrangeElement(triangle, 1, (2,))
    domain = Mesh(LagrangeElement(triangle, 1, (2,)))
    space = FunctionSpace(domain, element)
    v = Argument(space, 2)
    u = Argument(space, 3)
    f = Coefficient(space)
    aarg = (u[i] + f[i]) * v[i]
    exp(aarg) * dx


def test_indexed_function2(self):
    element = LagrangeElement(triangle, 1, (2,))
    domain = Mesh(LagrangeElement(triangle, 1, (2,)))
    space = FunctionSpace(domain, element)
    v = Argument(space, 2)
    u = Argument(space, 3)
    f = Coefficient(space)
    bfun = cos(f[0])
    left = u[i] + f[i]
    right = v[i] * bfun
    assert len(left.ufl_free_indices) == 1
    assert left.ufl_free_indices[0] == i.count()
    assert len(right.ufl_free_indices) == 1
    assert right.ufl_free_indices[0] == i.count()
    left * right * dx


def test_indexed_function3(self):
    element = LagrangeElement(triangle, 1, (2,))
    domain = Mesh(LagrangeElement(triangle, 1, (2,)))
    space = FunctionSpace(domain, element)
    Argument(space, 2)
    u = Argument(space, 3)
    f = Coefficient(space)
    with pytest.raises(BaseException):
        sin(u[i] + f[i]) * dx


def test_vector_from_indices(self):
    element = LagrangeElement(triangle, 1, (2,))
    domain = Mesh(LagrangeElement(triangle, 1, (2,)))
    space = FunctionSpace(domain, element)
    v = TestFunction(space)
    u = TrialFunction(space)

    # legal
    vv = as_vector(u[i], i)
    uu = as_vector(v[j], j)
    w = v + u
    ww = vv + uu
    assert len(vv.ufl_shape) == 1
    assert len(uu.ufl_shape) == 1
    assert len(w.ufl_shape) == 1
    assert len(ww.ufl_shape) == 1


def test_matrix_from_indices(self):
    element = LagrangeElement(triangle, 1, (2,))
    domain = Mesh(LagrangeElement(triangle, 1, (2,)))
    space = FunctionSpace(domain, element)
    v = TestFunction(space)
    u = TrialFunction(space)

    A = as_matrix(u[i] * v[j], (i, j))
    B = as_matrix(v[k] * v[k] * u[i] * v[j], (j, i))
    C = A + A
    C = B + B
    D = A + B
    assert len(A.ufl_shape) == 2
    assert len(B.ufl_shape) == 2
    assert len(C.ufl_shape) == 2
    assert len(D.ufl_shape) == 2


def test_vector_from_list(self):
    element = LagrangeElement(triangle, 1, (2,))
    domain = Mesh(LagrangeElement(triangle, 1, (2,)))
    space = FunctionSpace(domain, element)
    v = TestFunction(space)
    u = TrialFunction(space)

    # create vector from list
    vv = as_vector([u[0], v[0]])
    ww = vv + vv
    assert len(vv.ufl_shape) == 1
    assert len(ww.ufl_shape) == 1


def test_matrix_from_list(self):
    element = LagrangeElement(triangle, 1, (2,))
    domain = Mesh(LagrangeElement(triangle, 1, (2,)))
    space = FunctionSpace(domain, element)
    v = TestFunction(space)
    u = TrialFunction(space)

    # create matrix from list
    A = as_matrix([[u[0], u[1]], [v[0], v[1]]])
    # create matrix from indices
    B = as_matrix((v[k] * v[k]) * u[i] * v[j], (j, i))
    # Test addition
    C = A + A
    C = B + B
    D = A + B
    assert len(A.ufl_shape) == 2
    assert len(B.ufl_shape) == 2
    assert len(C.ufl_shape) == 2
    assert len(D.ufl_shape) == 2


def test_tensor(self):
    element = LagrangeElement(triangle, 1, (2,))
    domain = Mesh(LagrangeElement(triangle, 1, (2,)))
    space = FunctionSpace(domain, element)
    v = TestFunction(space)
    u = TrialFunction(space)
    f = Coefficient(space)
    g = Coefficient(space)

    # define the components of a fourth order tensor
    Cijkl = u[i] * v[j] * f[k] * g[l]
    assert len(Cijkl.ufl_shape) == 0
    assert set(Cijkl.ufl_free_indices) == {i.count(), j.count(), k.count(), l.count()}

    # make it a tensor
    C = as_tensor(Cijkl, (i, j, k, l))
    assert len(C.ufl_shape) == 4
    self.assertSameIndices(C, ())

    # get sub-matrix
    A = C[:, :, 0, 0]
    assert len(A.ufl_shape) == 2
    self.assertSameIndices(A, ())
    A = C[:, :, i, j]
    assert len(A.ufl_shape) == 2
    assert set(A.ufl_free_indices) == {i.count(), j.count()}

    # legal?
    vv = as_vector([u[i], v[i]])
    f[i] * vv  # this is well defined: ww = sum_i <f_i*u_i, f_i*v_i>

    # illegal
    with pytest.raises(BaseException):
        as_vector([u[i], v[j]])

    # illegal
    with pytest.raises(BaseException):
        as_matrix([[u[0], u[1]], [v[0]]])


def test_indexed(self):
    element = LagrangeElement(triangle, 1, (2,))
    domain = Mesh(LagrangeElement(triangle, 1, (2,)))
    space = FunctionSpace(domain, element)
    v = TestFunction(space)
    u = TrialFunction(space)
    Coefficient(space)
    i, j, _k, _l = indices(4)

    a = v[i]
    self.assertSameIndices(a, (i,))

    a = outer(v, u)[i, j]
    self.assertSameIndices(a, (i, j))

    a = outer(v, u)[i, i]
    self.assertSameIndices(a, ())
    self.assertIsInstance(a, IndexSum)


def test_spatial_derivative(self):
    cell = triangle
    element = LagrangeElement(cell, 1, (2,))
    domain = Mesh(LagrangeElement(cell, 1, (2,)))
    space = FunctionSpace(domain, element)
    v = TestFunction(space)
    u = TrialFunction(space)
    i, j, _k, _l = indices(4)
    d = 2

    a = v[i].dx(i)
    self.assertSameIndices(a, ())
    self.assertIsInstance(a, IndexSum)
    assert a.ufl_shape == ()

    a = v[i].dx(j)
    self.assertSameIndices(a, (i, j))
    self.assertNotIsInstance(a, IndexSum)
    assert a.ufl_shape == ()

    a = (v[i] * u[j]).dx(i, j)
    self.assertSameIndices(a, ())
    self.assertIsInstance(a, IndexSum)
    assert a.ufl_shape == ()

    a = v.dx(i, j)
    # self.assertSameIndices(a, (i,j))
    assert set(a.ufl_free_indices) == {j.count(), i.count()}
    self.assertNotIsInstance(a, IndexSum)
    assert a.ufl_shape == (d,)

    a = v[i].dx(0)
    self.assertSameIndices(a, (i,))
    self.assertNotIsInstance(a, IndexSum)
    assert a.ufl_shape == ()

    a = (v[i] * u[j]).dx(0, 1)
    assert set(a.ufl_free_indices) == {i.count(), j.count()}
    self.assertNotIsInstance(a, IndexSum)
    assert a.ufl_shape == ()

    a = v.dx(i)[i]
    self.assertSameIndices(a, ())
    self.assertIsInstance(a, IndexSum)
    assert a.ufl_shape == ()


def test_renumbering(self):
    """Test that kernels with common integral data, but different index numbering,
    are correctly renumbered."""
    cell = interval
    mesh = Mesh(LagrangeElement(cell, 1, (2,)))
    V = FunctionSpace(mesh, LagrangeElement(cell, 1, (2,)))
    v = TestFunction(V)
    u = TrialFunction(V)
    i = indices(1)
    a0 = u[i].dx(0) * v[i].dx(0) * ufl.dx(1)
    a1 = (
        u[i].dx(0)
        * v[i].dx(0)
        * ufl.dx(
            (
                2,
                3,
            )
        )
    )
    form_data = ufl.algorithms.compute_form_data(
        a0 + a1,
        do_apply_function_pullbacks=True,
        do_apply_integral_scaling=True,
        do_apply_geometry_lowering=True,
        preserve_geometry_types=(ufl.classes.Jacobian,),
        do_apply_restrictions=True,
        do_append_everywhere_integrals=False,
    )

    assert len(form_data.integral_data) == 1


def test_renumber_indices_assigns_numbers_in_operand_order():
    """Test that index numbering follows forward operand traversal."""
    element = LagrangeElement(interval, 1, (1,))
    mesh = Mesh(LagrangeElement(interval, 1, (1,)))
    V = FunctionSpace(mesh, element)
    v = TestFunction(V)
    u = TrialFunction(V)
    i, j = indices(2)

    renumbered = ufl.algorithms.renumbering.renumber_indices(u[i] * v[j])
    first_index = renumbered.ufl_operands[0].ufl_operands[1].indices()[0]
    second_index = renumbered.ufl_operands[1].ufl_operands[1].indices()[0]

    assert first_index.count() == 0
    assert second_index.count() == 1


def test_renumber_indices_accepts_cofunctions():
    """Test renumbering a cofunction and a sum containing a form."""
    element = LagrangeElement(interval, 1, (1,))
    mesh = Mesh(LagrangeElement(interval, 1, (1,)))
    V = FunctionSpace(mesh, element)
    cofunction = Cofunction(V.dual())
    v = TestFunction(V)
    u = TrialFunction(V)
    i = indices(1)[0]
    form = u[i] * v[i] * ufl.dx

    assert ufl.algorithms.renumbering.renumber_indices(cofunction) is cofunction

    result = ufl.algorithms.renumbering.renumber_indices(cofunction + form)
    assert any(component is cofunction for component in result.components())
    renumbered_form = next(
        component for component in result.components() if type(component) is type(form)
    )
    assert renumbered_form == ufl.algorithms.renumbering.renumber_indices(form)


def test_remove_no_indices():
    assert remove_indices((1, 4), (2, 3), ()) == ((1, 4), (2, 3), ())

    domain = Mesh(LagrangeElement(triangle, 1, (2,)))
    v = Coefficient(FunctionSpace(domain, LagrangeElement(triangle, 1, (2,))))
    A = ComponentTensor(2 * v[i], MultiIndex(()))
    assert A.ufl_shape == ()
    assert A.ufl_free_indices == (i.count(),)
    assert A.ufl_index_dimensions == (2,)


def test_fixed_index_is_not_a_free_index():
    domain = Mesh(LagrangeElement(triangle, 1, (2,)))
    v = Coefficient(FunctionSpace(domain, LagrangeElement(triangle, 1, (2,))))
    fixed = MultiIndex((FixedIndex(0),))
    zero = Zero((), (i.count(),), (2,))

    # Sum over a fixed index: plain summand, product and zero
    for summand in (v[i], 2 * v[i], zero):
        with pytest.raises(ValueError, match="free Index"):
            IndexSum(summand, fixed)

    for expression in (v[i], zero):
        with pytest.raises(ValueError, match="sequence of Index objects"):
            ComponentTensor(expression, fixed)
