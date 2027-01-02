"""Tests for removing component tensors."""

from utils import LagrangeElement

from ufl import (
    Coefficient,
    FunctionSpace,
    Mesh,
    as_matrix,
    as_vector,
    conditional,
    dx,
    gt,
    indices,
    triangle,
)
from ufl.algorithms import compute_form_data
from ufl.algorithms.remove_component_tensors import IndexReplacer, remove_component_tensors
from ufl.classes import Index, Zero
from ufl.core.multiindex import FixedIndex


def test_index_replacer_handles_zero_without_free_indices():
    """Substituting a fixed index from a Zero leaves a scalar Zero."""
    index = Index()
    zero = Zero(shape=(), free_indices=(index.count(),), index_dimensions=(3,))

    result = IndexReplacer({index: FixedIndex(0)})(zero)

    assert result == Zero()


def test_remove_component_tensors_conditional_with_zero():
    """Fixing an index on a conditional with a Zero operand must not fail.

    Previously this raised ``ValueError: not enough values to unpack`` in
    ``IndexReplacer.zero``, because the Zero's only free index became fixed.
    """
    domain = Mesh(LagrangeElement(triangle, 1, (2,)))
    u = Coefficient(FunctionSpace(domain, LagrangeElement(triangle, 1, (2,))))
    (i,) = indices(1)
    # The conditional keeps its Zero operand, whose free index i becomes fixed
    expr = as_vector(conditional(gt(u[0], 0), 0 * u[i], u[i]), i)[0]
    assert remove_component_tensors(expr) == conditional(gt(u[0], 0), 0, u[0])


def test_remove_component_tensors_reused_summation_index():
    """An outer contraction must not capture an inner summation index."""
    M = as_matrix([[1, 2], [3, 4]])
    v = as_vector([5, 6])
    i, j = indices(2)
    z = as_vector(M[i, j] * v[j], i)
    expr = z[j] * z[j]
    # M*v = [17, 39], so its squared norm is 1810.
    assert expr(()) == 1810

    normalized = remove_component_tensors(expr)
    assert normalized.ufl_shape == ()
    assert normalized.ufl_free_indices == ()
    assert normalized(()) == 1810

    # M*v = [17, 39] against [7, 8]
    assert remove_component_tensors(z[j] * as_vector([7, 8])[j])(()) == 431

    domain = Mesh(LagrangeElement(triangle, 1, (2,)))
    data = compute_form_data(expr * dx(domain=domain), do_remove_component_tensors=True)
    assert data.preprocessed_form.integrals()[0].integrand()(()) == 1810


def test_index_replacer_bound_indices():
    """Bound indices are neither replaced nor allowed to capture a replacement."""
    M = as_matrix([[1, 2], [3, 4]])
    v = as_vector([5, 6])
    i, j, k = indices(3)

    # The inner sum over i is not affected by replacing the outer i.
    expr = as_vector(v[i] * (v[i] * v[i]), i)[0]
    assert remove_component_tensors(expr)(()) == 5 * 61

    # Only j is replaced in the inner sum over i, its bound i is kept.
    expr = as_matrix(v[i] * (M[j, i] * v[i]), (i, j))[0, 1]
    assert remove_component_tensors(expr)(()) == 5 * 39

    # Row i of M becomes row j, for a tensor whose bound index is already j.
    row = IndexReplacer({i: j})(as_vector(M[i, j], j))
    assert row.ufl_shape == (2,)
    assert row.ufl_free_indices == (j.count(),)
    assert as_matrix(row[k], (j, k))[1, 0](()) == 3

    # A sum without the replaced index is reused.
    S = v[j] * v[j]
    assert IndexReplacer({i: j})(S) is S
