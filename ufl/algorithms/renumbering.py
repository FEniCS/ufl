"""Algorithms for renumbering of counted objects, currently variables and indices."""
# Copyright (C) 2008-2024 Martin Sandve Alnæs, Anders Logg, Jørgen S. Dokken and Lawrence Mitchell
#
# This file is part of UFL (https://www.fenicsproject.org)
#
# SPDX-License-Identifier:    LGPL-3.0-or-later

from collections import defaultdict
from functools import singledispatchmethod
from itertools import count as _count
from typing import overload

import ufl.classes
from ufl.algorithms.map_integrands import map_integrands
from ufl.core.multiindex import Index
from ufl.corealg.dag_traverser import DAGTraverser


class IndexRelabeller(DAGTraverser[ufl.classes.Expr | ufl.classes.BaseForm]):
    """Renumber indices to have a consistent index numbering starting from 0."""

    def __init__(self) -> None:
        """Initialize index relabeller with a zero count."""
        super().__init__()
        count = _count()
        self.index_cache: defaultdict[Index, Index] = defaultdict(lambda: Index(next(count)))

    @singledispatchmethod
    def process(
        self, o: ufl.classes.Expr | ufl.classes.BaseForm
    ) -> ufl.classes.Expr | ufl.classes.BaseForm:
        """Process ``o``."""
        return super().process(o)

    @process.register
    def _(
        self, o: ufl.classes.Expr | ufl.classes.BaseForm
    ) -> ufl.classes.Expr | ufl.classes.BaseForm:
        return self.reuse_if_untouched(o)

    @process.register
    def _(self, o: ufl.classes.MultiIndex) -> ufl.classes.MultiIndex:
        """Apply to multi-indices."""
        return type(o)(
            tuple(self.index_cache[i] if isinstance(i, Index) else i for i in o.indices())
        )

    @process.register
    def _(self, o: ufl.classes.Zero) -> ufl.classes.Zero:
        """Apply to zero."""
        fi = o.ufl_free_indices
        fid = o.ufl_index_dimensions
        new_indices = [self.index_cache[Index(i)].count() for i in fi]
        if fi == () and fid == ():
            return o
        new_fi, new_fid = zip(*sorted(zip(new_indices, fid), key=lambda x: x[0]))
        return type(o)(o.ufl_shape, tuple(new_fi), tuple(new_fid))


@overload
def renumber_indices(form: ufl.classes.Form) -> ufl.classes.Form: ...


@overload
def renumber_indices(form: ufl.classes.Integral) -> ufl.classes.Integral: ...


@overload
def renumber_indices(form: ufl.classes.Expr) -> ufl.classes.Expr: ...


@overload
def renumber_indices(form: ufl.classes.BaseForm) -> ufl.classes.BaseForm | ufl.classes.Expr: ...


def renumber_indices(
    form: ufl.classes.Expr | ufl.classes.BaseForm | ufl.classes.Integral,
) -> ufl.classes.Expr | ufl.classes.BaseForm | ufl.classes.Integral:
    """Renumber indices to have a consistent index numbering starting from 0.

    This is useful to avoid multiple kernels for the same integrand,
    but with different subdomain ids.

    Args:
        form: A UFL form, integral or expression.

    Returns:
        A new form, integral or expression with renumbered indices.
    """
    reindexer = IndexRelabeller()
    return map_integrands(reindexer, form)
