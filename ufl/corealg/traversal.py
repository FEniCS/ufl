"""Various expression traversal utilities.

The algorithms here are non-recursive, which is faster than recursion
by a factor of 10 or so because of the function call overhead.
"""

# Copyright (C) 2008-2016 Martin Sandve Alnæs
#
# This file is part of UFL (https://www.fenicsproject.org)
#
# SPDX-License-Identifier:    LGPL-3.0-or-later
#
# Modified by Massimiliano Leoni, 2016

from __future__ import annotations

import collections.abc
import typing

import ufl  # For annotations only: importing ufl.BaseForm here would be circular.
from ufl.core.expr import Expr
from ufl.core.terminal import Terminal

# The operands of an expression are expressions, so a traversal that starts at an ``Expr`` only
# visits ``Expr`` nodes. One that starts at a ``BaseForm`` visits both forms and expressions.
# The overloads of the traversals below state this.


@typing.overload
def pre_traversal(expr: Expr) -> collections.abc.Iterator[Expr]: ...


@typing.overload
def pre_traversal(expr: Expr | ufl.BaseForm) -> collections.abc.Iterator[Expr | ufl.BaseForm]: ...


def pre_traversal(expr: Expr | ufl.BaseForm) -> collections.abc.Iterator[Expr | ufl.BaseForm]:
    """Yield ``o`` for each tree node ``o`` in *expr*, parent before child."""
    lifo = [expr]
    while lifo:
        expr = lifo.pop()
        yield expr
        for op in expr.ufl_operands:
            lifo.append(op)


@typing.overload
def post_traversal(expr: Expr) -> collections.abc.Iterator[Expr]: ...


@typing.overload
def post_traversal(expr: Expr | ufl.BaseForm) -> collections.abc.Iterator[Expr | ufl.BaseForm]: ...


def post_traversal(expr: Expr | ufl.BaseForm) -> collections.abc.Iterator[Expr | ufl.BaseForm]:
    """Yield ``o`` for each node ``o`` in *expr*, child before parent."""
    lifo: list[tuple[Expr | ufl.BaseForm, list[Expr | ufl.BaseForm | None]]] = [
        (expr, list(reversed(expr.ufl_operands)))
    ]
    while lifo:
        expr, deps = lifo[-1]
        for i, dep in enumerate(deps):
            if dep is not None:
                lifo.append((dep, list(reversed(dep.ufl_operands))))
                deps[i] = None
                break
        else:
            yield expr
            lifo.pop()


@typing.overload
def unique_pre_traversal(
    expr: Expr, visited: set[Expr] | None = None
) -> collections.abc.Iterator[Expr]: ...


@typing.overload
def unique_pre_traversal(
    expr: Expr | ufl.BaseForm, visited: set[Expr | ufl.BaseForm] | None = None
) -> collections.abc.Iterator[Expr | ufl.BaseForm]: ...


def unique_pre_traversal(
    expr: Expr | ufl.BaseForm, visited: set[typing.Any] | None = None
) -> collections.abc.Iterator[Expr | ufl.BaseForm]:
    """Yield ``o`` for each tree node ``o`` in *expr*, parent before child.

    This version only visits each node once.
    """
    if visited is None:
        visited = set()
    lifo = [expr]
    visited.add(expr)

    while lifo:
        expr = lifo.pop()
        yield expr
        for op in expr.ufl_operands:
            if op not in visited:
                lifo.append(op)
                visited.add(op)


@typing.overload
def unique_post_traversal(
    expr: Expr, visited: set[Expr] | None = None
) -> collections.abc.Iterator[Expr]: ...


@typing.overload
def unique_post_traversal(
    expr: Expr | ufl.BaseForm, visited: set[Expr | ufl.BaseForm] | None = None
) -> collections.abc.Iterator[Expr | ufl.BaseForm]: ...


def unique_post_traversal(
    expr: Expr | ufl.BaseForm, visited: set[typing.Any] | None = None
) -> collections.abc.Iterator[Expr | ufl.BaseForm]:
    """Yield ``o`` for each node ``o`` in *expr*, child before parent.

    Never visit a node twice.
    """
    lifo: list[tuple[Expr | ufl.BaseForm, list[Expr | ufl.BaseForm | None]]] = [
        (expr, list(expr.ufl_operands))
    ]
    if visited is None:
        visited = set()
    visited.add(expr)
    while lifo:
        expr, deps = lifo[-1]
        for i, dep in enumerate(deps):
            if dep is not None and dep not in visited:
                lifo.append((dep, list(dep.ufl_operands)))
                deps[i] = None
                break
        else:
            yield expr
            visited.add(expr)
            lifo.pop()


@typing.overload
def cutoff_unique_post_traversal(
    expr: Expr, cutofftypes: collections.abc.Sequence[bool], visited: set[Expr] | None = None
) -> collections.abc.Iterator[Expr]: ...


@typing.overload
def cutoff_unique_post_traversal(
    expr: Expr | ufl.BaseForm,
    cutofftypes: collections.abc.Sequence[bool],
    visited: set[Expr | ufl.BaseForm] | None = None,
) -> collections.abc.Iterator[Expr | ufl.BaseForm]: ...


def cutoff_unique_post_traversal(
    expr: Expr | ufl.BaseForm,
    cutofftypes: collections.abc.Sequence[bool],
    visited: set[typing.Any] | None = None,
) -> collections.abc.Iterator[Expr | ufl.BaseForm]:
    """Yield ``o`` for each node ``o`` in *expr*, child before parent.

    Never visit a node twice.
    """
    lifo: list[tuple[Expr | ufl.BaseForm, list[Expr | ufl.BaseForm | None]]] = [
        (expr, list(reversed(expr.ufl_operands)))
    ]
    if visited is None:
        visited = set()
    while lifo:
        expr, deps = lifo[-1]
        if cutofftypes[expr._ufl_typecode_]:
            yield expr
            visited.add(expr)
            lifo.pop()
        else:
            for i, dep in enumerate(deps):
                if dep is not None and dep not in visited:
                    lifo.append((dep, list(reversed(dep.ufl_operands))))
                    deps[i] = None
                    break
            else:
                yield expr
                visited.add(expr)
                lifo.pop()


# A node that is a leaf (``_ufl_is_terminal_``) is a ``Terminal`` if it is an expression, and a
# ``BaseForm`` otherwise. The type checker cannot derive this from the flag, so the overloads
# state it.
@typing.overload
def traverse_terminals(expr: Expr) -> collections.abc.Iterator[Terminal]: ...


@typing.overload
def traverse_terminals(
    expr: Expr | ufl.BaseForm,
) -> collections.abc.Iterator[Terminal | ufl.BaseForm]: ...


def traverse_terminals(expr: Expr | ufl.BaseForm) -> collections.abc.Iterator[Expr | ufl.BaseForm]:
    """Traverse terminals."""
    for op in pre_traversal(expr):
        if op._ufl_is_terminal_:
            yield op


@typing.overload
def traverse_unique_terminals(
    expr: Expr, visited: set[Expr] | None = None
) -> collections.abc.Iterator[Terminal]: ...


@typing.overload
def traverse_unique_terminals(
    expr: Expr | ufl.BaseForm, visited: set[Expr | ufl.BaseForm] | None = None
) -> collections.abc.Iterator[Terminal | ufl.BaseForm]: ...


def traverse_unique_terminals(
    expr: Expr | ufl.BaseForm, visited: set[typing.Any] | None = None
) -> collections.abc.Iterator[Expr | ufl.BaseForm]:
    """Traverse unique terminals."""
    for op in unique_pre_traversal(expr, visited=visited):
        if op._ufl_is_terminal_:
            yield op
