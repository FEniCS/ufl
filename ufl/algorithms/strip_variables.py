"""Algorithm for stripping variables from an expression."""

# Copyright (C) 2008-2016 Martin Sandve Alnæs and Anders Logg
#
# This file is part of UFL (https://www.fenicsproject.org)
#
# SPDX-License-Identifier:    LGPL-3.0-or-later

from functools import singledispatchmethod

from ufl.algorithms.map_integrands import map_integrands
from ufl.core.expr import Expr
from ufl.corealg.dag_traverser import DAGTraverser
from ufl.form import BaseForm
from ufl.variable import Variable

__all__ = ["VariableStripper", "strip_variables"]


class VariableStripper(DAGTraverser):
    """Replace each Variable with the expression it represents."""

    @singledispatchmethod
    def process(self, o: Expr) -> Expr:
        """Strip the variables from ``o``."""
        return super().process(o)

    @process.register(Expr)
    def _(self, o: Expr) -> Expr:
        """Strip the variables from the operands of ``o``."""
        return self.reuse_if_untouched(o)

    @process.register(Variable)
    def _(self, o: Variable) -> Expr:
        """Replace a variable with its stripped expression."""
        expression, _ = o.ufl_operands
        return self(expression)


def strip_variables(e: Expr | BaseForm) -> Expr | BaseForm:
    """Replace all Variable instances with the expression they represent."""
    return map_integrands(VariableStripper(), e)
