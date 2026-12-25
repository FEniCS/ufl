"""Representation of the reference value of a function."""
# Copyright (C) 2008-2016 Martin Sandve Alnæs
#
# This file is part of UFL (https://www.fenicsproject.org)
#
# SPDX-License-Identifier:    LGPL-3.0-or-later

from ufl.core.interpolate import Interpolate
from ufl.core.operator import Operator
from ufl.core.terminal import FormArgument
from ufl.core.ufl_type import ufl_type


@ufl_type
class ReferenceValue(Operator):
    """Representation of the reference cell value of a finite element field."""

    ufl_free_indices = ()
    ufl_index_dimensions = ()
    _ufl_is_terminal_modifier_ = True
    _ufl_is_in_reference_frame_ = True
    __slots__ = ()
    ufl_operands: tuple[FormArgument | Interpolate]

    def __init__(self, f: FormArgument | Interpolate) -> None:
        """Initialise."""
        if not isinstance(f, FormArgument | Interpolate):
            raise ValueError("Can only take reference value of finite element fields.")
        Operator.__init__(self, (f,))

    @property
    def ufl_shape(self):
        """Get the UFL shape."""
        return self.ufl_operands[0].ufl_element().reference_value_shape

    def evaluate(self, x, mapping, component, index_values, derivatives=()):
        """Get child from mapping and return the component asked for."""
        raise NotImplementedError()

    def __str__(self):
        """Format as a string."""
        return f"reference_value({self.ufl_operands[0]})"
