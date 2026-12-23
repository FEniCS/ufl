"""UFL core.

The submodules imported here are attributes of ``ufl.core`` after a plain
``import ufl``, also for static type checkers.
``ufl.core.base_form_operator``, ``ufl.core.external_operator`` and
``ufl.core.interpolate`` depend on modules outside of ``ufl.core`` which in
turn import ``ufl.core``, so they can not be imported here.
"""

from ufl.core import compute_expr_hash, expr, multiindex, operator, terminal, ufl_id, ufl_type

__all__ = [
    "compute_expr_hash",
    "expr",
    "multiindex",
    "operator",
    "terminal",
    "ufl_id",
    "ufl_type",
]
