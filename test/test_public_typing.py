"""Check which names a type checker sees after a plain ``import ufl``.

The annotations are checked by ``mypy test/``. Mypy decides per importing file
which submodules are attributes of a package, so this file must not import
anything from UFL other than ``import ufl``.
"""

import ufl


def check_expr(
    a: ufl.Expr,
    b: ufl.core.expr.Expr,
    c: ufl.core.terminal.Terminal,
    d: ufl.core.operator.Operator,
    e: ufl.core.multiindex.MultiIndex,
) -> None:
    pass


def test_expr_is_exported():
    assert ufl.Expr is ufl.core.expr.Expr
    assert "Expr" in ufl.__all__


def test_core_submodules_are_attributes():
    for name in ufl.core.__all__:
        assert hasattr(ufl.core, name)
