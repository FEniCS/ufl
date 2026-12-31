"""Base class for dag traversers."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from functools import singledispatchmethod, wraps
from typing import Any, Generic, TypeVar, cast, overload

from ufl.classes import Expr
from ufl.form import BaseForm

__all__ = ["DAGTraverser", "VisitedCacheKey"]

VisitedCacheKey = tuple[Expr | BaseForm, tuple[tuple[str, Any], ...]]
"""Key of a ``visited_cache``: the node and the keyword arguments it was processed with."""

_R = TypeVar("_R")
_N = TypeVar("_N", Expr, BaseForm)
_T = TypeVar("_T")


class DAGTraverser(Generic[_T]):
    """Base class for DAG traversers.

    The type parameter is the type of the result of processing a node, for example
    ``DAGTraverser[Expr]`` for a traverser that maps expressions to expressions.

    Args:
        compress: If True, ``result_cache`` will be used.
        visited_cache: cache of intermediate results; expr -> r = self.process(expr, ...).
        result_cache: cache of result objects for memory reuse, r -> r.
        preserve_types: Types whose operators are preserved while their operands are transformed.
            Subclasses of these types are also preserved.

    """

    def __init__(
        self,
        compress: bool | None = True,
        visited_cache: dict[VisitedCacheKey, _T] | None = None,
        result_cache: dict[_T, _T] | None = None,
        *,
        preserve_types: tuple[type, ...] = (),
    ) -> None:
        """Initialise."""
        self._preserved_types = tuple(preserve_types)
        self._compress = compress
        self._visited_cache = {} if visited_cache is None else visited_cache
        self._result_cache = {} if result_cache is None else result_cache

    def __call__(self, node: Expr | BaseForm, **kwargs: Any) -> _T:
        """Perform memoised DAG traversal with ``process`` singledispatch method.

        Args:
            node:
                Expression to start DAG traversal from.
            **kwargs:
                keyword arguments for the ``process`` singledispatchmethod.

        Returns:
            Result from processing the Expression.

        """
        cache_key = (node, tuple((k, v) for k, v in kwargs.items()))
        try:
            return self._visited_cache[cache_key]
        except KeyError:
            if self._preserved_types and isinstance(node, self._preserved_types):
                # Only a traverser whose results are expressions preserves types.
                result = cast(_T, self.reuse_if_untouched(node, **kwargs))
            else:
                result = self.process(node, **kwargs)
            # Optionally check if r is in result_cache, a memory optimization
            # to be able to keep representation of result compact
            if self._compress:
                try:
                    # Cache hit: Use previously computed object, allowing current
                    # ``result`` to be garbage collected as soon as possible
                    result = self._result_cache[result]
                except KeyError:
                    # Cache miss: store in result_cache
                    self._result_cache[result] = result
            # Store result in cache
            self._visited_cache[cache_key] = result
            return result

    @singledispatchmethod
    def process(self, o: Expr | BaseForm, **kwargs: Any) -> _T:
        """Process node by type.

        Args:
            o:
                UFL expression to start DAG traversal from.
            **kwargs:
                Keyword arguments for the ``process`` singledispatchmethod.

        Returns:
            Result from processing the Expression.
        """
        raise AssertionError(f"Rule not set for {type(o)}")

    @overload
    def reuse_if_untouched(self, o: Expr, **kwargs: Any) -> Expr: ...

    @overload
    def reuse_if_untouched(self, o: BaseForm, **kwargs: Any) -> BaseForm: ...

    def reuse_if_untouched(self, o: Expr | BaseForm, **kwargs: Any) -> Expr | BaseForm:
        """Reuse if untouched.

        Args:
            o:
                Expression to start DAG traversal from.
            **kwargs:
                Keyword arguments for the ``process`` singledispatchmethod.

        Returns:
            Processed expression.

        """
        new_ufl_operands = [self(operand, **kwargs) for operand in o.ufl_operands]
        if all(nc == c for nc, c in zip(new_ufl_operands, o.ufl_operands)):
            return o
        else:
            return o._ufl_expr_reconstruct_(*new_ufl_operands)

    @staticmethod
    def reconstruct_if_changed(o: _N, *ops: Expr | BaseForm) -> _N:
        """Reuse ``o`` if its operands are ``ops``, otherwise reconstruct it from ``ops``.

        Unlike `reuse_if_untouched`, this does not process the operands itself, so it
        serves traversers that process operands with their own arguments, or whose results
        are not expressions.

        Args:
            o: Node whose operands have been processed.
            *ops: The processed operands, one per operand of ``o``.

        Returns:
            ``o`` if every processed operand is the original one, otherwise ``o``
            reconstructed from ``ops``.

        """
        if all(a is b for a, b in zip(o.ufl_operands, ops, strict=True)):
            return o
        return o._ufl_expr_reconstruct_(*ops)

    @staticmethod
    def postorder(method: Callable[..., _R]) -> Callable[..., _R]:
        """Postorder decorator.

        It is more natural for users to write a post-order singledispatchmethod
        whose arguments are ``(self, o, *processed_operands, **kwargs)``,
        while `DAGTraverser` expects one whose arguments are
        ``(self, o, **kwargs)``.
        This decorator takes the former and converts to the latter, processing
        ``o.ufl_operands`` behind the users.

        """

        @wraps(method)
        def wrapper(self: DAGTraverser[Any], o: Expr | BaseForm, **kwargs: Any) -> _R:
            processed_operands = [self(operand, **kwargs) for operand in o.ufl_operands]
            return method(self, o, *processed_operands, **kwargs)

        return wrapper

    @staticmethod
    def postorder_only_children(
        indices: Sequence[int],
    ) -> Callable[[Callable[..., _R]], Callable[..., _R]]:
        """Postorder decorator with child indices.

        This decorator is the same as `DAGTraverser.postorder` except that the
        decorated method is only to take processed operands corresponding to ``indices``.

        """

        def postorder(method: Callable[..., _R]) -> Callable[..., _R]:
            @wraps(method)
            def wrapper(self: DAGTraverser[Any], o: Expr | BaseForm, **kwargs: Any) -> _R:
                processed_operands = [self(o.ufl_operands[i], **kwargs) for i in indices]
                return method(self, o, *processed_operands, **kwargs)

            return wrapper

        return postorder
