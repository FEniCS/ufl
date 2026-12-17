*******************************
Internal representation details
*******************************

This chapter explains how UFL forms and expressions are represented
in detail. Most operations are mirrored by a representation class,
e.g., ``Sum`` and ``Product``, which are subclasses
of ``Expr``.  You can import all of them from the submodule
``ufl.classes`` by

::

  from ufl.classes import *

Structure of a form
===================

A ``Form`` contains a sequence of ``Integral`` objects. Each ``Integral``
stores an integrand and the integration properties specified by the
``Measure``, such as the integral type, domain and subdomain identifier.

``Expr`` is the base class of all expressions. It has two direct
subclasses ``Terminal`` and ``Operator``.

Subclasses of ``Terminal`` represent atomic quantities which
terminate the expression tree, e.g. they have no subexpressions.
Subclasses of ``Operator`` represent operations on one or more
other expressions, which may usually be ``Expr`` subclasses of
arbitrary type. Different ``Operator``\ s may have restrictions
on some properties of their arguments.

All the types mentioned here are conceptually immutable, i.e. they
should never be modified over the course of their entire lifetime. When a
modified expression, measure, integral, or form is needed, a new instance
must be created, possibly sharing some data with the old one. Since the
shared data is also immutable, sharing can cause no problems.

General properties of expressions
=================================

Any UFL expression has certain properties, which every ``Expr``
subclass must provide. In the following, ``u``
represents an arbitrary UFL expression, i.e. an instance of an
arbitrary ``Expr`` subclass.

``ufl_operands``
----------------

``u.ufl_operands`` is a tuple with all the operands of ``u``, which
are all ``Expr`` instances. It is empty if ``u`` is a terminal.

``_ufl_expr_reconstruct_``
--------------------------

For an operator ``u``, ``u._ufl_expr_reconstruct_(*operands)`` returns
a new ``Expr`` instance representing the same operation as ``u`` but
with other operands. An important invariant is that
``u._ufl_expr_reconstruct_(*u.ufl_operands) == u``. Terminals do not
implement it, see `Terminals`_.
Some types simplify while reconstructing, e.g. the gradient of an
expression that is constant on each cell is reconstructed as ``Zero``,
so the result is not always of the same type as ``u``.

``ufl_shape``
-------------

``u.ufl_shape`` is a tuple of integers, which is the tensor shape
of ``u``.


``ufl_free_indices``
--------------------

``u.ufl_free_indices`` is a sorted tuple of integers, which
identify the unassigned, free indices of ``u``. Each integer is the
``count()`` of the corresponding ``Index`` object.


``ufl_index_dimensions``
------------------------

``u.ufl_index_dimensions`` is a tuple of integers of the same length
as ``u.ufl_free_indices``, giving the dimension of the value space
that each free index can range over.


Domains
-------

``extract_domains(u)`` from ``ufl.domain`` returns a tuple with all the
domains that the terminals of ``u`` are defined on, and
``extract_unique_domain(u)`` returns the single domain of ``u``. The
latter returns ``None`` if ``u`` has no domain, as for a literal
constant, and raises an error if ``u`` is defined on several domains.
A form may contain integrals over several domains, e.g. a mesh and a
submesh of it, so algorithms should not assume a single domain unless
they have checked for one.


``str(u)``
----------

``str(u)`` returns a human-readable string representation of ``u``.


``repr(u)``
-----------

``repr(u)`` returns a Python string representation of ``u`` that
shows its type and the data that define it. Whether it can be
evaluated back to ``u`` depends on the ``repr`` of the elements, which
the element library provides.


``hash(u)``
-----------

``hash(u)`` returns a hash code for ``u``, which is used extensively
(indirectly) in algorithms whenever ``u`` is placed in a Python
``dict`` or ``set``.


``u == v``
----------

``u == v`` returns true if and only if ``u`` and ``v`` represents
the same expression in the exact same way.  This is used extensively
(indirectly) in algorithms whenever ``u`` is placed in a Python
``dict`` or ``set``.


About other relational operators
--------------------------------

For UFL expressions, ``<``, ``<=``, ``>`` and ``>=`` construct symbolic
conditions that can be used with ``conditional``. Python's ``==`` and
``!=`` test structural equality and inequality, allowing expressions
to serve as dictionary keys and set members. Use ``eq(u, v)`` and
``ne(u, v)`` for symbolic equality and inequality conditions.


Elements
========

UFL does not implement any finite elements. Elements are provided
by other libraries as subclasses of
:py:class:`AbstractFiniteElement<ufl.AbstractFiniteElement>`, which
describes the properties of an element that UFL needs, such as its
cell, value shape, polynomial degree, pullback, Sobolev space and
sub-elements. See :doc:`form_language` for an overview.


Terminals
=========

All ``Terminal`` subclasses have some non-``Expr`` data attached
to them. ``ScalarValue`` has a Python scalar, ``Coefficient``
has a ``FunctionSpace`` and a count, etc. Terminals have no operands,
so there is nothing to reconstruct, and since all ``Expr`` instances
are immutable, algorithms simply reuse terminals that they do not
replace. This feature and the immutability property are used
extensively in algorithms.

Operators
=========

Most ``Operator`` subclasses are fully specified
by their type plus the tuple of operands. Their constructors take
these operands as the positional arguments, and only that. This way,
the default ``_ufl_expr_reconstruct_`` of ``Operator`` simply calls
the constructor with new operands. Operators that carry additional
data override ``_ufl_expr_reconstruct_``. This feature is used
extensively in algorithms.

Extending UFL
=============

Adding new types to the UFL class hierarchy must be done with care. If
you can get away with implementing a new operator as a combination of
existing ones, that is the easiest route. The reason is that only some
of the properties of an operator is represented by the ``Expr``
subclass. Other properties are part of the various algorithms in UFL.
One example is derivatives, which are defined in the differentiation
algorithm. Other properties, like how to generate code for a UFL type,
belong to form compilers and cannot be part of UFL. So before adding a
new class, consider that doing so may require changes in multiple
algorithms and even other projects.
