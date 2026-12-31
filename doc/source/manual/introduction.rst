************
Introduction
************

The Unified Form Language (UFL) is a domain specific language for
defining discrete variational forms and functionals in a notation close
to pen-and-paper formulation.

UFL is usually used in combination with other software to compute
solutions to partial differential equations. A form compiler takes
forms written in UFL and generates code that evaluates them, and a
problem solving environment uses this code to assemble and solve the
discrete equations.

This manual is intended for different audiences.  If you are an end-user
and all you want to do is to solve your PDEs,
you should read :doc:`form_language`, and also :doc:`examples`. These two
sections explain how to use all operators available in the language and
present a number of examples to illustrate the use of the form language in applications.

The remaining chapters contain more technical details intended for developers
who need to understand what is happening behind the scenes and modify
or extend UFL in the future.

:doc:`internal_representation` describes the implementation of the language,
in particular
how expressions are represented internally by UFL.  This can also be
useful knowledge to understand error messages and debug errors in your
form files.

:doc:`algorithms` explains the many algorithms available to work with UFL expressions,
mostly intended to aid developers of form compilers.  The algorithms include
helper functions for easy and efficient iteration over expression
trees, formatting tools to present expressions as text,
utilities to analyse properties of expressions
or checking their validity, automatic differentiation algorithms, as
well as tools to traverse and transform expressions as directed acyclic
graphs.
