**********
Algorithms
**********

Algorithms to work with UFL forms and expressions can be found in the
submodule :py:mod:`ufl.algorithms`.  You can import all of them with
the line

::

  from ufl.algorithms import *

This chapter gives an overview of (most of) the implemented algorithms.
The intended audience is primarily developers, but advanced users may
find information here useful for debugging.

While domain specific languages introduce notation to express particular
ideas more easily, which can reduce the probability of bugs in user code,
they also add yet another layer of abstraction which can make debugging
more difficult when the need arises.  Many of the utilities described
here can be useful in that regard.


Formatting expressions
======================

Expressions can be formatted in various ways for inspection, which is
particularly useful for debugging.  We use the following as an example
form for the formatting sections below::

  mesh = Mesh(coordinate_element)
  V = FunctionSpace(mesh, element)
  v = TestFunction(V)
  u = TrialFunction(V)
  c = Coefficient(V)
  f = Coefficient(V)
  a = c*u*v*dx + f*v*ds

The outputs shown in this chapter were produced with
``coordinate_element`` and ``element`` set to the vector- and
scalar-valued degree 1 Lagrange elements on triangles from UFL's test
suite, which the demos in :doc:`examples` use.


str
---
Compact, human readable pretty printing.  Useful in interactive Python
sessions.  Example output of ``str(a)``::

  v_0 * v_1 * w_0 * dx(<Mesh #0>[everywhere], {}, {})
    +  v_0 * w_1 * ds(<Mesh #0>[everywhere], {}, {})

repr
----
Accurate description of an expression.  Useful to see which
representation types occur in an expression, especially if ``str(a)``
is ambiguous.
The elements appear as their own ``repr``, which is provided by the
element library.
Example output of ``repr(a)``::

  Form([Integral(Product(Argument(FunctionSpace(Mesh(utils.FiniteElement("Lagrange", triangle, 1, (2,), IdentityPullback(), H1), 0), utils.FiniteElement("Lagrange", triangle, 1, (), IdentityPullback(), H1)), 0, None), Product(Argument(FunctionSpace(Mesh(utils.FiniteElement("Lagrange", triangle, 1, (2,), IdentityPullback(), H1), 0), utils.FiniteElement("Lagrange", triangle, 1, (), IdentityPullback(), H1)), 1, None), Coefficient(FunctionSpace(Mesh(utils.FiniteElement("Lagrange", triangle, 1, (2,), IdentityPullback(), H1), 0), utils.FiniteElement("Lagrange", triangle, 1, (), IdentityPullback(), H1)), 0))), 'cell', Mesh(utils.FiniteElement("Lagrange", triangle, 1, (2,), IdentityPullback(), H1), 0), 'everywhere', {}, None, extra_domain_integral_type_map={}), Integral(Product(Argument(FunctionSpace(Mesh(utils.FiniteElement("Lagrange", triangle, 1, (2,), IdentityPullback(), H1), 0), utils.FiniteElement("Lagrange", triangle, 1, (), IdentityPullback(), H1)), 0, None), Coefficient(FunctionSpace(Mesh(utils.FiniteElement("Lagrange", triangle, 1, (2,), IdentityPullback(), H1), 0), utils.FiniteElement("Lagrange", triangle, 1, (), IdentityPullback(), H1)), 1)), 'exterior_facet', Mesh(utils.FiniteElement("Lagrange", triangle, 1, (2,), IdentityPullback(), H1), 0), 'everywhere', {}, None, extra_domain_integral_type_map={})])


Tree formatting
---------------

ASCII tree formatting, useful to inspect the tree structure of
an expression in interactive Python sessions.  Example output of
``tree_format(a)``::

  Form:
      Integral:
          integral type: cell
          subdomain id: everywhere
          integrand:
              Product
              (
                  Argument(FunctionSpace(Mesh(utils.FiniteElement("Lagrange", triangle, 1, (2,), IdentityPullback(), H1), 0), utils.FiniteElement("Lagrange", triangle, 1, (), IdentityPullback(), H1)), 0, None)
                  Product
                  (
                      Argument(FunctionSpace(Mesh(utils.FiniteElement("Lagrange", triangle, 1, (2,), IdentityPullback(), H1), 0), utils.FiniteElement("Lagrange", triangle, 1, (), IdentityPullback(), H1)), 1, None)
                      Coefficient(FunctionSpace(Mesh(utils.FiniteElement("Lagrange", triangle, 1, (2,), IdentityPullback(), H1), 0), utils.FiniteElement("Lagrange", triangle, 1, (), IdentityPullback(), H1)), 0)
                  )
              )
      Integral:
          integral type: exterior_facet
          subdomain id: everywhere
          integrand:
              Product
              (
                  Argument(FunctionSpace(Mesh(utils.FiniteElement("Lagrange", triangle, 1, (2,), IdentityPullback(), H1), 0), utils.FiniteElement("Lagrange", triangle, 1, (), IdentityPullback(), H1)), 0, None)
                  Coefficient(FunctionSpace(Mesh(utils.FiniteElement("Lagrange", triangle, 1, (2,), IdentityPullback(), H1), 0), utils.FiniteElement("Lagrange", triangle, 1, (), IdentityPullback(), H1)), 1)
              )


Inspecting and manipulating the expression tree
===============================================

This subsection is mostly for form compiler developers and technically
interested users.

Traversing expressions
----------------------

``iter_expressions``
^^^^^^^^^^^^^^^^^^^^

``iter_expressions`` handles a ``Form``, an ``Integral`` or an ``Expr``
the same way, returning the integrand expressions of a form or
integral, or the expression itself. Example usage::

  from ufl.algorithms.traversal import iter_expressions

  for e in iter_expressions(a):
      print(e)

outputs::

  v_0 * v_1 * w_0
  v_0 * w_1

Traversing the nodes of an expression
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The submodule ``ufl.corealg.traversal`` provides generators over the
nodes of a single expression. ``pre_traversal`` yields each node before
its operands, and ``post_traversal`` yields each node after its
operands. These visit a subexpression each time it occurs as an operand,
while ``unique_pre_traversal`` and ``unique_post_traversal`` visit each
distinct subexpression only once. ``traverse_unique_terminals`` yields
each distinct terminal of an expression once.


Transforming expressions
------------------------

So far we presented algorithms meant to inspect expressions
in various ways. Some recurring patterns occur when writing algorithms
to modify expressions, either to apply mathematical transformations or
to change their representation. Usually, different expression node types
need different treatment.

To assist in such algorithms, UFL provides the ``DAGTraverser`` class
in ``ufl.corealg.dag_traverser``. Calling a ``DAGTraverser`` on an
expression calls its ``process`` method on the expression.
``process`` is a ``functools.singledispatchmethod``, so you register a
handler for each type you wish to handle, and the handler registered
for the closest base class of a node is used. ``register`` takes the
type from the first annotated parameter of the handler, so annotate the
node parameter: if only an operand is annotated, the handler is
registered for the type of that operand instead. A handler is
registered for several types by annotating the node with their union,
as in ``o: Sum | Product``.

Shown here is maybe the simplest traverser possible::

  from functools import singledispatchmethod

  from ufl.classes import Expr, Terminal
  from ufl.corealg.dag_traverser import DAGTraverser

  class Printer(DAGTraverser):
      @singledispatchmethod
      def process(self, o):
          return super().process(o)

      @process.register
      @DAGTraverser.postorder
      def _(self, o: Expr, *operands):
          print("Visiting", o, "with operands:")
          print(", ".join(map(str, operands)))
          return o

      @process.register
      def _(self, o: Terminal):
          return o

  p = Printer()
  p(u*v)

The call ``p(u*v)`` will traverse ``u*v`` and call the ``Expr``
handler on all nodes that are not terminals in post-order. The
``DAGTraverser.postorder`` decorator processes the operands of ``o``
first and passes the results to the handler as ``operands``. The
``Terminal`` handler returns the terminal itself without printing
anything. The output is::

  Visiting v_0 * v_1 with operands:
  v_0, v_1

Here is a simple example of a transformation::

  from ufl.classes import FloatValue

  class CoefficientReplacer(DAGTraverser):
      @singledispatchmethod
      def process(self, o):
          return super().process(o)

      @process.register
      def _(self, o: Expr):
          return self.reuse_if_untouched(o)

      @process.register
      def _(self, o: Coefficient):
          return FloatValue(3.14)

  r = CoefficientReplacer()
  b = r(f*v)
  print(b)

which outputs

::

  3.14 * v_0

The output of this code is the transformed expression ``b ==
3.14*v``.  The method ``reuse_if_untouched`` processes the operands
and returns the input object if the operands have not changed, and
otherwise reconstructs a new instance of the same type but with the
new processed operands. Terminals have no operands, so they are
reused. This ensures that the parts of the expression tree that are
not changed by the transformation will always reuse the same
instances.

A handler without the ``DAGTraverser.postorder`` decorator receives
only the node, and its operands are not processed automatically. Such
a handler can process its operands itself by calling the traverser on
them, or not process them at all, as the ``Coefficient`` handler above.
Here is an example of a handler that processes its operands itself::

  from ufl.classes import Sum

  class Traverser(DAGTraverser):
      @singledispatchmethod
      def process(self, o):
          return super().process(o)

      @process.register
      def _(self, o: Expr):
          return self.reuse_if_untouched(o)

      @process.register
      def _(self, o: Sum):
          return sum(self(e) for e in o.ufl_operands)

  g = Coefficient(V)
  h = Coefficient(V)
  r = Traverser()
  b = r(f + g + h)
  print(b)

which outputs

::

  w_3 + w_1 + w_2

The operands of a ``Sum`` are stored in a canonical order, which is
why the terms are not printed in the order they were added.

A ``DAGTraverser`` caches the result for each node it processes, so a
subexpression that occurs several times in an expression is only
processed once, see `Expression DAGs`_. Keyword arguments given in the
call are passed on to ``process``, and results are cached separately
for each set of keyword arguments.


Automatic differentiation implementation
========================================

This subsection is mostly for form compiler developers and technically
interested users.

First of all, we give a brief explanation of the algorithm.
Recall that a ``Coefficient`` represents a
sum of unknown coefficients multiplied with unknown
basis functions in some finite element space.

.. math::

   w(x) = \sum_k w_k \phi_k(x)

Also recall that an ``Argument`` represents any (unknown) basis
function in some finite element space.

.. math::

   v(x) = \phi_k(x), \qquad \phi_k \in V_h .

A form :math:`L(v; w)` implemented in UFL is intended for discretization
like

.. math::

   b_i = L(\phi_i; \sum_k w_k \phi_k), \qquad \forall \phi_i \in V_h .

The Jacobi matrix :math:`A_{ij}` of this vector can be obtained by
differentiation of :math:`b_i` w.r.t. :math:`w_j`, which can be written

.. math::

   A_{ij} = \frac{d b_i}{d w_j} = a(\phi_i, \phi_j; \sum_k w_k \phi_k), \qquad \forall \phi_i \in V_h, \quad \forall \phi_j \in V_h ,

for some form `a`. In UFL, the form `a` can be obtained by
differentiating `L`.  To manage this, we note that as long as the domain
:math:`\Omega` is independent of :math:`w_j`, :math:`\int_\Omega` commutes with :math:`\frac{d}{d
w_j}`, and we can differentiate the integrand expression instead, e.g.,

.. math::

   L(v; w) = \int_\Omega I_c(v; w) \, dx + \int_{\partial\Omega} I_e(v; w) \, ds, \\
      \frac{d}{d w_j} L(v; w) = \int_\Omega \frac{d I_c}{d w_j} \, dx + \int_{\partial\Omega} \frac{d I_e}{d w_j} \, ds.

In addition, we need that

.. math::

   \frac{d w}{d w_j} = \phi_j, \qquad \forall \phi_j \in V_h ,

which in UFL can be represented as

.. math::

   w &= \mathtt{Coefficient(V)}, \\
   v &= \mathtt{Argument(V, 0)}, \\
   \frac{dw}{d w_j} &= v,

since :math:`w` represents the sum and :math:`v` represents any and all
basis functions in :math:`V_h`.

Other operators have well defined derivatives, and by repeatedly applying
the chain rule we can differentiate the integrand automatically.


Expression DAGs
===============

This section is for form compiler developers and is probably of no
interest to end-users.

Consider the expression

.. math::

  e = (a + b) * (c + d)

where a, b, c, d are arbitrary scalar expressions.
The *expression tree* for e looks like this::

   a   b   c   d
   \   /   \   /
     +       +
      \     /
         *

In UFL e is represented like this expression tree.  If a, b, c, d are all
distinct Coefficient instances, the UFL representation will look like this::

  Coefficient Coefficient Coefficient Coefficient
            \     /             \     /
              Sum                 Sum
                 \               /
                  --- Product ---

If we instead have the expression

.. math::

  e = (a + b) * (a - b)

the tree will in fact look like this, with the functions a and b only
represented once::

  Coefficient     Coefficient
     |       \   /       |
     |        Sum      Product -- IntValue(-1)
     |         |         |
     |       Product     |
     |         |         |
     |------- Sum -------|

The expression tree is a directed acyclic graph (DAG) where the vertices
are ``Expr`` instances and each edge represents a direct dependency between
two vertices, i.e. that one vertex is among the operands of another.
Since a vertex may be shared by several others, an algorithm that
visits every occurrence of a subexpression may do the same work many
times. ``unique_post_traversal`` visits each vertex once, after all the
vertices it depends on::

  from ufl.corealg.traversal import unique_post_traversal

  e = (f + g)*(f - g)
  for node in unique_post_traversal(e):
      print(type(node).__name__, node)

outputs::

  Coefficient w_1
  Coefficient w_2
  Sum w_1 + w_2
  IntValue -1
  Product -1 * w_2
  Sum w_1 + -1 * w_2
  Product (w_1 + w_2) * (w_1 + -1 * w_2)
