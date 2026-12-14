*************
Form language
*************

UFL consists of a set of operators and atomic expressions that can be
used to express variational forms and functionals.  Below we will define
all these operators and atomic expressions in detail.

UFL is built on top of the Python language, and any Python code is
valid in the definition of a form.
In particular, comments (lines starting with ``#``) and functions
(keyword ``def``, see user-defined_
below) are useful in the definition of a form.  However, it is usually a
good idea to avoid using advanced Python features in the form definition,
to stay close to the mathematical notation.

The entire form language can be imported in Python with the line

.. code-block:: python

   from ufl import *

This can be useful for experimenting with the language in an
interactive Python interpreter.


Forms and integrals
===================

UFL is designed to express forms in the following generalized format:

.. math::

   a(\mathbf{v}; \mathbf{w})
      =
          \sum_{k=1}^{n_c} \int_{\Omega_k}
                I^c_k(\mathbf{v}; \mathbf{w}) dx
         +     \sum_{k=1}^{n_e} \int_{\partial\Omega_k}
                I^e_k(\mathbf{v}; \mathbf{w}) ds
         +     \sum_{k=1}^{n_i} \int_{\Gamma_k}
                I^i_k(\mathbf{v}; \mathbf{w}) dS.

Here the form :math:`a` depends on the *form arguments* :math:`\mathbf{v} = (v_1,
\ldots, v_r)` and the *form coefficients* :math:`\mathbf{w} = (w_1, \ldots, w_n)`,
and its expression is a sum of integrals.  Each term of a valid form
expression must be a scalar-valued expression integrated exactly once. How
to define form arguments and integrand expressions is detailed in the
rest of this chapter.

To integrate an expression, multiply it by a :py:class:`measure <ufl.Measure>`.
The three most common measures are

* ``dx`` for cells in the interior of :math:`\Omega`,
* ``ds`` for exterior facets on the boundary :math:`\partial\Omega`,
* ``dS`` for interior facets :math:`\Gamma`.

As a basic example, assume ``v`` is a scalar-valued expression and
consider the integral of ``v`` over the interior of :math:`\Omega`. This
may be expressed as::

  a = v*dx

and the integral of ``v`` over :math:`\partial\Omega` is written as::

  a = v*ds

Alternatively, measures can be redefined to represent numbered subsets of
a domain, such that a form evaluates to different expressions on different
parts of the domain.  If ``c``, ``e0`` and ``e1`` are scalar-valued
expressions, then::

  a = c*dx + e0*ds(0) + e1*ds(1)

represents

.. math::

   a = \int_\Omega c\,dx + \int_{\partial\Omega_0} e_0 \, ds + \int_{\partial\Omega_1} e_1 \, ds,

where

.. math::

   \partial\Omega_0 \subset \partial\Omega, \qquad \partial\Omega_1 \subset \partial\Omega.

Measures and subdomains
-----------------------

To evaluate an integral such as ``e1*ds(1)`` above, the problem solving
environment needs to know which quadrature rule to use and which
exterior facets belong to subdomain 1. You can provide both kinds of
information through the measure.

Quadrature
~~~~~~~~~~

A quadrature rule approximates an integral over a cell or facet by a
weighted sum of integrand values at specified points. The quadrature
degree indicates the polynomial degree up to which the rule is exact
on the reference cell or facet. These two measures ask the form compiler
for the default rule of degree 4::

  measure = dx(degree=4, scheme="default")
  measure = dx(metadata={"quadrature_degree": 4, "quadrature_rule": "default"})

UFL passes these options to the form compiler as metadata.

Integration subdomains
~~~~~~~~~~~~~~~~~~~~~~

UFL can infer the mesh from an integrand that refers to a single mesh.
Supply the mesh explicitly for a literal integrand, for example
``1*dx(domain=mesh)`` for the volume of the mesh.

UFL provides two ways to relate the integration region to the meshes
in a form. A problem solving environment may support only one of them.

Use ``subdomain_data`` to associate subdomain IDs with mesh entities.
The problem solving environment determines how to represent and
interpret these data. In this example, each pair associates an integer
ID with a set of exterior facets::

  markers = [(1, facets_1), (2, facets_2)]
  ds_marked = Measure("ds", domain=mesh, subdomain_data=markers)
  load = v*ds_marked(1)
  total = v*ds_marked((1, 2))

The last line integrates ``v`` over the exterior facets marked 1 or 2.
The following expressions are equivalent::

  total = v*ds_marked(1) + v*ds_marked(2)
  total = v*(ds_marked(1) + ds_marked(2))

The measure constructor also accepts the long name ``"exterior_facet"``
and a ``subdomain_id`` keyword.

When the meshes already encode how they are related, the problem solving
environment uses this information to match corresponding mesh entities.
Use ``intersect_measures`` to specify which measure describes the
integration region on each additional mesh.

For example, let ``surface`` be a mesh of the boundary of ``volume``.
Each cell of ``surface`` (``dx``) corresponds to an exterior facet of
``volume`` (``ds``). For scalar fields ``p`` on the surface and ``u`` on
the volume, write::

  dx_intersect = Measure("dx", domain=surface,
                         intersect_measures=(ds(domain=volume),))
  coupling = p*u*dx_intersect

Select subdomains and set metadata on the primary measure. Each entry
in ``intersect_measures`` must cover its whole domain and have empty
metadata and no further intersect measures.

Other integration regions
-------------------------

The following measures are available when supported by the form
compiler and assembly software.

* ``dP`` integrates over vertices and ``dr`` over ridges (entities of
  codimension two, such as edges in a tetrahedral mesh).
* On an extruded mesh, ``ds_b``, ``ds_t`` and ``ds_v`` select the bottom,
  top and vertical exterior facets. Use ``ds_tb`` for ``ds_b + ds_t``.
  The interior facet measures are ``dS_h`` for horizontal facets and
  ``dS_v`` for vertical facets.
* For quadrature points supplied at run time, ``dc`` denotes a custom
  region and ``dC`` the remaining part of a cut cell. Use ``dX`` for
  ``dx + dC`` to include both uncut and cut cells. In regions where
  cells overlap, ``dI`` integrates over interface fragments and ``dO``
  over overlapping cell fragments.


Finite element spaces
=====================

Before defining forms which can be integrated, it is necessary to describe
the finite element spaces over which the integration takes place.
UFL can represent very flexible general hierarchies of mixed finite elements,
and has predefined names for most common element families.
A finite element space is defined by an element domain, shape functions and nodal variables.
In UFL, the element domain is called a ``Cell``.

Cells
-----

A polygonal cell is defined by a shape name and a geometric dimension, written as::

  cell = Cell(shape, gdim)

Valid shapes are "interval", "triangle", "tetrahedron", "quadrilateral",
and "hexahedron".  Some examples::

  # Regular triangle cell
  cell = Cell("triangle")

  # Triangle cell embedded in 3D space
  cell = Cell("triangle", 3)

Objects for regular cells of all basic shapes are predefined::

  # Predefined linear cells
  cell = interval
  cell = triangle
  cell = tetrahedron
  cell = quadrilateral
  cell = hexahedron

In the rest of this document, a variable name ``cell`` will be used where
any cell is a valid argument, to make the examples dimension-independent
wherever possible.  Using a variable ``cell`` to hold the cell type used
in a form is highly recommended, since this makes most form definitions
dimension-independent.


Element families
----------------

UFL predefines a set of names of known element families.  When defining
a finite element below, the argument ``family`` is a string and its
possible values include

* ``"Lagrange"`` or ``"CG"``, representing standard scalar
  Lagrange finite elements (continuous piecewise polynomial functions);

* ``"Discontinuous Lagrange"`` or ``"DG"``, representing
  scalar discontinuous Lagrange finite elements (discontinuous piecewise
  polynomial functions);

* ``"Crouzeix-Raviart"`` or ``"CR"``, representing scalar
  Crouzeix--Raviart elements;

* ``"Brezzi-Douglas-Marini"`` or ``"BDM"``, representing
  vector-valued Brezzi--Douglas--Marini H(div) elements;

* ``"Brezzi-Douglas-Fortin-Marini`` or ``"BDFM"``, representing
  vector-valued Brezzi--Douglas--Fortin--Marini H(div) elements;

* ``"Raviart-Thomas"`` or ``"RT"``, representing
  vector-valued Raviart--Thomas H(div) elements.

* ``"Nedelec 1st kind H(div)"`` or ``"N1div"``,
  representing vector-valued Nedelec H(div) elements
  (of the first kind).

* ``"Nedelec 2st kind H(div)"`` or ``"N2div"``,
  representing vector-valued Nedelec H(div) elements
  (of the second kind).

* ``"Nedelec 1st kind H(curl)"`` or ``"N1curl"``, representing
  vector-valued Nedelec H(curl) elements
  (of the first kind).

* ``"Nedelec 2st kind H(curl)"`` or ``"N2curl"``,
  representing vector-valued Nedelec H(curl) elements
  (of the second kind).

* ``"Bubble"``,
  representing bubble elements, useful for example to build the mini elements.

* ``"Quadrature"`` or ``"Q"``, representing artificial "finite elements"
  with degrees of freedom being function evaluations at quadrature points;

* ``"Boundary Quadrature"`` or ``"BQ"``, representing artificial
  "finite elements" with degrees of freedom being function evaluations
  at quadrature points on the boundary.

Note that new versions of UFL also support notation from the Periodic Table
of Finite Elements, currently not documented here.


Basic elements
--------------

A ``FiniteElement``, sometimes called a basic element, represents a
finite element from some family on a given cell with a certain polynomial
degree. Valid families and cells are explained above.
The notation is

::

  element = FiniteElement(family, cell, degree)

Some examples::

  element = FiniteElement("Lagrange", interval, 3)
  element = FiniteElement("DG", tetrahedron, 0)
  element = FiniteElement("BDM", triangle, 1)


Vector elements
---------------

A ``VectorElement`` represents a combination of basic elements such that
each component of a vector is represented by the basic element. The size
is usually omitted, the default size equals the geometry dimension.
The notation is

::

  element = VectorElement(family, cell, degree[, size])

Some examples::

  # A quadratic "P2" vector element on a triangle
  element = VectorElement("CG", triangle, 2)
  # A linear 3D vector element on a 1D interval
  element = VectorElement("CG", interval, 1, size=3)
  # A six-dimensional piecewise constant element on a tetrahedron
  element = VectorElement("DG", tetrahedron, 0, size=6)


Tensor elements
---------------

A ``TensorElement`` represents a combination of basic elements such that
each component of a tensor is represented by the basic element. The
shape is usually omitted, the default shape is :math: `(d, d)` where :math: `d`
is the geometric dimension. The notation is

::

  element = TensorElement(family, cell, degree[, shape, symmetry])

Any shape tuple consisting of positive integers is valid,
and the optional symmetry can either be set to ``True``
which means standard matrix symmetry (like :math:`A_{ij} = A_{ji}`),
or a ``dict`` like ``{ (0,1):(1,0), (0,2):(2,0) }``
where the ``dict`` keys are index tuples that are
represented by the corresponding ``dict`` value.

Examples::

  element = TensorElement("CG", cell, 2)
  element = TensorElement("DG", cell, 0, shape=(6,6))
  element = TensorElement("DG", cell, 0, symmetry=True)
  element = TensorElement("DG", cell, 0, symmetry={(0,0): (1,1)})


Mixed elements
--------------

A ``MixedElement`` represents an arbitrary combination of other elements.
``VectorElement`` and ``TensorElement`` are special cases of a
``MixedElement`` where all sub-elements are equal.

General notation for an arbitrary number of subelements::

  element = MixedElement(element1, element2[, element3, ...])

Shorthand notation for two subelements::

  element = element1 * element2

.. note::

    The ``*`` operator is left-associative, such that::

      element = element1 * element2 * element3

    represents ``(e1 * e2) * e3``, i.e. this is a mixed element with two
    sub-elements ``(e1 * e2)`` and ``e3``.

See `Form arguments`_ for details on how defining
functions on mixed spaces can differ from defining functions on other
finite element spaces.

Examples::

  # Taylor-Hood element
  V = VectorElement("Lagrange", cell, 2)
  P = FiniteElement("Lagrange", cell, 1)
  TH = V * P

  # A tensor-vector-scalar element
  T = TensorElement("Lagrange", cell, 2, symmetry=True)
  V = VectorElement("Lagrange", cell, 1)
  P = FiniteElement("DG", cell, 0)
  ME = MixedElement(T, V, P)

EnrichedElement
---------------

The data type ``EnrichedElement`` represents the vector sum of two
(or more) finite elements.

Example: The Mini element can be constructed as

::

  P1 = VectorElement("Lagrange", "triangle", 1)
  B  = VectorElement("Bubble", "triangle", 3)
  Q  = FiniteElement("Lagrange", "triangle", 1)

  Mini = (P1 + B) * Q

Form arguments
==============

Form arguments are divided in two groups, arguments and
coefficients.  An ``Argument`` represents an
arbitrary basis function in a given discrete finite element space,
while a ``Coefficient`` represents a function in a discrete finite
element space that will be provided by the user at a later stage. The
number of ``Argument``\ s that occur in a ``Form`` equals
the "arity" of the form.

Basis functions
---------------

The data type ``Argument`` represents a basis function on a
given finite element. An ``Argument`` must be created for a
previously declared finite element (simple or mixed)::

  v = Argument(element)

Note that more than one ``Argument`` can be declared for the same
``FiniteElement``. Basis functions are associated with the arguments of
a multilinear form in the order of declaration.

For a ``MixedElement``, the function ``Arguments`` can be used to
construct tuples of ``Argument``\ s, as illustrated here for a mixed
Taylor--Hood element::

  v, q = Arguments(TH)
  u, p = Arguments(TH)

For a ``Argument`` on a ``MixedElement`` (or ``VectorElement``
or ``TensorElement``), the function ``split`` can be used to extract
basis function values on subspaces, as illustrated here for a mixed
Taylor--Hood element::

  vq = Argument(TH)
  v, q = split(up)

This is equivalent to the previous use of ``Arguments``::

  v, q = Arguments(TH)

For convenience, ``TestFunction`` and ``TrialFunction`` are special
instances of ``Argument`` with the property that a ``TestFunction``
will always be the first argument in a form and ``TrialFunction`` will
always be the second argument in a form (order of declaration does
not matter).  Their usage is otherwise the same as for ``Argument``::

  v = TestFunction(element)
  u = TrialFunction(element)
  v, q = TestFunctions(TH)
  u, p = TrialFunctions(TH)


Meshes and function spaces
--------------------------

A mesh uses a vector-valued coordinate element to describe the map
from the reference cell to each physical cell. Given this element and
a scalar finite element from an element library, construct a space and
its test and trial functions as follows::

  mesh = Mesh(coordinate_element)
  V = FunctionSpace(mesh, element)
  v = TestFunction(V)
  u = TrialFunction(V)

The element's ``sobolev_space`` describes its conformity. For example,
``H1`` requires square-integrable first derivatives, ``HCurl`` a
square-integrable curl and ``HDiv`` a square-integrable divergence.
``L2`` requires only square integrability.

The element's ``pullback`` determines how reference values are
transformed. For a cell map :math:`F` with square Jacobian :math:`J`,
the following mappings give the physical value :math:`u(F(X))` from
the reference value :math:`\hat u(X)`.

* ``identity_pullback`` leaves the value unchanged.
* ``covariant_piola`` gives :math:`J^{-T}\hat u`, preserving tangential
  line integrals for curl-conforming elements.
* ``contravariant_piola`` gives :math:`J\hat u/\det J`, preserving
  oriented fluxes for divergence-conforming elements.

Mixed and dual spaces
---------------------

Use ``MixedFunctionSpace`` to form a product space while keeping its
component spaces separate. For example, given another space
``Q``, form a block diagonal mass operator::

  W = MixedFunctionSpace(V, Q)
  v, q = TestFunctions(W)
  u, p = TrialFunctions(W)
  mass = inner(u, v)*dx + inner(p, q)*dx

Both test arguments have number 0 and both trial arguments have
number 1. The ``part`` of each argument identifies its component space.
Here, part 0 corresponds to ``V`` and part 1 to ``Q``. Thus
``q`` is equivalent to ``TestFunction(Q, part=1)``. With a single
``FunctionSpace`` on a mixed element, ``TestFunctions`` instead splits
one argument into its components.

The dual space :math:`V^*` consists of linear functionals on :math:`V`.
A ``Cofunction`` represents a given member of the dual space and a
``Coargument`` represents an argument in that space::

  Vstar = V.dual()
  b = Cofunction(Vstar)
  dual_test = Coargument(Vstar, 0)

The constructors ``Coefficient(Vstar)`` and ``TestFunction(Vstar)``
also produce a cofunction and a coargument, respectively.


Coefficient functions
---------------------

The data type ``Coefficient`` represents a function belonging to a given
finite element space, that is, a linear combination of basis functions
of the finite element space. A ``Coefficient`` must be declared for a
previously declared function space::

  f = Coefficient(V)

Note that the order in which ``Coefficient``\ s are declared is important,
directly reflected in the ordering they have among the arguments to each
``Form`` they are part of.

``Coefficient`` is used to represent user-defined functions, including, e.g.,
source terms, body forces, variable coefficients and stabilization terms.
UFL treats each ``Coefficient`` as a linear combination of unknown basis
functions with unknown coefficients, that is, UFL knows nothing about
the concrete basis functions of the element and nothing about the value
of the function.

.. note::

    Note that more than one function can be declared for the same
    ``FiniteElement``. The following example declares two ``Argument``\ s
    and two ``Coefficient``\ s for the same ``FiniteElement``::

      v = Argument(element)
      u = Argument(element)
      f = Coefficient(element)
      g = Coefficient(element)

For a ``Coefficient`` on a ``MixedElement`` (or ``VectorElement`` or
``TensorElement``), the function ``split`` can be used to extract function
values on subspaces, as illustrated here for a mixed Taylor--Hood element::

  up = Coefficient(TH)
  u, p = split(up)

There is a shorthand for this, whose use is similar to ``Arguments``, called
``Coefficients``::

  u, p = Coefficients(TH)

Spatially constant values can conveniently be represented by
``Constant``, ``VectorConstant``, and ``TensorConstant``::

  c0 = Constant(cell)
  v0 = VectorConstant(cell)
  t0 = TensorConstant(cell)

These three lines are equivalent with first defining
DG0 elements and then defining a ``Coefficient``
on each, illustrated here::

  DG0 = FiniteElement("Discontinuous Lagrange", cell, 0)
  DG0v = VectorElement("Discontinuous Lagrange", cell, 0)
  DG0t = TensorElement("Discontinuous Lagrange", cell, 0)

  c1 = Coefficient(DG0)
  v1 = Coefficient(DG0v)
  t1 = Coefficient(DG0t)

Interpolation and external operators
------------------------------------

A mathematical function such as ``sin`` acts point by point. To evaluate
``sin(f)`` at a point, you only need the value of ``f`` there. The same
is true of ``f**2``. But what if you want the result to belong to a
particular finite element space?

Suppose ``V`` is a space of piecewise linear Lagrange functions and
``f`` is a coefficient in ``V``. Squaring ``f`` can give a quadratic
function on each cell. To get a piecewise linear function ``g`` that
agrees with ``f**2`` at the nodes, use interpolation::

  g = interpolate(f**2, V)
  L = inner(g, TestFunction(V))*dx

For example, suppose ``f`` goes from 0 to 1 along an edge. At the
midpoint, ``f**2`` is 1/4. The interpolant ``g`` varies linearly
between the squared endpoint values 0 and 1, so its midpoint value
is 1/2.

The call to ``interpolate`` creates a symbolic ``Interpolate`` object.
If you have your own routine that takes ``f`` and ``g`` as inputs and
returns a function in ``V``, you can represent it in UFL with an
``ExternalOperator``::

  N = ExternalOperator(f, g, function_space=V)
  residual = inner(N, TestFunction(V))*dx

Both ``Interpolate`` and ``ExternalOperator`` are examples of
``BaseFormOperator``. They play two roles. In an integrand, you can
use their results just like coefficients, as with ``g`` and ``N`` above.
On their own, they are forms that the problem solving environment can
assemble to compute those results.

In these examples, each operator has one form argument. It represents
a linear functional that acts on the output in ``V``. You can write
this argument explicitly. For example, UFL represents
``interpolate(f**2, V)`` as ``Interpolate(f**2, Coargument(V.dual(), 0))``.

UFL can differentiate through an external operator symbolically.
The derivative multi-index counts derivatives with respect to each operand, so
``(1, 0)`` denotes the first partial derivative with respect to ``f``.
The problem solving environment must supply the numerical evaluation
of the operator and any derivatives used in assembly.


Basic Datatypes
===============

UFL expressions can depend on some other quantities in addition to the
functions and basis functions described above.

Literals and conversions
------------------------

UFL converts Python integers, real numbers and complex numbers to
scalar literals when combining them with expressions. Use ``as_ufl``
to convert a number explicitly. Conversely, ``float`` and ``complex``
can evaluate scalar expressions that need no coordinates or coefficient
values and have no free indices::

  a = as_ufl(3)
  b = float(a/2)                 # 1.5
  c = complex(a + 2j)            # (3+2j)

Use ``zero()`` for a scalar zero and supply dimensions for a zero
tensor. For example, ``zero(2, 3)`` and ``zero((2, 3))`` both have
shape ``(2, 3)``.

Cell and facet geometry
-----------------------

The physical coordinates ``SpatialCoordinate(mesh)`` form a vector.
For example, on a two-dimensional mesh, define a load varying with
the second coordinate and the outward flux of a vector field ``g``::

  x = SpatialCoordinate(mesh)
  L = sin(x[1])*v*dx
  n = FacetNormal(mesh)
  flux = dot(n, g)*ds

``FacetNormal`` is the outward normal to a facet of the current cell.
On an interior facet, select a side with ``n('+')`` or ``n('-')``.
For a surface mesh embedded in three dimensions, ``CellNormal(mesh)``
is normal to the surface cell itself.

All of the following scalar quantities take the mesh as their argument.

* ``CellVolume`` and ``FacetArea`` give the measures of the current
  cell and facet in their respective dimensions.
* ``CellDiameter`` is the greatest distance between two points in the
  cell. For a simplex, ``Circumradius`` is the radius of the sphere
  through its vertices.
* ``MinCellEdgeLength`` and ``MaxCellEdgeLength`` give the shortest and
  longest cell edge lengths. ``MinFacetEdgeLength`` and
  ``MaxFacetEdgeLength`` restrict the comparison to edges of a facet.

Jacobians
---------

For a map :math:`x = F(X)` from the reference cell to physical space,
``Jacobian(mesh)`` has entries :math:`J_{ij} = \partial x_i/\partial X_j`.
Use ``JacobianDeterminant(mesh)`` and ``JacobianInverse(mesh)`` for its
determinant and inverse. For a rectangular Jacobian of full column
rank, the corresponding measure factor is :math:`\sqrt{\det(J^T J)}`
and the left inverse is :math:`(J^T J)^{-1}J^T`.

For example, on a tetrahedral mesh the maps from a reference facet
and a reference ridge to physical space have Jacobians of shape
``(3, 2)`` and ``(3, 1)``, respectively::

  from ufl.geometry import FacetJacobian, CellFacetJacobian

  Jf = FacetJacobian(mesh)
  Jr = RidgeJacobian(mesh)

For ridges, use ``RidgeJacobianDeterminant`` and ``RidgeJacobianInverse``.
The facet equivalents, ``FacetJacobianDeterminant`` and
``FacetJacobianInverse``, are available from ``ufl.geometry``.
That module also provides ``CellFacetJacobian`` and ``CellRidgeJacobian``
for the intermediate maps into the reference cell. For example, the
chain rule gives ``Jf = Jacobian(mesh)*CellFacetJacobian(mesh)``.


Evaluation and substitution
---------------------------

For expressions that support point evaluation, call the expression
with a coordinate tuple and a mapping from terminals to their values.
For a scalar coefficient ``f`` on a two-dimensional mesh::

  x = SpatialCoordinate(mesh)
  expr = f*x[0] + x[1]
  value = expr((2.0, 3.0), {f: 4.0})     # 11.0
  fixed = replace(expr, {f: 4.0})
  value = fixed((2.0, 3.0))               # 11.0

``replace`` returns a new symbolic expression that can still be used
in a form. To evaluate one component of a tensor, supply the component
indices, for example ``x((2.0, 3.0), component=(1,))``.


Indexing and tensor components
==============================

UFL supports index notation, which is often a convenient way to
express forms. The basic principle of index notation is that summation
is implicit over indices repeated twice in each term of an expression.
The following examples illustrate the index notation, assuming that
each of the variables ``i`` and ``j`` has been declared as
a free ``Index``:

* ``v[i]*w[i]``: :math:`\sum_{i=0}^{n-1} v_i w_i = \mathbf{v}\cdot\mathbf{w}`

* ``Dx(v, i)*Dx(w, i)``:
  :math:`\sum_{i=0}^{d-1} \frac{\partial v}{\partial x_i} \frac{\partial w}{\partial x_i}
  = \nabla v \cdot \nabla w`

* ``Dx(v[i], i)``: :math:`\sum_{i=0}^{d-1}
  \frac{\partial v_i}{\partial x_i} = \nabla \cdot v`

* ``Dx(v[i], j)*Dx(w[i], j)``: :math:`\sum_{i=0}^{n-1} \sum_{j=0}^{d-1}
  \frac{\partial v_i}{\partial x_j} \frac{\partial w_i}{\partial x_j}
  = \nabla \mathbf{v} : \nabla \mathbf{w}`

Here we will try to very briefly summarize the basic concepts of tensor
algebra and index notation, just enough to express the operators in UFL.

Assuming an Euclidean space in :math:`d` dimensions with :math:`1 \le
d \le 3`, and a set of orthonormal basis vectors :math:`\mathbf{i}_i` for :math:`i
\in {0, \ldots, d-1 }`, we can define the dot product of any two basis
functions as

.. math::

   \mathbf{i}_{i} \cdot \mathbf{i}_{j} = \delta_{ij},

where :math:`\delta_{ij}` is the Kronecker delta

.. math::

   \delta_{ij}
   \equiv
   \begin{cases}
   1, \quad i = j, \\
   0, \quad \text{otherwise}.
   \end{cases}

A rank 1 tensor (vector) quantity :math:`\mathbf{v}` can be represented in
terms of unit vectors and its scalar components in that basis.  In tensor
algebra it is common to assume implicit summation over indices repeated
twice in a product:

.. math::

   \mathbf{v} = v_k \mathbf{i}_k \equiv \sum_k v_k \mathbf{i}_k.

Similarly, a rank two tensor (matrix) quantity :math:`\mathbf{A}` can
be represented in terms of unit matrices, that is outer products of
unit vectors:

.. math::

   \mathbf{A} = A_{ij} \mathbf{i}_i \mathbf{i}_j \equiv \sum_i \sum_j A_{ij} \mathbf{i}_i \mathbf{i}_j .

This generalizes to tensors of arbitrary rank:

.. math::

   \mathcal{C} &= C_\iota \mathbf{i}_{\iota_0} \otimes \cdots \otimes \mathbf{i}_{\iota_{r-1}} \\
    &\equiv \sum_{\iota_0} \cdots \sum_{\iota_{r-1}}
    C_\iota \mathbf{i}_{\iota_0}\otimes\cdots \otimes \mathbf{i}_{\iota_{r-1}},

where :math:`\mathcal{C}` is a rank :math:`r` tensor and :math:`\iota`
is a multi-index of length :math:`r`.

When writing equations on paper, a mathematician can easily switch
between the :math:`\mathbf{v}` and :math:`v_i` representations without
stating it explicitly. This is possible because of flexible notation
and conventions. In a programming language, we can't use the boldface
notation which associates :math:`\mathbf{v}` and :math:`v` by convention,
and we can't always interpret such conventions unambiguously.  Therefore,
UFL requires that an expression is explicitly mapped from its tensor
representation (:math:`\mathbf{v}`, :math:`\mathbf{A}`) to its component
representation (:math:`v_i`, :math:`A_{ij}`) and back.  This is done using
``Index`` objects, the indexing operator (``v[i]``) and the function
``as_tensor``.  More details on these follow.

In the following descriptions of UFL operator syntax, i-l and p-s are
assumed to be predefined indices, and unless otherwise specified the name
v refers to some vector valued expression, and the name A refers to some
matrix valued expression.  The name C refers to a tensor expression of
arbitrary rank.

Defining indices
----------------

A set of indices ``i``, ``j``, ``k``, ``l`` and ``p``, ``q``, ``r``,
``s`` are predefined, and these should be enough for many applications.
Examples will usually use these objects instead of creating new ones to
conserve space.

The data type ``Index`` represents an index used for subscripting
derivatives or taking components of non-scalar expressions.
To create indices you can either make a single one using ``Index()``
or make several at once conveniently using ``indices(n)``::

  i = Index()
  j, k, l = indices(3)

Each of these represents an ``index range`` determined by the context;
if used to subscript a tensor-valued expression, the range is given
by the shape of the expression, and if used to subscript a derivative,
the range is given by the dimension :math:`d` of the underlying shape
of the finite element space.  As we shall see below, indices can be a
powerful tool when used to define forms in tensor notation.


.. note:: Advanced usage

  If using UFL inside DOLFIN or another larger programming environment,
  it is a good idea to define your indices explicitly just before your
  form uses them, to avoid name collisions.  The definition of the
  predefined indices is simply::

    i, j, k, l = indices(4)
    p, q, r, s = indices(4)

.. note:: Advanced usage

  Note that in the old FFC notation, the definition ::

    i = Index(0)

  meant that the value of the index remained constant.  This does not mean
  the same in UFL, and this notation is only meant for internal usage.
  Fixed indices are simply integers instead::

    i = 0


Taking components of tensors
----------------------------

Basic fixed indexing of a vector valued expression v or matrix valued
expression A:

* ``v[0]``: component access, representing the scalar value of the first
  component of v

* ``A[0,1]``: component access, representing the scalar value of the
  first row, second column of A


Basic indexing:

* ``v[i]``: component access, representing the scalar value of some
  component of v
* ``A[i,j]``: component access, representing the scalar value of some
  component i,j of A

More advanced indexing:

* ``A[i,0]``: component access, representing the scalar value of some
  component i of the first column of A

* ``A[i,:]``: row access, representing some row i of A, i.e. rank(A[i,:]) == 1

* ``A[:,j]``: column access, representing some column j of A,
  i.e. rank(A[:,j]) == 1

* ``C[...,0]``: subtensor access, representing the subtensor of A with
  the last axis fixed, e.g., A[...,0] == A[:,0]

* ``C[j,...]``: subtensor access, representing the subtensor of A with
  the first axis fixed, e.g., A[j,...] == A[j,:]


Making tensors from components
------------------------------

If you have expressions for scalar components of a tensor and wish to
convert them to a tensor, there are two ways to do it. If you have a
single expression with free indices that should map to tensor axes,
like mapping :math:`v_k` to :math:`\mathbf{v}` or :math:`A_{ij}` to
:math:`\mathbf{A}`, the following examples show how this is done::

  vk = Identity(cell.geometric_dimension)[0,k]
  v = as_tensor(vk, (k,))

  Aij = v[i]*u[j]
  A = as_tensor(Aij, (i,j))

Here ``v`` will represent unit vector :math:`\mathbf{i}_0`, and ``A``
will represent the outer product of ``v`` and ``u``.

If you have multiple expressions without indices, you can build tensors
from them just as easily, as illustrated here::

  v = as_vector([1.0, 2.0, 3.0])
  A = as_matrix([[u[0], 0], [0, u[1]]])
  B = as_matrix([[a+b for b in range(2)] for a in range(2)])

Here ``v``, ``A`` and ``B`` will represent the expressions

.. math::

   \mathbf{v} &= \mathbf{i}_0 + 2 \mathbf{i}_1 + 3 \mathbf{i}_2, \\
   \mathbf{A} &= \begin{bmatrix} u_0 & 0 \\ 0 & u_1 \end{bmatrix}, \\
   \mathbf{B} &= \begin{bmatrix} 0 & 1 \\ 1 & 2 \end{bmatrix}.

Note that the function ``as_tensor`` generalizes from vectors to tensors
of arbitrary rank, while the alternative functions ``as_vector`` and
``as_matrix`` work the same way but are only for constructing vectors
and matrices.  They are included for readability and convenience.


Basis vectors and permutation symbols
-------------------------------------

``Identity(d)`` is the :math:`d\times d` identity matrix, with entries
:math:`\delta_{ij}`. To construct a vector or matrix with a single
unit entry, specify its zero-based indices followed by the dimension::

  e1 = unit_vector(1, 3)          # (0, 1, 0)
  E01 = unit_matrix(0, 1, 3)     # only entry (0, 1) is one
  e0, e1, e2 = unit_vectors(3)
  E00, E01, E10, E11 = unit_matrices(2)

``PermutationSymbol(d)`` is the rank-:math:`d` Levi-Civita tensor.
Its entries are zero for repeated indices, and otherwise the sign of
the permutation of :math:`(0,\ldots,d-1)`. For instance, in three
dimensions the cross product has components
:math:`(a\times b)_i = \epsilon_{ijk}a_j b_k`::

  epsilon = PermutationSymbol(3)
  c = as_vector(epsilon[i, j, k]*a[j]*b[k], i)


Implicit summation
------------------

Implicit summation can occur in only a few situations.  A product of
two terms that shares the same free index is implicitly treated as a
sum over that free index:

* ``v[i]*v[i]``: :math:`\sum_i v_i v_i`
* ``A[i,j]*v[i]*v[j]``: :math:`\sum_j (\sum_i A_{ij} v_i) v_j`

A tensor valued expression indexed twice with the same free index is
treated as a sum over that free index:

* ``A[i,i]``: :math:`\sum_i A_{ii}`
* ``C[i,j,j,i]``: :math:`\sum_i \sum_j C_{ijji}`

The spatial derivative, in the direction of a free index, of an expression
with the same free index, is treated as a sum over that free index:

* ``v[i].dx(i)``: :math:`\sum_i \frac{d(v_{i})}{dx_i}`
* ``A[i,j].dx(i)``: :math:`\sum_i \frac{d(A_{ij})}{dx_i}`

Note that these examples are some times written :math:`v_{i,i}` and
:math:`A_{ij,i}` in pen-and-paper index notation.


Basic algebraic operators
=========================

The basic algebraic operators ``+``, ``-``, ``*``, ``/`` can be used
freely on UFL expressions. They do have some requirements on their
operands, summarized here:

Addition or subtraction, ``a + b`` or ``a - b``:

* The operands ``a`` and ``b`` must have the same shape.
* The operands ``a`` and ``b`` must have the same set of free indices.

Division, ``a / b``:

* The operand ``b`` must be a scalar expression.

* The operand ``b`` must have no free indices.

* The operand ``a`` can be non-scalar with free indices, in which division
  represents scalar division of all components with the scalar ``b``.

Multiplication, ``a * b``:

* The only non-scalar operations allowed is scalar-tensor,
  matrix-vector and matrix-matrix multiplication.

* If either of the operands have any free indices, both must be scalar.

* If any free indices are repeated, summation is implied.


Basic nonlinear functions
=========================

Some basic nonlinear functions are also available, their meaning mostly
obvious.

The following functions are defined and should be imported from `ufl`


* ``sign(f)``: the sign of f (+1 or -1).

* ``sqrt(f)``: square root, :math:`\sqrt{f}`

* ``exp(f)``: exponential of f

* ``ln(f)``: natural logarithm of f

* ``cos(f)``: cosine of f

* ``sin(f)``: sine of f

* ``tan(f)``: tangent of f

* ``cosh(f)``: hyperbolic cosine of f

* ``sinh(f)``: hyperbolic sine of f

* ``tanh(f)``: hyperbolic tangent of f

* ``acos(f)``: inverse cosine of f

* ``asin(f)``: inverse sine of f

* ``atan(f)``: inverse tangent of f

* ``atan2(f1, f2)``: inverse tangent of (f1/f2)

* ``erf(f)``: error function of f, :math:`{2\over\sqrt{\pi}} \int_0^f \exp(-t^2) \mathop{dt}`

* ``bessel_J(nu, f)``: Bessel function of the first kind, :math:`J_\nu(f)`

* ``bessel_Y(nu, f)``: Bessel function of the second kind, :math:`Y_\nu(f)`

* ``bessel_I(nu, f)``: Modified Bessel function of the first kind, :math:`I_\nu(f)`

* ``bessel_K(nu, f)``: Modified Bessel function of the second kind, :math:`K_\nu(f)`

while the following Python built in functions can be used without an import statement

* ``abs(f)``: the absolute value of f.


* ``pow(f, g)`` or ``f**g``: f to the power g, :math:`f^g`


These functions do not accept non-scalar operands or operands with free
indices or ``Argument`` dependencies.


Tensor algebra operators
========================

Shape, diagonals and rotation
-----------------------------

``shape(A)`` gives the tuple of axis lengths and ``rank(A)`` counts
the axes. A scalar has shape ``()`` and rank zero. For a square matrix
``A``, ``diag_vector(A)`` extracts its diagonal as a vector and
``diag(A)`` sets all off-diagonal entries to zero. Applied to a
vector, ``diag`` builds a diagonal matrix::

  w = as_vector((2, 3))
  D = diag(w)                    # shape(D) is (2, 2), rank(D) is 2
  d = diag_vector(D)             # (2, 3)
  t = perp(w)                    # (-3, 2)

``perp`` rotates a two-dimensional vector counterclockwise by
:math:`\pi/2`, mapping :math:`(x,y)` to :math:`(-y,x)`.

Elementwise operations
----------------------

For tensors ``A`` and ``B`` of the same shape, ``elem_mult(A, B)``,
``elem_div(A, B)`` and ``elem_pow(A, B)`` multiply, divide and raise
to a power component by component. For example, entry :math:`ij`
of ``elem_pow(A, B)`` is :math:`A_{ij}^{B_{ij}}`. Use ``elem_op``
to apply any scalar operator to corresponding components of one
or more tensors of the same shape::

  S = elem_op(sin, A)
  M = elem_op(max_value, A, B)

``transpose``
-------------

The transpose of a matrix A can be written as::

  AT = transpose(A)
  AT = A.T
  AT = as_matrix(A[i,j], (j,i))

The definition of the transpose is

.. math::

   \mathtt{AT[i,j]} \leftrightarrow (A^{\top})_{ij} = A_{ji}

For transposing higher order tensor expressions, index notation can
be used::

  AT = as_tensor(A[i,j,k,l], (l,k,j,i))

``tr``
------

The trace of a matrix A is the sum of the diagonal entries.  This can
be written as::

  t = tr(A)
  t = A[i,i]

The definition of the trace is

.. math::

  \mathtt{tr(A)} \leftrightarrow \mathrm{tr} \mathbf{A} = A_{ii} = \sum_{i=0}^{n-1} A_{ii}.

``dot``
-------

The dot product of two tensors a and b can be written::

  # General tensors
  f = dot(a, b)

  # Vectors a and b
  f = a[i]*b[i]

  # Matrices a and b
  f = as_matrix(a[i,k]*b[k,j], (i,j))

The definition of the dot product of unit vectors is (assuming an
orthonormal basis for a Euclidean space):

.. math::

  \mathbf{i}_i \cdot \mathbf{i}_j = \delta_{ij}

where :math:`\delta_{ij}` is the Kronecker delta function.  The dot
product of higher order tensors follow from this, as illustrated with
the following examples.

An example with two vectors

.. math::

   \mathbf{v} \cdot \mathbf{u} = (v_i \mathbf{i}_i) \cdot (u_j \mathbf{i}_j)
        = v_i u_j (\mathbf{i}_i \cdot \mathbf{i}_j) = v_i u_j \delta_{ij} = v_i u_i


An example with a tensor of rank two

.. math::

  \mathbf{A} \cdot \mathbf{B}
  &= (A_{ij} \mathbf{i}_i \mathbf{i}_j) \cdot (B_{kl} \mathbf{i}_k \mathbf{i}_l) \\
  &= (A_{ij}B_{kl}) \mathbf{i}_i(\mathbf{i}_j \cdot \mathbf{i}_k) \mathbf{i}_l \\
  &= (A_{ij}B_{kl}\delta_{jk}) \mathbf{i}_i \mathbf{i}_l \\
  &= A_{ik}B_{kl} \mathbf{i}_i \mathbf{i}_l.

This is the same as a matrix-matrix multiplication.

An example with a vector and a tensor of rank two

.. math::

   \mathbf{v} \cdot \mathbf{A}
   &= (v_j \mathbf{i}_j) \cdot (A_{kl} \mathbf{i}_k \mathbf{i}_l) \\
   &= (v_j A_{kl}) (\mathbf{i}_j \cdot \mathbf{i}_k) \mathbf{i}_l \\
   &= (v_j A_{kl}\delta_{jk}) \mathbf{i}_l \\
   &= v_k A_{kl} \mathbf{i}_l

This is the same as a vector-matrix multiplication.

This generalizes to tensors of arbitrary rank:
the dot product applies to the last axis of a and the first axis of b.
The tensor rank of the product is rank(a)+rank(b)-2.

``inner``
---------

The inner product is a contraction over all axes of a and b, that is the
sum of all component-wise products.  The operands must have exactly the
same dimensions. UFL conjugates the second operand. For two real
vectors the result is equivalent to the dot product.

If :math:`\mathbf{A}` and :math:`\mathbf{B}` are rank two tensors and
:math:`\mathcal{C}` and :math:`\mathcal{D}` are rank 3 tensors
their inner products are

.. math::
   \mathbf{A} : \mathbf{B}   &= A_{ij} B^*_{ij}
   \\
   \mathcal{C} : \mathcal{D} &= C_{ijk} D^*_{ijk}

Using UFL notation, for real values, the following sets of declarations are
equivalent::

  # Vectors
  f = dot(a, b)
  f = inner(a, b)
  f = a[i]*b[i]

  # Matrices
  f = inner(A, B)
  f = A[i,j]*B[i,j]

  # Rank 3 tensors
  f = inner(C, D)
  f = C[i,j,k]*D[i,j,k]

Note that, in the UFL notation, `dot` and `inner` products are not equivalent
for complex values.

``outer``
---------

The outer product of two tensors a and b can be written::

  A = outer(a, b)

The general definition of the outer product of two tensors
:math:`\mathcal{C}` of rank :math:`r` and :math:`\mathcal{D}` of rank
:math:`s` is

.. math::

   \mathcal{C} \otimes \mathcal{D}
    =
    C^*_{\iota^a_0 \ldots \iota^a_{r-1}} D_{\iota^b_0 \ldots\iota^b_{s-1}}
    \mathbf{i}_{\iota^a_0}\otimes\cdots\otimes\mathbf{i}_{\iota^a_{r-2}}
    \otimes
    \mathbf{i}_{\iota^b_1} \otimes \cdots \otimes \mathbf{i}_{\iota^b_{s-1}}

For consistency with the inner product, the complex conjugate is taken of the first operand.

Some examples with vectors and matrices are easier to understand:

.. math::

   \mathbf{v} \otimes \mathbf{u} = v^*_i u_j \mathbf{i}_i \mathbf{i}_j, \\
   \mathbf{v} \otimes \mathbf{B} = v^*_i B_{kl} \mathbf{i}_i \mathbf{i}_k \mathbf{i}_l, \\
   \mathbf{A} \otimes \mathbf{B} = A^*_{ij} B_{kl} \mathbf{i}_i \mathbf{i}_j \mathbf{i}_k \mathbf{i}_l .

The outer product of vectors is often written simply as

.. math::

   \mathbf{v} \otimes \mathbf{u} = \mathbf{v} \mathbf{u},

which is what we have done with :math:`\mathbf{i}_i \mathbf{i}_j` above.

The rank of the outer product is the sum of the ranks of the operands.

``cross``
---------

The operator ``cross`` accepts as arguments two logically vector-valued
expressions and returns a vector which is the cross product (vector
product) of the two vectors:

.. math::

   \mathtt{cross(v, w)} \leftrightarrow \mathbf{v} \times \mathbf{w}
  = (v_1 w_2 - v_2 w_1, v_2 w_0 - v_0 w_2, v_0 w_1 - v_1 w_0)

Note that this operator is only defined for vectors of length three.

``det``
-------

The determinant of a matrix A can be written as

::

  d = det(A)

``dev``
-------

The deviatoric part of matrix A can be written as

::

  B = dev(A)

The definition is

.. math::

  {\rm dev} \mathbf{A} = \mathbf{A} - \frac{\mathbf{A}_{ii}}{d} \mathbf{I}

where :math:`d` is the rank of matrix A and :math:`\mathbf{I}` is the identity matrix.

``sym``
-------

The symmetric part of A can be written as

::

  B = sym(A)

The definition is

.. math::

  {\rm sym} \mathbf{A} = \frac{1}{2}(\mathbf{A} + \mathbf{A}^T)

``skew``
--------

The skew symmetric part of A can be written as

::

  B = skew(A)

The definition is

.. math::

   {\rm skew} \mathbf{A} = \frac{1}{2}(\mathbf{A} - \mathbf{A}^T)


``cofac``
---------

The cofactor of a matrix A can be written as

::

  B = cofac(A)

The definition is

.. math::

   {\rm cofac} \mathbf{A} = \det (\mathbf{A}) \mathbf{A}^{-1}

The implementation of this is currently rather crude, with a hardcoded
symbolic expression for the cofactor.  Therefore, this is limited to 1x1,
2x2 and 3x3 matrices.

``inv``
-------

The inverse of matrix A can be written as

::

  Ainv = inv(A)

The implementation of this is currently rather crude, with a hardcoded
symbolic expression for the inverse.  Therefore, this is limited to 1x1,
2x2 and 3x3 matrices.


Differential Operators
======================

Three different kinds of derivatives are currently supported: spatial
derivatives, derivatives w.r.t. user defined variables, and derivatives
of a form or functional w.r.t. a function.


Basic spatial derivatives
-------------------------

Spatial derivatives hold a special physical meaning in partial differential equations
and there are several ways to express those. The basic way is::

  # Derivative w.r.t. x_2
  f = Dx(v, 2)
  f = v.dx(2)
  # Derivative w.r.t. x_i
  g = Dx(v, i)
  g = v.dx(i)

If ``v`` is a scalar expression, ``f`` here is the scalar derivative of
``v`` with respect to spatial direction :math:`z`.  If ``v`` has no free indices, ``g``
is the scalar derivative in spatial direction :math:`x_i`, and ``g``
has the free index ``i``.  This can be expressed compactly as :math:`v_{,i}`:

.. math::

   f = \frac{\partial v}{\partial x_2} = v_{,2}, \\
   g = \frac{\partial v}{\partial x_i} = v_{,i}.

If the expression to be differentiated w.r.t. :math:`x_i` has ``i``
as a free-index, implicit summation is implied::

  # Sum of derivatives w.r.t. x_i for all i
  g = Dx(v[i], i)
  g = v[i].dx(i)

Here ``g`` will represent the sum of derivatives
w.r.t. :math:`x_i` for all ``i``, that is

.. math::

   g = \sum_i \frac{\partial v}{\partial x_i} = v_{i,i}.

.. note::

    `v[i].dx(i)` and :math:`v_{i,i}` with compact notation denote implicit summation.


Compound spatial derivatives
----------------------------

UFL implements several common differential operators.  The notation is
simple and their names should be self-explanatory::

  Df = grad(f)
  df = div(f)
  cf = curl(v)
  rf = rot(f)

The operand ``f`` can have no free indices.

Gradient
--------

The gradient of a scalar :math:`u` is defined as

.. math::

   \mathrm{grad}(u) \equiv \nabla u =
   \sum_{k=0}^{d-1} \frac{\partial u}{\partial x_k} \mathbf{i}_k,

which is a vector of all spatial partial derivatives of :math:`u`.

The gradient of a vector :math:`\mathbf{v}` is defined as

.. math::

   \mathrm{grad}(\mathbf{v}) \equiv \nabla \mathbf{v}
   = \frac{\partial v_i}{\partial x_j} \mathbf{i}_i \mathbf{i}_j,

which, written componentwise, reads

.. math::

   \mathbf{A} = \nabla \mathbf{v}, \qquad A_{ij} = v_{i,j}

In general for a tensor :math:`\mathbf{A}` of rank :math:`r` the definition is

.. math::

   {\rm grad}(\mathbf{A}) \equiv \nabla \mathbf{A}
   = (\frac{\partial}{\partial x_i}) (A_\iota\mathbf{i}_{\iota_0}
   \otimes\cdots\otimes \mathbf{i}_{\iota_{r-1}}) \otimes \mathbf{i}_i
   = \frac{\partial A_\iota}{\partial x_i} \mathbf{i}_{\iota_0}
   \otimes \cdots \otimes \mathbf{i}_{\iota_{r-1}} \otimes \mathbf{i}_i,

where :math:`\iota` is a multi-index of length :math:`r`.

In UFL, the following pairs of declarations are equivalent::

  Dfi = grad(f)[i]
  Dfi = f.dx(i)

  Dvi = grad(v)[i, j]
  Dvi = v[i].dx(j)

  DAi = grad(A)[..., i]
  DAi = A.dx(i)

for a scalar expression ``f``, a vector expression ``v``, and a tensor
expression ``A`` of arbitrary rank.

Divergence
----------

The divergence of any nonscalar (vector or tensor) expression :math:`\mathbf{A}`
is defined as the contraction of the partial derivative over the last
axis of the expression.

The divergence of a vector :math:`\mathbf{v}` is defined as

.. math::

   \mathrm{div}(\mathbf{v}) \equiv \nabla\cdot\mathbf{v}
   = \sum_{k=0}^{d-1}\frac{\partial v_i}{\partial x_i}

In UFL, the following declarations are equivalent::

  dv = div(v)
  dv = v[i].dx(i)

  dA = div(A)
  dA = A[..., i].dx(i)

for a vector expression v and a tensor expression A.

Curl and rot
------------

The operator ``curl`` or ``rot`` accepts as argument a vector-valued expression
and returns its curl

.. math::

    \mathrm{curl}(\mathbf{v}) = \nabla \times \mathbf{v}
      = (\frac{\partial v_2}{\partial x_1} - \frac{\partial v_1}{\partial x_2},
      \frac{\partial v_0}{\partial x_2} - \frac{\partial v_2}{\partial x_0},
      \frac{\partial v_1}{\partial x_0} - \frac{\partial v_0}{\partial x_1}).

.. note::
    The `curl` or `rot` operator is only defined for vectors of length three.

In UFL, the following declarations are equivalent::

  omega = curl(v)
  omega = rot(v)


Derivative index conventions
----------------------------

For a vector :math:`u` and a matrix :math:`A`, the position of the
derivative index distinguishes the two gradient and divergence
conventions. With :math:`\partial_i = \partial/\partial x_i`,

.. math::

   \begin{aligned}
   \operatorname{grad}(u)_{ij} &= \partial_j u_i, &
   \operatorname{nabla\_grad}(u)_{ij} &= \partial_i u_j, \\
   \operatorname{div}(A)_i &= \partial_j A_{ij}, &
   \operatorname{nabla\_div}(A)_i &= \partial_j A_{ji}.
   \end{aligned}

Thus ``nabla_grad(u)`` is ``grad(u).T`` for a vector and
``nabla_div(A)`` is ``div(A.T)`` for a matrix. The gradients agree
for scalars and the divergences agree for vectors.

On a facet, ``Dn(f)`` differentiates along the outward normal,
contracting the last axis of ``grad(f)`` with the normal. For example,
``Dn(f)*v*ds`` integrates the normal derivative of a scalar field
weighted by ``v``.

Exterior derivative
-------------------

``exterior_derivative(f)`` chooses an operation from the Sobolev
space of the element of ``f``. For ``H1``, ``HCurl`` and ``HDiv``
it returns ``grad(f)``, ``curl(f)`` and ``div(f)``, respectively.
In one dimension the ``H1`` case returns ``grad(f)[0]``. For ``L2``
it returns ``f`` itself. Use this operator on a field whose element
UFL can identify, such as a coefficient or an argument.


Variable derivatives
--------------------

UFL also supports differentiation with respect to user defined
variables. A user defined variable can be any expression that is defined
as a variable.


The notation is illustrated here::

  # Define some arbitrary expression
  u = Coefficient(element)
  w = sin(u**2)

  # Annotate expression w as a variable that can be used by "diff"
  w = variable(w)

  # This expression is a function of w
  F = w**2

  # The derivative of expression F w.r.t. the variable w
  dF = diff(F, w)  # == 2*w

Note that the variable ``w`` still represents the same expression.

This can be useful for example to implement material laws in
hyperelasticity where the stress tensor is derived from a Helmholtz
strain energy function.

Currently, UFL does not implement time in any particular way,
but differentiation w.r.t. time can be done without this support
through the use of a constant variable t::

  t = variable(Constant(cell))
  f = sin(x[0])**2 * cos(t)
  dfdt = diff(f, t)


Functional derivatives
----------------------

The third and final kind of derivative are derivatives of functionals
or forms w.r.t. to a ``Coefficient``.  This is described in more detail in the
section `AD`_ about form transformations.

DG operators
============

UFL provides operators for implementation of discontinuous Galerkin
methods. These include the evaluation of the jump and average
of a function (or in general an expression) over the interior facets
(edges or faces) of a mesh.

Restriction: ``v('+')`` and ``v('-')``
-----------------------------------------------------------

When integrating over interior facets (``*dS``), one may restrict
expressions to the positive or negative side of the facet::

  element = FiniteElement("Discontinuous Lagrange", tetrahedron, 0)

  v = TestFunction(element)
  u = TrialFunction(element)

  f = Coefficient(element)

  a = f('+')*dot(grad(v)('+'), grad(u)('-'))*dS

Restriction may be applied to functions of any finite element space but
will only have effect when applied to expressions that are discontinuous
across facets.

Jump: ``jump(v)``
-----------------

The operator ``jump`` may be used to express the jump of a
function across a common facet of two cells. Two versions of the
``jump`` operator are provided.

If called with only one argument, then the ``jump`` operator
evaluates to the difference between the restrictions of the given
expression on the positive and negative sides of the facet:

.. math::

   \mathtt{jump(v)} \leftrightarrow [[ v ]] = v^+ - v^-

If the expression ``v`` is scalar, then ``jump(v)`` will also be
scalar, and if ``v`` is vector-valued, then ``jump(v)`` will also be
vector-valued.

If called with two arguments, ``jump(v, n)`` evaluates to the
jump in ``v`` weighted by ``n``. Typically, ``n`` will
be chosen to represent the unit outward normal of the facet (as seen
from each of the two neighboring cells). If ``v`` is scalar, then
``jump(v, n)`` is given by

.. math::

   \mathtt{jump(v, n)} \leftrightarrow [[ v ]]_n = v^+ n^+ + v^- n^-

If ``v`` is vector-valued, then ``jump(v, n)`` is given by

.. math::

   \mathtt{jump(v, n)} \leftrightarrow [[ v ]]_n = v^+ \cdot n^+ + v^- \cdot n^-

Thus, if the expression ``v`` is scalar, then ``jump(v, n)`` will
be vector-valued, and if ``v`` is vector-valued, then ``jump(v, n)`` will be scalar.

Average: ``avg(v)``
-------------------

The operator ``avg`` may be used to express the average
of an expression across a common facet of two cells:

.. math::

   \mathtt{avg(v)} \leftrightarrow [[ v ]] = \frac{1}{2} (v^+ + v^-)

The expression ``avg(v)`` has the same value shape as the expression ``v``.

Cell and facet averages
-----------------------

To average over a geometric entity, use ``cell_avg(v)`` on a cell
:math:`K` or ``facet_avg(v)`` on a facet :math:`F`. These compute
the following means component by component:

.. math::

   \frac{1}{|K|}\int_K v\,dx, \qquad
   \frac{1}{|F|}\int_F v\,ds.

For example, ``v - cell_avg(v)`` has zero mean on each cell.
The two-sided average ``avg(v)`` above is pointwise on the facet.

Conditional Operators
=====================

Conditional
-----------

UFL has limited support for branching, but for some PDEs it is needed.
The expression ``c`` in::

  c = conditional(condition, true_value, false_value)

evaluates to ``true_value`` at run-time if ``condition``
evaluates to true, or to ``false_value`` otherwise.

This corresponds to the C++ syntax ``(condition ? true_value: false_value)``,
or the Python syntax ``(true_value if condition else false_value)``.

Conditions
----------

* ``eq(a, b)`` must be used in place of the notation ``a == b``
* ``ne(a, b)`` must be used in place of the notation ``a != b``
* ``le(a, b)`` is equivalent to ``a <= b``
* ``ge(a, b)`` is equivalent to ``a >= b``
* ``lt(a, b)`` is equivalent to ``a < b``
* ``gt(a, b)`` is equivalent to ``a > b``

Combine symbolic conditions with ``And``, ``Or`` and ``Not``.
Python's ``and``, ``or`` and ``not`` attempt to evaluate truth values
immediately. For a real scalar field ``f``, the following conditions
describe complementary regions::

  inside = And(ge(f, 0), le(f, 1))
  outside = Or(lt(f, 0), gt(f, 1))
  indicator = conditional(Not(outside), 1, 0)

``min_value`` and ``max_value`` select the smaller and larger of two
real scalars pointwise. For instance, ``min_value(1, max_value(0, f))``
clips ``f`` to the interval :math:`[0,1]`.

.. _user-defined:

User-defined operators
======================

A user may define new operators, using standard Python syntax. As an
example, consider the strain-rate operator :math:`\epsilon` of linear elasticity,
defined by

.. math::

   \epsilon(v) = \frac{1}{2} (\nabla v + (\nabla v)^{\top}).

This operator can be implemented as a function using the Python ``def``
keyword::

  def epsilon(v):
      return 0.5*(grad(v) + grad(v).T)

Alternatively, using the shorthand ``lambda`` notation, the
strain operator may be defined as follows::

  epsilon = lambda v: 0.5*(grad(v) + grad(v).T)


Complex values
==============

UFL supports the definition of forms over either the real or the
complex field.  Indeed, UFL does not explicitly define whether
``Coefficient`` or ``Constant`` are real or complex. This is instead a
matter for the form compiler to define. The complex-valued finite
element spaces supported by UFL always have a real basis but complex
coefficients. A form compiler checks how each argument enters the
form when compiling in complex mode.

Complex operators
-----------------

* ``conj(f)`` :: complex conjugate of ``f``.
* ``imag(f)`` :: imaginary part of ``f``.
* ``real(f)`` :: real part of ``f``.

Sesquilinearity
---------------

``inner(a, b)`` conjugates its second operand, ``outer(a, b)``
conjugates its first and ``dot(a, b)`` conjugates neither. A complex
form must be conjugate-linear in the test function (argument 0)
and linear in the trial function (argument 1). For scalar fields::

  v = TestFunction(V)
  u = TrialFunction(V)
  a = inner(grad(u), grad(v))*dx
  L = f*conj(v)*dx

Here ``inner`` supplies the conjugation of the test function in ``a``.
For a vector load, use ``inner(f, v)`` or ``dot(f, conj(v))``.

Complex differentiation
-----------------------

For a real perturbation parameter :math:`t`, differentiating
:math:`\overline{w+t h}` at zero gives :math:`\overline h`.
Similarly, UFL propagates ``real`` and ``imag`` to the direction
when differentiating. For example, the directional derivative of
:math:`w\overline w` is :math:`h\overline w + w\overline h`.
This is only real-linear in :math:`h`. If ``h`` is a trial function,
the conjugated term violates the complex form convention. One can
formulate such problems using separate real and imaginary unknowns.

Complex values and conditionals
-------------------------------

Ordering comparisons (``lt``, ``gt``, ``le`` and ``ge``) require real
operands. When compiling complex forms, the compiler must be able to
establish that both operands are real. For example, use
``gt(real(f), 0)`` to test the sign of the real part of ``f``.


Compiling real forms
--------------------

When the compiler treats a form as real, the preprocessing stage will
discard all instances of ``conj`` and ``real`` in the form. Any
instances of ``imag`` or complex literal constants will cause an
exception.



Form Transformations
====================

When you have defined a ``Form``, you can derive new related
forms from it automatically. UFL defines a set of common
form transformations described in this section.


Form algebra and equations
--------------------------

``BaseForm`` is the common interface for integral forms (``Form``)
and other objects with form arguments. For example, ``Matrix(V, V)``
represents an assembled operator with row and column spaces ``V``.
UFL can represent a weighted sum of different form objects as a
``FormSum``, an application as an ``Action`` and a Hermitian transpose
as an ``Adjoint``. A ``ZeroBaseForm`` retains the arguments of a
vanishing form, so its arity is still known.

For example, combine a matrix with a mass form and apply the sum
to a coefficient::

  v = TestFunction(V)
  u = TrialFunction(V)
  w = Coefficient(V)
  A = Matrix(V, V)
  a = inner(u, v)*dx
  B = A + 2*a
  b = action(B, w)

Given a bilinear form ``a`` and a linear form ``L``, writing
``equation = a == L`` constructs an ``Equation`` with sides
``equation.lhs`` and ``equation.rhs``. Similarly, ``F == 0`` expresses
a residual equation. Solving the equation is left to the problem
solving environment.


Replacing arguments of a Form
-----------------------------

The function ``replace`` lets you replace terminal objects with
other values, using a mapping defined by a Python dictionary. This can be
used for example to replace a ``Coefficient`` with a fixed value for
optimized run-time evaluation.

Example::

  f = Coefficient(V)
  g = Coefficient(V)
  c = Constant(mesh)
  a = f*g*v*dx
  b = replace(a, { f: 3.14, g: c })

The replacement values must have the same basic properties as the original
values, in particular value shape and free indices.


Action of a form on a function
------------------------------

The action of a bilinear form :math:`a` is defined as

.. math::

   b(v; w) = a(v, w)

The action of a linear form :math:`L` is defined as

.. math::

   f(;w) = L(w)

This operation is implemented in UFL simply by replacing the rightmost
basis function (trial function for `a`, test function for `L`)
in a ``Form``, and is used like this::

  L = action(a, w)
  f = action(L, w)

For a coefficient ``w``, both ``a * w`` and ``a @ w`` denote
``action(a, w)``. Calling an integral form with positional arguments
replaces *all* its arguments in the order given by ``a.arguments()``.
For a bilinear form on a single space, ``a(w, w)`` replaces both
test and trial functions and produces a functional. To substitute
only a coefficient ``f`` in a load form, write ``L(coefficients={f: w})``.

To give a concrete example, these declarations are equivalent::

  a = inner(grad(u), grad(v))*dx
  L = action(a, w)

  a = inner(grad(u), grad(v))*dx
  L = inner(grad(w), grad(v))*dx

If a is a rank 2 form used to assemble the matrix A, L is a rank 1
form that can be used to assemble the vector :math:`b = Ax` directly.
This can be used to define both the form of a matrix and the form of its
action without code duplication, and for the action of a Jacobi matrix
computed using derivative.

If L is a rank 1 form used to assemble the vector b, f is a functional
that can be used to assemble the scalar value :math:`f = b \cdot w`
directly. This operation is sometimes used in, e.g., error control with L
being the residual equation and w being the solution to the dual problem.
(However, the discrete vector for the assembled residual equation will
typically be available, so doing the dot product using linear algebra
would be faster than using this feature.)


Energy norm of a bilinear form
-------------------------------

The functional representing the energy norm :math:`|v|_A = v^T A v` of
a matrix A assembled from a form :math:`a` can be computed with::

  f = energy_norm(a, w)

which is equivalent to::

  f = action(action(a, w), w)


Adjoint of a bilinear form
---------------------------

The adjoint :math:`a'` of a bilinear form :math:`a` is defined as

.. math::

   a'(u,v) = a(v,u).

This operation is implemented in UFL simply by swapping test and trial
functions in a ``Form``, and is used like this::

  aprime = adjoint(a)


Linear and bilinear parts of a form
-----------------------------------

Sometimes it is useful to write an equation on the format

.. math::

   a(v,u) - L(v) = 0.

Before assembly, we need to extract the forms corresponding to the left
hand side and right hand side. This corresponds to extracting the bilinear and linear
terms of the form respectively, or separating the terms that depend on both a test
and a trial function on one side and the terms that depend on only a
test function on the other.

This is easily done in UFL using ``lhs`` and ``rhs``::

  b = u*v*dx - f*v*dx
  a, L = lhs(b), rhs(b)

Note that ``rhs`` multiplies the extracted terms by -1,
corresponding to moving them from left to right, so this is equivalent to

::

  a = u*v*dx
  L = f*v*dx

As a slightly more complicated example, this formulation::

  F = v*(u - w)*dx + k*dot(grad(v), grad(0.5*(w + u)))*dx
  a, L = lhs(F), rhs(F)

is equivalent to

::

  a = v*u*dx + k*dot(grad(v), 0.5*grad(u))*dx
  L = v*w*dx - k*dot(grad(v), 0.5*grad(w))*dx


Use ``system(F)`` to obtain ``(lhs(F), rhs(F))`` in one call.
``functional(F)`` extracts the terms independent of all form arguments.
For example, for real scalar fields::

  F = u*v*dx - f*v*dx + f**2*dx
  a, L = system(F)
  energy = functional(F)         # f**2*dx

For the mixed mass form above, ``extract_blocks(mass)`` returns
the block structure. To select one block, specify the test space
index followed by the trial space index. For example,
``extract_blocks(mass, 1, 1)`` selects the mass form on ``Q``.


.. _AD:

Automatic functional differentiation
------------------------------------

UFL can compute derivatives of functionals or forms w.r.t. to a
``Coefficient``.  This functionality can be used for example to linearize
your nonlinear residual equation automatically, or derive a linear system
from a functional, or compute sensitivity vectors w.r.t. some coefficient.

A functional can be differentiated to obtain a linear form,

.. math::

   F(v; w) = \frac{d}{dw} f(;w)

and a linear form can be differentiated to obtain the bilinear form
corresponding to its Jacobi matrix.

.. note::
   Note  that by "linear form" we only mean a form that is linear
   in its test function, not in the function you differentiate with respect to.

.. math::

   J(v, u; w) = \frac{d}{dw} F(v; w).

The UFL code to express this is (for a simple functional
:math:`f(w)=\int_\Omega \frac 1 2 w^2\,dx`)

::

  f = (w**2)/2 * dx
  F = derivative(f, w, v)
  J = derivative(F, w, u)

which is equivalent to

::

  f = (w**2)/2 * dx
  F = w*v*dx
  J = u*v*dx

Assume in the following examples that

::

  v = TestFunction(element)
  u = TrialFunction(element)
  w = Coefficient(element)

The stiffness matrix can be computed from the functional
:math:`\int_\Omega \nabla w : \nabla w \, dx`, by

::

  f = inner(grad(w), grad(w))/2 * dx
  F = derivative(f, w, v)
  J = derivative(F, w, u)

which is equivalent to

::

  f = inner(grad(w), grad(w))/2 * dx
  F = inner(grad(w), grad(v)) * dx
  J = inner(grad(u), grad(v)) * dx

Note that here the basis functions are provided explicitly, which is
sometimes necessary, e.g., if part of the form is linearlized manually
as in

::

  g = Coefficient(element)
  f = inner(grad(w), grad(w))*dx
  F = derivative(f, w, v) + dot(w-g,v)*dx
  J = derivative(F, w, u)

Derivatives can also be computed w.r.t. functions in mixed spaces.
Consider this example, an implementation of the harmonic map equations
using automatic differentiation::

  X = VectorElement("Lagrange", cell, 1)
  Y = FiniteElement("Lagrange", cell, 1)

  x = Coefficient(X)
  y = Coefficient(Y)

  L = inner(grad(x), grad(x))*dx + dot(x,x)*y*dx

  F = derivative(L, (x,y))
  J = derivative(F, (x,y))

Here ``L`` is defined as a functional with two coefficient functions
``x`` and ``y`` from separate finite element spaces.  However, ``F`` and
``J`` become linear and bilinear forms respectively with basis functions
defined on the mixed finite element

::

  M = X + Y

There is a subtle difference between defining ``x`` and ``y``
separately and this alternative implementation
(reusing the elements ``X``, ``Y``, ``M``)::

  u = Coefficient(M)
  x, y = split(u)

  L = inner(grad(x), grad(x))*dx + dot(x,x)*y*dx

  F = derivative(L, u)
  J = derivative(F, u)

The difference is that the forms here have *one* coefficient function
``u`` in the mixed space, and the forms above have *two* coefficient
functions ``x`` and ``y``.


Dependent coefficients
----------------------

By default, UFL treats distinct coefficients as independent. If a
scalar coefficient ``g`` stores the square of another coefficient
``w``, supply its derivative to include the chain rule::

  w = Coefficient(V)
  g = Coefficient(V)
  h = TrialFunction(V)
  v = TestFunction(V)
  F = g*v*dx
  J = derivative(F, w, h, coefficient_derivatives={g: 2*w})

The mapping supplies :math:`dg/dw`. UFL applies it to the direction
``h``, giving :math:`\int_\Omega 2whv\,dx`.

Coordinate derivatives
----------------------

For ``x = SpatialCoordinate(mesh)``, ``diff(f, x)`` gives the spatial
gradient of a field. To differentiate an integral as the mesh moves,
use ``derivative`` with a direction in the coordinate space::

  x = SpatialCoordinate(mesh)
  X = FunctionSpace(mesh, mesh.ufl_coordinate_element())
  h = TestFunction(X)
  volume = 1*dx(domain=mesh)
  dvolume = derivative(volume, x, h)

This shape derivative measures the change in volume under
:math:`x \mapsto x + t h(x)`. On a full-dimensional mesh it equals
:math:`\int_\Omega \operatorname{div} h\,dx`, even though the integrand
is constant.

Parameter sensitivities
-----------------------

Suppose :math:`A(s)w(s)=b(s)` depends on a scalar parameter :math:`s`.
Differentiation gives :math:`A w' = b' - A'w`. Mark the parameter
with ``variable`` before building the forms and represent the
solution by a coefficient ``w``::

  s = variable(Constant(mesh))
  a = s*inner(u, v)*dx
  L = inner(f, v)*dx
  w = Coefficient(V)
  dL = sensitivity_rhs(a, w, L, s)

The result is ``diff(L, s) - action(diff(a, s), w)``. Use the original
bilinear form ``a`` with this right-hand side to solve for the
sensitivity.


Combining form transformations
------------------------------

Form transformations can be combined freely.  Note that, to do this,
derivatives are usually evaluated before applying (e.g.) the action of
a form, because ``derivative`` changes the arity of the form::

  element = FiniteElement("CG", cell, 1)
  w = Coefficient(element)
  f = w**4/4*dx(0) + inner(grad(w), grad(w))*dx(1)
  F = derivative(f, w)
  J = derivative(F, w)
  Ja = action(J, w)
  Jp = adjoint(J)
  Jpa = action(Jp, w)
  g = Coefficient(element)
  Jnorm = energy_norm(J, g)


Form files
==========

UFL forms and elements can be collected in a *form file*. Form files
are standard Python files which usually import entire UFL namespace.
Form compilers will typically execute this file with
the global UFL namespace available, and extract forms and elements
that are defined after execution.  The compilers do not compile all
forms and elements that are defined in file, but only those that
are "exported".  A finite element with the variable name ``element``
is exported by default, as are forms with the names ``M``, ``L``, and
``a``. The default form names are intended for a functional, linear form,
and bilinear form respectively.

To export multiple forms and elements or use other names, an explicit
list with the forms and elements to export can be defined. Simply write

::

  elements = [V, P, TH]
  forms = [a, L, F, J, L2, H1]

at the end of the file to export the elements and forms held by these
variables.
