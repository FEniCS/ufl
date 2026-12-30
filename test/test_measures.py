"""Tests of the various ways Measure objects can be created and used."""

from collections import UserList

import pytest
from mockobjects import MockMesh, MockMeshFunction
from utils import LagrangeElement

from ufl import Cell, Coefficient, FunctionSpace, Measure, Mesh, as_ufl, triangle


def test_construct_forms_from_default_measures():
    # Create defaults:
    dx = Measure("dx")
    # dE = Measure("dE")

    ds = Measure("ds")
    dS = Measure("dS")

    dr = Measure("dr")

    dP = Measure("dP")
    # dV = Measure("dV")

    ds_b = Measure("ds_b")
    ds_t = Measure("ds_t")
    ds_v = Measure("ds_v")
    dS_h = Measure("dS_h")
    dS_v = Measure("dS_v")

    # Check that names are mapped properly
    assert dx.integral_type() == "cell"
    # assert dE.integral_type() == "macro_cell"

    assert ds.integral_type() == "exterior_facet"
    assert dS.integral_type() == "interior_facet"

    assert dr.integral_type() == "ridge"

    assert dP.integral_type() == "vertex"
    # TODO: Change dP to dV:
    # assert dP.integral_type() == "point"
    # assert dV.integral_type() == "vertex"

    # TODO: Remove firedrake hacks:
    assert ds_b.integral_type() == "exterior_facet_bottom"
    assert ds_t.integral_type() == "exterior_facet_top"
    assert ds_v.integral_type() == "exterior_facet_vert"
    assert dS_h.integral_type() == "interior_facet_horiz"
    assert dS_v.integral_type() == "interior_facet_vert"

    # Check that defaults are set properly
    assert dx.ufl_domain() is None
    assert dx.metadata() == {}

    # Check that we can create a basic form with default measure
    one = as_ufl(1)
    one * dx(Mesh(LagrangeElement(triangle, 1, (2,))))


def test_foo():
    # Define a manifold domain, allows checking gdim/tdim mixup errors
    gdim = 3
    tdim = 2
    cell = Cell("triangle")
    mymesh = MockMesh(9)
    mydomain = Mesh(LagrangeElement(cell, 1, (gdim,)), ufl_id=9, cargo=mymesh)

    assert cell.topological_dimension == tdim
    assert cell.cellname == "triangle"
    assert mydomain.topological_dimension == tdim
    assert mydomain.geometric_dimension == gdim
    assert mydomain.ufl_cell() == cell
    assert mydomain.ufl_id() == 9
    assert mydomain.ufl_cargo() == mymesh

    # Define a coefficient for use in tests below
    V = FunctionSpace(mydomain, LagrangeElement(cell, 1))
    f = Coefficient(V)

    # Test definition of a custom measure with explicit parameters
    metadata = {"opt": True}
    mydx = Measure("dx", domain=mydomain, subdomain_id=3, metadata=metadata)
    assert mydx.ufl_domain().ufl_id() == mydomain.ufl_id()
    assert mydx.metadata() == metadata
    M = f * mydx

    # Compatibility:
    dx = Measure("dx")
    # domain=None,
    # subdomain_id="everywhere",
    # metadata=None)
    assert dx.ufl_domain() is None
    assert dx.subdomain_id() == "everywhere"

    # Set subdomain_id to "everywhere", still no domain set
    dxe = dx()
    assert dxe.ufl_domain() is None
    assert dxe.subdomain_id() == "everywhere"

    # Set subdomain_id to 5, still no domain set
    dx5 = dx(5)
    assert dx5.ufl_domain() is None
    assert dx5.subdomain_id() == 5

    # Check that original dx is untouched
    assert dx.ufl_domain() is None
    assert dx.subdomain_id() == "everywhere"

    # Set subdomain_id to (2,3), still no domain set
    dx23 = dx((2, 3))
    assert dx23.ufl_domain() is None
    assert dx23.subdomain_id(), 2 == 3

    # Map metadata to metadata, ffc interprets as before
    dxm = dx(metadata={"dummy": 123})
    # assert dxm.metadata() == {"dummy":123}
    assert dxm.metadata() == {"dummy": 123}  # Deprecated, TODO: Remove

    assert dxm.ufl_domain() is None
    assert dxm.subdomain_id() == "everywhere"

    # dxm = dx(metadata={"dummy":123})
    # assert dxm.metadata() == {"dummy":123}
    dxm = dx(metadata={"dummy": 123})
    assert dxm.metadata() == {"dummy": 123}

    assert dxm.ufl_domain() is None
    assert dxm.subdomain_id() == "everywhere"

    # Mock some dolfin data structures
    dx = Measure("dx")
    ds = Measure("ds")
    dS = Measure("dS")
    mesh = MockMesh(8)
    cell_domains = MockMeshFunction(1, mesh)
    exterior_facet_domains = MockMeshFunction(2, mesh)
    interior_facet_domains = MockMeshFunction(3, mesh)

    dxd = dx(subdomain_data=cell_domains)
    dsd = ds(subdomain_data=exterior_facet_domains)
    dSd = dS(subdomain_data=interior_facet_domains)
    # Current behaviour: no domain created, measure domain data is a single
    # object not a full dict
    assert dxd.ufl_domain() is None
    assert dsd.ufl_domain() is None
    assert dSd.ufl_domain() is None
    assert dxd.subdomain_data() is cell_domains
    assert dsd.subdomain_data() is exterior_facet_domains
    assert dSd.subdomain_data() is interior_facet_domains

    # Create some forms with these measures (used in checks below):
    Mx = f * dxd
    Ms = f**2 * dsd
    MS = f("+") * dSd
    M = f * dxd + f**2 * dsd + f("+") * dSd

    # Test extracting domain data from a form for each measure:
    (domain,) = Mx.ufl_domains()
    assert domain.ufl_id() == mydomain.ufl_id()
    assert domain.ufl_cargo() == mymesh
    assert len(Mx.subdomain_data()[mydomain]["cell"]) == 1
    assert Mx.subdomain_data()[mydomain]["cell"][0] == cell_domains

    (domain,) = Ms.ufl_domains()
    assert domain.ufl_cargo() == mymesh
    assert len(Ms.subdomain_data()[mydomain]["exterior_facet"]) == 1
    assert Ms.subdomain_data()[mydomain]["exterior_facet"][0] == exterior_facet_domains

    (domain,) = MS.ufl_domains()
    assert domain.ufl_cargo() == mymesh
    assert len(MS.subdomain_data()[mydomain]["interior_facet"]) == 1
    assert MS.subdomain_data()[mydomain]["interior_facet"][0] == interior_facet_domains

    # Test joining of these domains in a single form
    (domain,) = M.ufl_domains()
    assert domain.ufl_cargo() == mymesh
    assert len(M.subdomain_data()[mydomain]["cell"]) == 1
    assert M.subdomain_data()[mydomain]["cell"][0] == cell_domains
    assert len(M.subdomain_data()[mydomain]["exterior_facet"]) == 1
    assert M.subdomain_data()[mydomain]["exterior_facet"][0] == exterior_facet_domains
    assert len(M.subdomain_data()[mydomain]["interior_facet"]) == 1
    assert M.subdomain_data()[mydomain]["interior_facet"][0] == interior_facet_domains


@pytest.mark.parametrize("ids", [[], [1], [2, 3], ["left", "right"]])
@pytest.mark.parametrize("sequence_type", [list, tuple, UserList])
def test_sequence_subdomain_ids(ids, sequence_type):
    ids = sequence_type(ids)
    domain = Mesh(LagrangeElement(triangle, 1, (2,)))
    expected = Measure("dx", domain=domain, subdomain_id=tuple(ids))
    direct = Measure("dx", domain=domain, subdomain_id=ids)
    called = Measure("dx", domain=domain)(ids)
    reconstructed = Measure("dx", domain=domain).reconstruct(subdomain_id=ids)
    for measure in (direct, called, reconstructed):
        assert measure == expected
        assert hash(measure) == hash(expected)
        assert measure.subdomain_id() == tuple(ids)
        assert as_ufl(1) * measure == as_ufl(1) * expected


def test_range_subdomain_ids():
    assert Measure("dx", subdomain_id=range(1, 4)) == Measure("dx", subdomain_id=(1, 2, 3))
    assert Measure("dx", subdomain_id="everywhere").subdomain_id() == "everywhere"
    assert Measure("dx", subdomain_id="left").subdomain_id() == "left"


def test_list_subdomain_ids_are_copied():
    ids = [1, 2]
    measure = Measure("dx", subdomain_id=ids)
    original_hash = hash(measure)
    ids.append(3)
    assert measure.subdomain_id() == (1, 2)
    assert hash(measure) == original_hash


@pytest.mark.parametrize("ids", [[1, None], [1, 1.5], [[1]], [object()], b"ab"])
def test_invalid_list_subdomain_ids(ids):
    with pytest.raises(ValueError, match="Invalid subdomain_id"):
        Measure("dx", subdomain_id=ids)


def test_register_integral_type_default_restriction():
    from ufl.algorithms import compute_form_data
    from ufl.algorithms.apply_restrictions import (
        default_restriction_map as apply_default_restriction_map,
    )
    from ufl.measure import (
        default_restriction_map,
        integral_type_to_measure_name,
        measure_name_to_integral_type,
        register_integral_type,
    )

    assert apply_default_restriction_map is default_restriction_map

    # Register custom types and clean up afterwards to avoid leaking global state.
    added = [
        ("interior_facet_custom_test", "dS_ct", None, "+"),
        ("custom_restricted_test", "dCR_test", "+", "+"),
        ("custom_unrestricted_test", "dCU_test", None, None),
    ]
    try:
        register_integral_type("interior_facet_custom_test", "dS_ct")
        register_integral_type("custom_restricted_test", "dCR_test", default_restriction="+")
        register_integral_type("custom_unrestricted_test", "dCU_test", default_restriction=None)

        for itype, mname, _, expected in added:
            assert default_restriction_map[itype] == expected
            assert integral_type_to_measure_name[itype] == mname

        # Re-registering with the same restriction is allowed; conflicting raises.
        register_integral_type("custom_restricted_test", "dCR_test", default_restriction="+")
        with pytest.raises(ValueError, match="different default restriction"):
            register_integral_type("custom_restricted_test", "dCR_test", default_restriction="-")
        with pytest.raises(ValueError, match="Invalid default_restriction"):
            register_integral_type(
                "bad_restriction_test", "dBR_test", default_restriction="invalid"
            )
        assert "bad_restriction_test" not in integral_type_to_measure_name

        # Verify compute_form_data works on both custom interior_facet and explicit '+' types.
        domain = Mesh(LagrangeElement(triangle, 1, (2,)))
        V = FunctionSpace(domain, LagrangeElement(triangle, 1))
        u = Coefficient(V)
        for mname in ("dS_ct", "dCR_test"):
            fd = compute_form_data(
                u("+") * Measure(mname, domain=domain), do_apply_restrictions=True
            )
            assert len(fd.integral_data) == 1
    finally:
        for itype, mname, _, _ in added:
            integral_type_to_measure_name.pop(itype, None)
            measure_name_to_integral_type.pop(mname, None)
            default_restriction_map.pop(itype, None)
