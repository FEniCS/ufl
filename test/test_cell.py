import pytest

import ufl


def test_interval():
    cell = ufl.interval
    assert cell.num_vertices == 2
    assert cell.num_edges == 1
    assert cell.num_faces == 0


def test_triangle():
    cell = ufl.triangle
    assert cell.num_vertices == 3
    assert cell.num_edges == 3
    assert cell.num_faces == 1


def test_quadrilateral():
    cell = ufl.quadrilateral
    assert cell.num_vertices == 4
    assert cell.num_edges == 4
    assert cell.num_faces == 1


def test_tetrahedron():
    cell = ufl.tetrahedron
    assert cell.num_vertices == 4
    assert cell.num_edges == 6
    assert cell.num_faces == 4


def test_hexahedron():
    cell = ufl.hexahedron
    assert cell.num_vertices == 8
    assert cell.num_edges == 12
    assert cell.num_faces == 6


def test_pentatope():
    cell = ufl.pentatope
    assert cell.num_vertices == 5
    assert cell.num_edges == 10
    assert cell.num_faces == 10


def test_tesseract():
    cell = ufl.tesseract
    assert cell.num_vertices == 16
    assert cell.num_edges == 32
    assert cell.num_faces == 24


@pytest.mark.parametrize("cell", [ufl.interval])
def test_cells_1d(cell):
    assert cell.num_facets == cell.num_vertices
    assert cell.num_ridges == 0
    assert cell.num_peaks == 0


@pytest.mark.parametrize("cell", [ufl.triangle, ufl.quadrilateral])
def test_cells_2d(cell):
    assert cell.num_facets == cell.num_edges
    assert cell.num_ridges == cell.num_vertices
    assert cell.num_peaks == 0


@pytest.mark.parametrize("cell", [ufl.tetrahedron, ufl.hexahedron, ufl.prism, ufl.pyramid])
def test_cells_3d(cell):
    assert cell.num_facets == cell.num_faces
    assert cell.num_ridges == cell.num_edges
    assert cell.num_peaks == cell.num_vertices


@pytest.mark.parametrize("cell", [ufl.tesseract, ufl.pentatope])
def test_cells_4d(cell):
    assert cell.num_facets == cell.num_sub_entities(3)
    assert cell.num_ridges == cell.num_faces
    assert cell.num_peaks == cell.num_edges


def _names(cells):
    return sorted(c.cellname for c in cells)


@pytest.mark.parametrize(
    "cell,vertex_types,edge_types,face_types,volume_types",
    [
        (ufl.vertex, ["vertex"], [], [], []),
        (ufl.interval, ["vertex"], ["interval"], [], []),
        (ufl.triangle, ["vertex"], ["interval"], ["triangle"], []),
        (ufl.quadrilateral, ["vertex"], ["interval"], ["quadrilateral"], []),
        (ufl.tetrahedron, ["vertex"], ["interval"], ["triangle"], ["tetrahedron"]),
        (ufl.hexahedron, ["vertex"], ["interval"], ["quadrilateral"], ["hexahedron"]),
        (ufl.prism, ["vertex"], ["interval"], ["quadrilateral", "triangle"], ["prism"]),
        (ufl.pyramid, ["vertex"], ["interval"], ["quadrilateral", "triangle"], ["pyramid"]),
        (ufl.pentatope, ["vertex"], ["interval"], ["triangle"], ["tetrahedron"]),
        (ufl.tesseract, ["vertex"], ["interval"], ["quadrilateral"], ["hexahedron"]),
    ],
)
def test_entity_types_by_dimension(cell, vertex_types, edge_types, face_types, volume_types):
    assert _names(cell.vertex_types) == vertex_types
    assert _names(cell.edge_types) == edge_types
    assert _names(cell.face_types) == face_types
    assert _names(cell.sub_entity_types(3)) == volume_types


@pytest.mark.parametrize(
    "cell",
    [
        ufl.vertex,
        ufl.interval,
        ufl.triangle,
        ufl.quadrilateral,
        ufl.tetrahedron,
        ufl.hexahedron,
        ufl.prism,
        ufl.pyramid,
        ufl.pentatope,
        ufl.tesseract,
    ],
)
def test_entity_types_by_codimension(cell):
    tdim = cell.topological_dimension
    assert _names(cell.facet_types) == _names(cell.sub_entity_types(tdim - 1))
    assert _names(cell.ridge_types) == _names(cell.sub_entity_types(tdim - 2))
    assert _names(cell.peak_types) == _names(cell.sub_entity_types(tdim - 3))
    for types in (cell.vertex_types, cell.edge_types, cell.face_types):
        assert len(set(_names(types))) == len(types)


def test_tensorproductcell_entity_types():
    cell = ufl.TensorProductCell(ufl.interval, ufl.interval)
    assert _names(cell.vertex_types) == ["vertex"]
    assert _names(cell.face_types) == ["interval * interval"]


def test_tensorproductcell():
    orig = ufl.TensorProductCell(ufl.interval, ufl.interval)
    cell = orig.reconstruct()
    assert cell.sub_cells == orig.sub_cells
    assert cell.topological_dimension == orig.topological_dimension
