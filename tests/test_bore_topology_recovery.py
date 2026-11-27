import numpy as np
import pytest
import trimesh
from OCP.BRepAdaptor import BRepAdaptor_Surface

from app.mesh import load_mesh
from app.step import load_step_shape
from app.surface_brep import build_bore_topology_brep, export_surface_brep
from app.surface_graph import detect_surface_graph


def test_only_complete_inward_cylinder_is_cut_from_faceted_stock(tmp_path):
    mesh = trimesh.creation.annulus(r_min=2, r_max=5, height=7, sections=64)
    mesh.apply_transform(trimesh.transformations.rotation_matrix(0.73, [1, 2, 3]))
    path = tmp_path / "tilted-ring.stl"
    mesh.export(path)
    data = load_mesh(path, path.name)
    graph = detect_surface_graph(data)
    assert len(graph.cylindrical_patches) == 2

    result = build_bore_topology_brep(data, graph)
    assert result is not None and result.faceted_fallback and result.faceted_face_count > 0
    assert result.surface_counts == {"cylinder": 1}
    export_surface_brep(result, tmp_path)
    shape = load_step_shape(tmp_path / "reconstruction.step")
    assert shape.isValid() and len(shape.Solids()) == len(shape.Shells()) == 1
    cylinders = [BRepAdaptor_Surface(f.wrapped) for f in shape.Faces()
                 if f.geomType() == "CYLINDER"]
    assert len(cylinders) == 1
    assert cylinders[0].Cylinder().Radius() == pytest.approx(2, abs=0.0001)
    assert cylinders[0].LastUParameter() - cylinders[0].FirstUParameter() == pytest.approx(2*np.pi)
    assert not shape.Solids()[0].isInside((0, 0, 0))


def test_incomplete_cylindrical_wall_cannot_authorize_cut(tmp_path):
    mesh = trimesh.creation.annulus(r_min=2, r_max=5, height=7, sections=64)
    path = tmp_path / "partial.stl"
    mesh.export(path)
    data = load_mesh(path, path.name)
    graph = detect_surface_graph(data)
    bore = min(graph.cylindrical_patches, key=lambda patch: patch.radius)
    # Very similar endpoint heights and radii, but a missing angular sector.
    bore.boundary_loops = [np.vstack([loop[:20], loop[0]]) for loop in bore.boundary_loops]
    assert build_bore_topology_brep(data, graph) is None
