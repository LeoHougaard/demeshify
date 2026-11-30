from __future__ import annotations

from collections import Counter
from pathlib import Path

import cadquery as cq
import numpy as np
import pytest
from OCP.gp import gp_Ax3, gp_Cylinder, gp_Dir, gp_Pnt, gp_Sphere

from app.mesh import load_mesh
from app.surface_brep import _SurfaceModel, _tangent_trim_curves, build_surface_brep
from app.surface_graph import detect_surface_graph


def _mesh(shape: cq.Workplane, path: Path, tolerance: float = 0.02, angular: float = 0.1):
    cq.exporters.export(shape, str(path), tolerance=tolerance, angularTolerance=angular)
    return load_mesh(path, path.name)


def _kinds(graph) -> Counter:
    return Counter(patch.kind for patch in graph.patches)


def test_rounded_box_blend_network_splits_into_exact_primitives(tmp_path):
    data = _mesh(cq.Workplane("XY").box(40, 30, 20).edges().fillet(3), tmp_path / "box.stl")
    graph = detect_surface_graph(data)
    assert _kinds(graph) == Counter(plane=6, cylinder=12, sphere=8)
    spheres = [patch for patch in graph.patches if patch.kind == "sphere"]
    # Ownership settles on the exact tangent circles, so every corner sphere
    # owns the same octant whichever end of the fillet cylinders it sits on.
    assert len({len(patch.face_indices) for patch in spheres}) == 1
    for patch in spheres:
        assert patch.radius == pytest.approx(3.0, abs=0.01)


def test_coarse_rounded_box_still_splits_into_exact_primitives(tmp_path):
    # At this angular tolerance a corner sphere has only a few triangles per
    # quadrant, so their centroids lie well inside the sphere.
    box = cq.Workplane("XY").box(40, 30, 20).edges().fillet(3)
    graph = detect_surface_graph(_mesh(box, tmp_path / "coarse.stl", angular=0.3))
    assert _kinds(graph) == Counter(plane=6, cylinder=12, sphere=8)


def test_walls_beside_a_top_fillet_are_planes(tmp_path):
    plate = cq.Workplane("XY").box(76, 24, 5).faces(">Z").edges().fillet(0.85)
    graph = detect_surface_graph(_mesh(plate, tmp_path / "plate.stl"))
    assert _kinds(graph) == Counter(plane=6, cylinder=4)


def test_filleted_and_chamfered_plate_recovers_cone_chamfers(tmp_path):
    part = (
        cq.Workplane("XY").box(50, 40, 10).edges("|Z").fillet(4)
        .faces(">Z").edges("not %CIRCLE").chamfer(1.5)
    )
    result = build_surface_brep(_mesh(part, tmp_path / "plate.stl"))
    kinds = Counter(face.geomType() for face in result.shape.Faces())
    assert kinds == Counter(PLANE=10, CYLINDER=4, CONE=4)


def test_genuine_freeform_skips_the_blend_peel(tmp_path):
    loft = (
        cq.Workplane("XY").rect(20, 20).workplane(offset=15).circle(6)
        .workplane(offset=15).rect(12, 18).loft(ruled=False)
    )
    graph = detect_surface_graph(_mesh(loft, tmp_path / "loft.stl"))
    assert _kinds(graph)["freeform"] >= 1


def _model(surface) -> _SurfaceModel:
    return _SurfaceModel(patch=None, surface=None, elementary=surface)


def test_tangent_sphere_and_cylinder_share_an_exact_circle():
    axis = gp_Ax3(gp_Pnt(0, 0, 0), gp_Dir(1, 0, 0))
    cylinder = gp_Cylinder(axis, 3.0)
    sphere = gp_Sphere(gp_Ax3(gp_Pnt(17, 0, 0), gp_Dir(0, 0, 1)), 3.0)
    curves = _tangent_trim_curves(_model(sphere), _model(cylinder), 1e-3)
    assert len(curves) == 1
    circle = curves[0].Circ()
    assert circle.Radius() == pytest.approx(3.0)
    assert np.allclose(circle.Location().Coord(), (17, 0, 0))
    offset = gp_Sphere(gp_Ax3(gp_Pnt(17, 0.5, 0), gp_Dir(0, 0, 1)), 3.0)
    assert _tangent_trim_curves(_model(offset), _model(cylinder), 1e-3) == []
