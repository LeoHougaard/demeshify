from __future__ import annotations

from collections import Counter
from pathlib import Path

import cadquery as cq
import numpy as np
import trimesh

from app.mesh import load_mesh
from app.surface_graph import detect_surface_graph


def _graph(shape: cq.Workplane, path: Path, angular: float = 0.1):
    cq.exporters.export(shape, str(path), tolerance=0.02, angularTolerance=angular)
    return detect_surface_graph(load_mesh(path, path.name))


def test_chamfered_polygon_prism_is_all_planes(tmp_path):
    # Walls and chamfer strips meet at 22.5 degrees, shallow enough to join one
    # smooth region, yet every face of this part is a plane.
    prism = cq.Workplane("XY").polygon(8, 40).extrude(15).edges().chamfer(1.5)
    reference = len(prism.val().Faces())
    graph = _graph(prism, tmp_path / "prism.stl")
    assert Counter(patch.kind for patch in graph.patches) == Counter(plane=reference)


def test_smooth_loft_is_not_shredded_into_triangle_planes(tmp_path):
    loft = cq.Workplane("XY").rect(30, 20).workplane(offset=25).circle(8).loft()
    graph = _graph(loft, tmp_path / "loft.stl")
    planes = [patch for patch in graph.patches if patch.kind == "plane"]
    assert len(planes) == 2
    assert all(len(patch.face_indices) > 1 for patch in planes)


def test_lofted_tube_is_cut_into_single_boundary_charts(tmp_path):
    tube = (
        cq.Workplane("XY").ellipse(15, 8).workplane(offset=30).center(4, -3).circle(6).loft()
    )
    graph = _graph(tube, tmp_path / "tube.stl", angular=0.2)
    freeforms = [patch for patch in graph.patches if patch.kind == "freeform"]
    assert len(freeforms) >= 2
    assert all(len(patch.boundary_loops) == 1 for patch in freeforms)


def test_ascii_stl_rounding_gaps_are_closed(tmp_path):
    mesh = trimesh.creation.box(extents=(4, 3, 2))
    lines = ["solid box"]
    for index, face in enumerate(mesh.faces):
        lines.append("facet normal 0 0 0")
        lines.append("outer loop")
        for vertex in mesh.vertices[face]:
            values = [float(value) for value in vertex]
            if index == 0:
                # Print one corner a unit in the last place away, as some
                # ASCII writers do for the same vertex in different facets.
                values[0] = float(np.nextafter(values[0], np.inf))
            lines.append("vertex " + " ".join(repr(value) for value in values))
        lines.append("endloop")
        lines.append("endfacet")
    lines.append("endsolid box")
    path = tmp_path / "gap.stl"
    path.write_text("\n".join(lines), encoding="ascii")
    data = load_mesh(path, path.name)
    assert data.report.watertight and data.report.boundary_edge_count == 0
