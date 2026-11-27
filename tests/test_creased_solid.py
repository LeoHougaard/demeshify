from collections import Counter

import cadquery as cq
import numpy as np
import pytest

from app.creased_solid import recover_creased_solid
from app.mesh import load_mesh
from app.step import load_step_shape
from app.surface_brep import export_surface_brep
from app.surface_graph import detect_surface_graph


def test_partition_recovers_counterbore_ending_on_a_curved_wall(tmp_path):
    body = cq.Solid.makeCylinder(8, 12).cut(cq.Solid.makeCylinder(5, 12))
    # Machine a flat spot on one side, then sink a transverse hole through it.
    flat = cq.Solid.makeBox(5, 20, 14, cq.Vector(7, -10, -1))
    origin, axis = cq.Vector(7, 0, 6), cq.Vector(-1, 0, 0)
    hole = cq.Solid.makeCylinder(1, 6, origin, axis)
    sink = cq.Solid.makeCone(2.5, 1, 1.5, origin, axis)
    body = body.cut(flat, sink.fuse(hole)).clean().rotate((0, 0, 0), (1, -2, 3), 53)
    stl = tmp_path / "input.stl"
    assert body.exportStl(str(stl), 0.02, 0.12, relative=False, parallel=False)
    data = load_mesh(stl, stl.name)
    result = recover_creased_solid(data, detect_surface_graph(data))
    assert result is not None
    export_surface_brep(result, tmp_path)
    reopened = load_step_shape(tmp_path / "reconstruction.step")
    assert reopened.isValid() and len(reopened.Solids()) == len(reopened.Shells()) == 1
    assert Counter(f.geomType() for f in reopened.Faces()) == Counter(
        f.geomType() for f in body.Faces()
    )
    assert reopened.Volume() == pytest.approx(body.Volume(), rel=1e-4)
    assert np.all(result.graph.face_patch_ids != "")
