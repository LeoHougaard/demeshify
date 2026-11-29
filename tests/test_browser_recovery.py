import json

import cadquery as cq
import numpy as np
import pytest
import trimesh

from app import surface_reconstruction
from app.browser_conversion import convert
from app.step import load_step_shape
from app.surface_brep import SurfaceBRepResult
from app.surface_graph import FreeformPatch, SurfaceGraph


def test_open_freeform_browser_fit_keeps_diagnostic_without_scoring(tmp_path, monkeypatch):
    path = tmp_path / "input.stl"
    trimesh.creation.box(extents=(2, 3, 4)).export(path)
    face = cq.Workplane("XY").box(2, 3, 4).faces(">Z").val()
    graph = SurfaceGraph(freeform_patches=[
        FreeformPatch("freeform-001", np.array([0, 1]), np.arange(4), face.Area(), []),
    ])
    result = SurfaceBRepResult(
        shape=face, graph=graph, surface_counts={"freeform": 1},
        face_count=1, solid_count=0, free_edge_count=4,
        sewing_tolerance=0.001, valid=True, closed=False,
    )
    monkeypatch.setattr(surface_reconstruction, "recover_prismatic_solid", lambda *_: None)
    monkeypatch.setattr(surface_reconstruction, "build_surface_brep", lambda *_: result)

    def unexpected_score(*args, **kwargs):
        pytest.fail("The open fitted diagnostic cannot be a delivered solid")

    monkeypatch.setattr(surface_reconstruction, "score_exported_shape", unexpected_score)
    outcome = json.loads(convert(str(path), path.name, "mm", "test", lambda _: None))

    assert outcome["pending_recovery"]
    assert outcome["report"]["status"] == "best_effort"
    assert outcome["report"]["score"] is None
    diagnostic = load_step_shape(tmp_path / "analytic_diagnostic.step")
    assert len(diagnostic.Faces()) == 1 and not diagnostic.Solids()
    assert (tmp_path / "analytic_diagnostic_report.json").is_file()
