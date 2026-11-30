"""Dense models stop before per-triangle faceting explodes, and stay verified."""

from types import SimpleNamespace

import numpy as np
import pytest
import trimesh

import app.surface_brep as surface_brep
import app.surface_reconstruction as surface_reconstruction
from app.mesh import load_mesh
from app.surface_brep import DenseFacetingAbort, build_surface_brep


def _blob(subdivisions=3):
    mesh = trimesh.creation.icosphere(subdivisions=subdivisions, radius=10)
    direction = mesh.vertices / np.linalg.norm(mesh.vertices, axis=1, keepdims=True)
    mesh.vertices *= (1 + 0.2 * np.sin(3 * direction[:, 0]) * np.cos(2 * direction[:, 1]))[
        :, None
    ]
    return mesh


def test_facet_budget_stops_before_building_facets(tmp_path, monkeypatch):
    path = tmp_path / "blob.stl"
    _blob().export(path)
    data = load_mesh(path, path.name)
    built = []
    original = surface_brep._faceted_residual_faces
    monkeypatch.setattr(
        surface_brep, "_faceted_residual_faces",
        lambda *args, **kwargs: built.append(1) or original(*args, **kwargs),
    )
    with pytest.raises(DenseFacetingAbort, match="10-facet budget"):
        build_surface_brep(data, facet_budget=10)
    # Freeform residuals are checked before any facet is constructed.
    assert not built


def test_small_inputs_never_receive_a_facet_budget(tmp_path, monkeypatch):
    path = tmp_path / "box.stl"
    trimesh.creation.box(extents=(7, 5, 3)).export(path)
    budgets = []
    original = surface_reconstruction.build_surface_brep

    def recording(data, update=None, **kwargs):
        budgets.append(kwargs.get("facet_budget"))
        return original(data, update, **kwargs)

    monkeypatch.setattr(surface_reconstruction, "build_surface_brep", recording)
    monkeypatch.setattr(surface_reconstruction, "recover_prismatic_solid", lambda *_: None)
    report = surface_reconstruction._reconstruct_surfaces_direct("small", path, path.name)
    assert report.status == "complete"
    assert budgets and all(budget is None for budget in budgets)  # keyword omitted


def _dense_box(tmp_path):
    mesh = trimesh.creation.box(extents=(30, 20, 10))
    for _ in range(4):
        mesh = mesh.subdivide()
    path = tmp_path / "input.stl"
    mesh.export(path)
    return path, len(mesh.faces)


def test_dense_model_uses_a_verified_working_mesh(tmp_path, monkeypatch):
    path, triangles = _dense_box(tmp_path)
    monkeypatch.setattr(surface_reconstruction, "FACET_BUDGET", 1_000)
    monkeypatch.setattr(surface_reconstruction, "WORKING_MESH_TRIANGLES", (1_500,))
    monkeypatch.setattr(surface_reconstruction, "recover_prismatic_solid", lambda *_: None)
    original = surface_reconstruction.build_surface_brep

    def full_resolution_explodes(data, update=None, **kwargs):
        if len(data.mesh.faces) == triangles:
            raise DenseFacetingAbort("simulated dense residual")
        return original(data, update, **kwargs)

    monkeypatch.setattr(surface_reconstruction, "build_surface_brep", full_resolution_explodes)
    verified = []
    original_score = surface_reconstruction.score_exported_shape

    def recording_score(data, directory, *args, **kwargs):
        verified.append(len(data.mesh.faces))
        return original_score(data, directory, *args, **kwargs)

    monkeypatch.setattr(surface_reconstruction, "score_exported_shape", recording_score)
    labels = []
    report = surface_reconstruction._reconstruct_surfaces_direct(
        "dense", path, path.name, progress_callback=labels.append,
    )
    assert report.status == "complete"
    # The accepted STEP was graded against every source triangle.
    assert verified[-1] == triangles
    assert report.mesh.triangle_count == triangles
    assert report.score.step_geometry_verified
    assert any("simplification" in warning for warning in report.warnings)
    assert (tmp_path / "reconstruction.step").is_file()
    assert any("working_mesh=accepted" in label for label in labels)


def test_working_mesh_that_fails_full_verification_is_discarded(tmp_path, monkeypatch):
    path, triangles = _dense_box(tmp_path)
    monkeypatch.setattr(surface_reconstruction, "FACET_BUDGET", 1_000)
    monkeypatch.setattr(surface_reconstruction, "WORKING_MESH_TRIANGLES", (1_500,))
    monkeypatch.setattr(surface_reconstruction, "recover_prismatic_solid", lambda *_: None)
    original = surface_reconstruction.build_surface_brep

    def full_resolution_explodes(data, update=None, **kwargs):
        if len(data.mesh.faces) == triangles:
            raise DenseFacetingAbort("simulated dense residual")
        return original(data, update, **kwargs)

    monkeypatch.setattr(surface_reconstruction, "build_surface_brep", full_resolution_explodes)
    monkeypatch.setattr(surface_reconstruction, "passes_geometry_gate", lambda *_: False)
    with pytest.raises(DenseFacetingAbort):
        surface_reconstruction._reconstruct_surfaces_direct("dense", path, path.name)
    assert not (tmp_path / "reconstruction.step").exists()


def test_worker_stopped_at_the_budget_recovers_a_verified_faceted_solid(tmp_path, monkeypatch):
    mesh = trimesh.creation.box(extents=(7, 5, 3))
    path = tmp_path / "input.stl"
    mesh.export(path)
    monkeypatch.setattr(
        surface_reconstruction, "_run_worker",
        lambda *args, **kwargs: SimpleNamespace(
            returncode=surface_reconstruction.DENSE_FACETING_EXIT_CODE, stdout="", stderr="",
        ),
    )
    report = surface_reconstruction.reconstruct_surfaces("dense-worker", path, path.name)
    assert report.surface.faceted_fallback
    assert report.surface.closed
    assert report.score.valid_solid
    assert any("individual facets" in warning for warning in report.warnings)
