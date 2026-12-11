from __future__ import annotations

import json
import subprocess
from dataclasses import replace
from types import SimpleNamespace

import cadquery as cq
import numpy as np
import pytest
import trimesh
from shapely.geometry import Polygon

import app.surface_brep as surface_brep
import app.surface_reconstruction as surface_reconstruction
from app.mesh import load_mesh
from app.schemas import (
    MeshReport,
    ReconstructionReport,
    ScoreReport,
    SurfaceBRepReport,
)
from app.surface_brep import (
    build_faceted_brep,
    build_surface_brep,
    export_surface_brep,
    surface_graph_json,
)
from app.surface_graph import (
    CylindricalPatch,
    FreeformPatch,
    PlanarPatch,
    SurfaceAdjacency,
    SurfaceGraph,
    ToroidalPatch,
    _plane_basis,
)
from app.surface_reconstruction import reconstruct_surfaces


def _mesh_data(mesh: trimesh.Trimesh) -> SimpleNamespace:
    return SimpleNamespace(
        mesh=mesh,
        diagonal=float((mesh.extents**2).sum() ** 0.5),
        section_cache={},
    )


@pytest.mark.parametrize(
    ("mesh", "expected_types"),
    [
        (trimesh.creation.box(extents=(10, 8, 6)), {"PLANE"}),
        (
            trimesh.creation.cylinder(radius=3, height=8, sections=96),
            {"PLANE", "CYLINDER"},
        ),
        (
            trimesh.creation.cone(radius=4, height=9, sections=96),
            {"PLANE", "CONE"},
        ),
        (trimesh.creation.icosphere(subdivisions=3, radius=5), {"SPHERE"}),
        (
            trimesh.creation.torus(
                major_radius=6,
                minor_radius=2,
                major_sections=96,
                minor_sections=48,
            ),
            {"TORUS"},
        ),
    ],
)
def test_build_surface_brep_preserves_elementary_surface_types(
    mesh: trimesh.Trimesh,
    expected_types: set[str],
) -> None:
    result = build_surface_brep(_mesh_data(mesh))

    assert result.valid
    assert result.solid_count == 1
    assert result.free_edge_count == 0
    assert {face.geomType() for face in result.shape.Faces()} == expected_types
    assert not result.warnings


def test_cone_with_interrupting_bores_retains_the_scalloped_rim(tmp_path):
    stock = cq.Solid.makeCone(4, 2, 2)
    for offset in (-2.25, 2.25):
        stock = stock.cut(cq.Solid.makeCylinder(1, 4, (offset, 0, -1)))
    source = stock.rotate((0, 0, 0), (1, 2, 0), 47)
    path = tmp_path / "scalloped-rim.stl"
    source.exportStl(str(path), tolerance=0.003, angularTolerance=0.07, relative=False)
    result = build_surface_brep(load_mesh(path, path.name))

    assert result.closed and result.valid and result.solid_count == 1
    assert result.point_fitted_face_count == result.faceted_face_count == 0
    assert sorted(f.geomType() for f in result.shape.Faces()) == [
        "CONE", "CYLINDER", "CYLINDER", "PLANE", "PLANE",
    ]
    assert result.shape.Volume() == pytest.approx(source.Volume(), rel=0.001)


@pytest.mark.parametrize("cut_height", [-7, 7])
def test_spherical_cap_retains_curved_surface_across_rotated_pole(tmp_path, cut_height):
    sphere = cq.Workplane("XY").sphere(10)
    cutter = cq.Workplane("XY").box(40, 40, 40).translate((0, 0, cut_height + 20))
    source = sphere.cut(cutter).rotate((0, 0, 0), (1, 2, 0), 63).val()
    path = tmp_path / "spherical-cap.stl"
    source.exportStl(str(path), tolerance=0.005, angularTolerance=0.08, relative=False)
    data = load_mesh(path, path.name)

    result = build_surface_brep(data)

    assert result.valid and result.solid_count == 1 and result.free_edge_count == 0
    assert result.faceted_face_count == 0
    assert {face.geomType() for face in result.shape.Faces()} == {"PLANE", "SPHERE"}
    assert abs(result.shape.Volume() / source.Volume() - 1) < 0.001


def test_clipped_cone_sews_to_its_caps_with_shared_circular_arcs(tmp_path) -> None:
    source = cq.Solid.makeCone(2, 4, 5, angleDegrees=100)
    path = tmp_path / "sector.stl"
    source.exportStl(str(path), tolerance=0.005, angularTolerance=0.1, relative=False)
    result = build_surface_brep(load_mesh(path, path.name))
    export_surface_brep(result, tmp_path)

    shape = cq.importers.importStep(str(tmp_path / "reconstruction.step")).val()
    assert shape.isValid() and len(shape.Solids()) == 1
    cone, = [face for face in shape.Faces() if face.geomType() == "CONE"]
    assert sorted(edge.geomType() for edge in cone.Edges()) == [
        "CIRCLE", "CIRCLE", "LINE", "LINE",
    ]
    assert shape.Volume() == pytest.approx(source.Volume(), rel=1e-4)


@pytest.mark.parametrize(("curve_length", "usable"), [(1.0, True), (1e8, False)])
def test_intersection_parameters_resolve_the_physical_trim(monkeypatch, curve_length, usable):
    from OCP.Geom import Geom_BezierCurve
    from OCP.gp import gp_Pnt
    from OCP.TColgp import TColgp_Array1OfPnt

    # Both curves contain the same half-millimetre edge. Their [0, 1]
    # parameter domains assign very different physical lengths to OCCT noise.
    poles = TColgp_Array1OfPnt(1, 2)
    poles.SetValue(1, gp_Pnt(0, 0, 0))
    poles.SetValue(2, gp_Pnt(curve_length, 0, 0))
    curve = Geom_BezierCurve(poles)
    intersection = SimpleNamespace(IsDone=lambda: True, NbLines=lambda: 1, Line=lambda _: curve)
    monkeypatch.setattr(surface_brep, "GeomAPI_IntSS", lambda *_: intersection)
    model = SimpleNamespace(surface=None)
    nodes = np.array([[0.25, 0, 0], [0.5, 0, 0], [0.75, 0, 0]])

    edge = surface_brep._intersection_edge(model, model, nodes, 0.001)

    assert (edge is not None) == usable


def test_oversized_trim_splines_are_rejected_before_projection(monkeypatch):
    from OCP.gp import gp_Pnt
    from OCP.TColgp import TColgp_Array1OfPnt
    from OCP.TColStd import TColStd_Array1OfInteger, TColStd_Array1OfReal

    count = 10_001
    poles = TColgp_Array1OfPnt(1, count)
    knots = TColStd_Array1OfReal(1, count)
    multiplicities = TColStd_Array1OfInteger(1, count)
    for i in range(1, count + 1):
        poles.SetValue(i, gp_Pnt(i, i % 2, 0))
        knots.SetValue(i, i)
        multiplicities.SetValue(i, 2 if i in (1, count) else 1)
    spline = surface_brep.Geom_BSplineCurve(poles, knots, multiplicities, 1)
    monkeypatch.setattr(surface_brep, "GeomAPI_ProjectPointOnCurve",
                        lambda *_: pytest.fail("oversized curve reached the projector"))
    for curve in (spline, surface_brep.Geom_TrimmedCurve(spline, 10, 40)):
        error, parameters = surface_brep._project_parameters(np.zeros((3, 3)), curve)
        assert np.isinf(error) and not parameters.size


def test_intersected_fillets_create_ten_analytic_trimmed_faces() -> None:
    source = cq.Workplane("XY").box(20, 16, 8).edges("|Z").fillet(2).val()
    vertices, triangles = source.tessellate(0.1, 0.1)
    mesh = trimesh.Trimesh(
        vertices=[vertex.toTuple() for vertex in vertices],
        faces=triangles,
        process=True,
    )

    result = build_surface_brep(_mesh_data(mesh))

    assert result.surface_counts["plane"] == 6
    assert result.surface_counts["cylinder"] == 4
    assert result.face_count == 10
    assert result.topology_vertex_count > 0
    assert result.topology_edge_count > 0
    assert result.free_edge_count == 0
    assert result.shape.Volume() == pytest.approx(source.Volume(), abs=1e-6)
    assert {face.geomType() for face in result.shape.Faces()} == {"PLANE", "CYLINDER"}
    assert not result.warnings


def test_export_and_full_surface_reconstruction_write_verified_step(tmp_path) -> None:
    mesh = trimesh.creation.cylinder(radius=3, height=8, sections=96)
    stl_path = tmp_path / "input.stl"
    mesh.export(stl_path)

    report = reconstruct_surfaces("abc123def456", stl_path, "cylinder.stl")

    assert report.engine == "surface_brep"
    assert report.status == "complete"
    assert report.plan is None
    assert report.surface is not None
    assert report.surface.surface_counts["cylinder"] == 1
    assert report.surface.free_edge_count == 0
    assert report.score is not None and report.score.valid_solid
    assert (tmp_path / "reconstruction.step").is_file()
    assert (tmp_path / "reconstruction.stl").is_file()
    assert (tmp_path / "surface_graph.json").is_file()
    assert (tmp_path / "report.json").is_file()

    imported = cq.importers.importStep(str(tmp_path / "reconstruction.step")).val()
    assert imported.isValid()
    assert {face.geomType() for face in imported.Faces()} == {"PLANE", "CYLINDER"}


def test_export_surface_brep_can_be_called_directly(tmp_path) -> None:
    result = build_surface_brep(_mesh_data(trimesh.creation.box(extents=(5, 4, 3))))

    export_surface_brep(result, tmp_path)

    assert cq.importers.importStep(str(tmp_path / "reconstruction.step")).val().isValid()
    graph = json.loads((tmp_path / "surface_graph.json").read_text(encoding="utf-8"))
    assert all(surface["fit_basis"] == "mesh_nodes" for surface in graph["surfaces"])
    assert all(surface["support_node_count"] >= 3 for surface in graph["surfaces"])
    assert all("surface_function" in surface for surface in graph["surfaces"])


@pytest.mark.parametrize("needs_uncontrolled_retry", [False, True])
def test_export_retries_degenerate_preview_with_verified_step(
    tmp_path, monkeypatch, needs_uncontrolled_retry,
):
    result = build_surface_brep(_mesh_data(trimesh.creation.box(extents=(5, 4, 3))))
    preview = surface_brep.export_stl_preview
    attempts = []

    def reject_original_tessellation(shape, destination, **options):
        attempts.append(shape)
        if shape is result.shape or (
            needs_uncontrolled_retry and options.get("control_surface_deflection", True)
        ):
            raise surface_brep.DegeneratePreviewTriangle("Degenerate native triangle")
        return preview(shape, destination, **options)

    monkeypatch.setattr(surface_brep, "export_stl_preview", reject_original_tessellation)
    export_surface_brep(result, tmp_path)

    assert len(attempts) == (3 if needs_uncontrolled_retry else 2)
    assert attempts[0] is result.shape and attempts[1].isValid()
    assert attempts[-1] is attempts[1]
    exported = trimesh.load_mesh(tmp_path / "reconstruction.stl")
    assert exported.is_watertight and exported.volume == pytest.approx(60)


def test_freeform_region_is_one_node_fitted_bspline_not_triangle_faces() -> None:
    size = 6
    x, y = np.meshgrid(np.linspace(0, 5, size), np.linspace(0, 5, size))
    z = 0.35 * np.sin(x * 0.7) * np.cos(y * 0.6)
    vertices = np.column_stack((x.ravel(), y.ravel(), z.ravel()))
    triangles: list[tuple[int, int, int]] = []
    for row in range(size - 1):
        for column in range(size - 1):
            first = row * size + column
            triangles.extend(
                ((first, first + 1, first + size + 1), (first, first + size + 1, first + size))
            )
    mesh = trimesh.Trimesh(vertices=vertices, faces=triangles, process=False)
    boundary_indices = (
        list(range(size))
        + [row * size + size - 1 for row in range(1, size)]
        + list(range(size * size - 2, size * (size - 1) - 1, -1))
        + [row * size for row in range(size - 2, 0, -1)]
        + [0]
    )
    patch = FreeformPatch(
        patch_id="freeform-test",
        face_indices=np.arange(len(triangles), dtype=np.int64),
        vertex_indices=np.arange(len(vertices), dtype=np.int64),
        area=float(mesh.area),
        boundary_loops=[vertices[boundary_indices]],
    )

    face = surface_brep._point_fitted_face(
        patch,
        [],
        mesh,
        max(float(np.linalg.norm(mesh.extents)) * 0.0006, 2e-7),
    )

    assert face is not None
    assert cq.Face(face).isValid()
    assert cq.Face(face).geomType() == "BSPLINE"
    assert len(triangles) == 50


def test_large_graph_residual_is_one_trimmed_bspline_face() -> None:
    rows, columns = 9, 13
    x, y = np.meshgrid(
        np.linspace(-4.0, 4.0, columns),
        np.linspace(-2.5, 2.5, rows),
    )
    z = 0.4 * np.sin(x * 0.6) * np.cos(y * 0.7) + 0.03 * x * y
    vertices = np.column_stack((x.ravel(), y.ravel(), z.ravel()))
    triangles: list[tuple[int, int, int]] = []
    for row in range(rows - 1):
        for column in range(columns - 1):
            first = row * columns + column
            triangles.extend(
                (
                    (first, first + 1, first + columns + 1),
                    (first, first + columns + 1, first + columns),
                )
            )
    mesh = trimesh.Trimesh(vertices=vertices, faces=triangles, process=False)
    boundary_indices = (
        list(range(columns))
        + [row * columns + columns - 1 for row in range(1, rows)]
        + list(range(rows * columns - 2, (rows - 1) * columns - 1, -1))
        + [row * columns for row in range(rows - 2, 0, -1)]
        + [0]
    )
    patch = FreeformPatch(
        patch_id="graph-freeform-test",
        face_indices=np.arange(len(triangles), dtype=np.int64),
        vertex_indices=np.arange(len(vertices), dtype=np.int64),
        area=float(mesh.area),
        boundary_loops=[vertices[boundary_indices]],
    )

    face = surface_brep._graph_bspline_face(patch, [], mesh, 0.08)

    assert face is not None
    assert cq.Face(face).isValid()
    assert cq.Face(face).geomType() == "BSPLINE"
    assert cq.Face(face).Area() == pytest.approx(mesh.area, rel=0.08)


def test_tiny_mesh_uses_scale_aware_kernel_tolerances() -> None:
    mesh = trimesh.creation.cylinder(radius=0.003, height=0.008, sections=96)

    result = build_surface_brep(_mesh_data(mesh))

    assert result.valid
    assert result.closed
    assert result.face_count == 3
    assert result.free_edge_count == 0


def test_clipped_torus_uses_segmented_uv_boundary_wire() -> None:
    major_radius = 8.0
    minor_radius = 1.5
    axis = np.asarray([0.0, 0.0, 1.0])
    first, second = _plane_basis(axis)
    u_values = np.linspace(0.2, 0.8, 80)
    v_values = np.linspace(-0.7, 0.87, 40)
    u_grid, v_grid = np.meshgrid(u_values, v_values, indexing="ij")
    radial = (
        np.cos(u_grid)[..., None] * first
        + np.sin(u_grid)[..., None] * second
    )
    vertices = (
        (major_radius + minor_radius * np.cos(v_grid))[..., None] * radial
        + (minor_radius * np.sin(v_grid))[..., None] * axis
    ).reshape((-1, 3))
    faces: list[tuple[int, int, int]] = []
    columns = len(v_values)
    for row in range(len(u_values) - 1):
        for column in range(columns - 1):
            first_index = row * columns + column
            faces.extend(
                (
                    (first_index, first_index + columns, first_index + columns + 1),
                    (first_index, first_index + columns + 1, first_index + 1),
                )
            )
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    boundary_indices = (
        [row * columns for row in range(len(u_values))]
        + [
            (len(u_values) - 1) * columns + column
            for column in range(1, columns)
        ]
        + [
            row * columns + columns - 1
            for row in range(len(u_values) - 2, -1, -1)
        ]
        + [column for column in range(columns - 2, 0, -1)]
        + [0]
    )
    patch = ToroidalPatch(
        patch_id="clipped-torus",
        face_indices=np.arange(len(faces), dtype=np.int64),
        vertex_indices=np.arange(len(vertices), dtype=np.int64),
        center=np.zeros(3),
        axis=axis,
        major_radius=major_radius,
        minor_radius=minor_radius,
        area=float(mesh.area),
        boundary_loops=[vertices[boundary_indices]],
        rms_error=0.0,
        max_error=0.0,
        normal_error_degrees=0.0,
    )
    model = surface_brep._surface_model(patch, mesh)

    face = surface_brep._uv_boundary_face(model, mesh, 0.01)

    assert face is not None
    assert cq.Face(face).isValid()
    assert cq.Face(face).geomType() == "TORUS"
    assert len(cq.Face(face).Edges()) > 4
    assert cq.Face(face).Area() == pytest.approx(mesh.area, rel=0.01)


def test_box_boundaries_use_one_canonical_edge_and_vertex_graph() -> None:
    result = build_surface_brep(_mesh_data(trimesh.creation.box(extents=(10, 8, 6))))

    assert result.topology_vertex_count == 8
    assert result.topology_edge_count == 12
    assert result.closed
    assert result.valid


def test_open_surface_sewing_exports_fitted_quilt_without_triangle_fallback(
    monkeypatch,
) -> None:
    real_sew_faces = surface_brep._sew_faces

    class OpenSewing:
        def __init__(self, sewing) -> None:
            self.sewing = sewing

        @staticmethod
        def NbFreeEdges() -> int:
            return 3

        def SewedShape(self):
            return self.sewing.SewedShape()

    def force_sewing_open(faces, tolerance):
        sewing, _ = real_sew_faces(faces, tolerance)
        return OpenSewing(sewing), []

    monkeypatch.setattr(surface_brep, "_sew_faces", force_sewing_open)

    result = build_surface_brep(_mesh_data(trimesh.creation.box(extents=(10, 8, 6))))

    assert result.valid
    assert not result.closed
    assert not result.faceted_fallback
    assert result.solid_count == 0
    assert result.free_edge_count == 3
    assert result.face_count == 6
    assert result.joined_shape is not None
    assert len(result.joined_shape.Shells()) == 1
    assert any("3 open boundary edges" in warning for warning in result.warnings)


def test_faceted_residual_deforms_boundary_triangles_onto_analytic_trim(
    monkeypatch,
    tmp_path,
) -> None:
    section_count = 24
    radius = 3.0
    angles = np.arange(section_count) * 2 * np.pi / section_count
    bottom = np.column_stack(
        (radius * np.cos(angles), radius * np.sin(angles), np.zeros(section_count))
    )
    top = np.column_stack(
        (
            radius * np.cos(angles),
            radius * np.sin(angles),
            4.0 + 0.25 * np.sin(3 * angles),
        )
    )
    vertices = np.vstack((bottom, top, [0.0, 0.0, 0.0], [0.0, 0.0, 4.0]))
    bottom_center = section_count * 2
    top_center = bottom_center + 1
    side_faces: list[tuple[int, int, int]] = []
    bottom_faces: list[tuple[int, int, int]] = []
    top_faces: list[tuple[int, int, int]] = []
    for index in range(section_count):
        following = (index + 1) % section_count
        side_faces.extend(
            (
                (index, following, section_count + following),
                (index, section_count + following, section_count + index),
            )
        )
        bottom_faces.append((bottom_center, following, index))
        top_faces.append((top_center, section_count + index, section_count + following))
    faces = np.asarray([*side_faces, *bottom_faces, *top_faces], dtype=np.int64)
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    assert mesh.is_watertight

    side_indices = np.arange(0, section_count * 2, dtype=np.int64)
    bottom_indices = np.arange(section_count * 2, section_count * 3, dtype=np.int64)
    top_indices = np.arange(section_count * 3, section_count * 4, dtype=np.int64)
    bottom_loop = np.vstack((bottom, bottom[0]))
    top_loop = np.vstack((top, top[0]))
    plane = PlanarPatch(
        "bottom",
        bottom_indices,
        np.unique(faces[bottom_indices]),
        np.zeros(3),
        np.asarray([0.0, 0.0, -1.0]),
        np.asarray([1.0, 0.0, 0.0]),
        np.asarray([0.0, -1.0, 0.0]),
        float(mesh.area_faces[bottom_indices].sum()),
        [bottom_loop],
        Polygon(bottom[:, :2]),
        [bottom_loop],
    )
    cylinder = CylindricalPatch(
        "side",
        side_indices,
        np.unique(faces[side_indices]),
        np.zeros(3),
        np.asarray([0.0, 0.0, 1.0]),
        radius,
        0.0,
        4.25,
        float(mesh.area_faces[side_indices].sum()),
        [bottom_loop, top_loop],
        0.0,
        0.0,
        0.0,
    )
    residual = FreeformPatch(
        "organic",
        top_indices,
        np.unique(faces[top_indices]),
        float(mesh.area_faces[top_indices].sum()),
        [top_loop],
    )
    graph = SurfaceGraph(
        planar_patches=[plane],
        cylindrical_patches=[cylinder],
        freeform_patches=[residual],
        adjacency=[
            SurfaceAdjacency("bottom", "side", [bottom_loop]),
            SurfaceAdjacency("side", "organic", [top_loop]),
        ],
        face_patch_ids=np.asarray(
            ["side"] * (section_count * 2)
            + ["bottom"] * section_count
            + ["organic"] * section_count,
            dtype=object,
        ),
    )
    monkeypatch.setattr(surface_brep, "detect_surface_graph", lambda data: graph)
    monkeypatch.setattr(surface_brep, "_point_fitted_face", lambda *args: None)

    result = build_surface_brep(_mesh_data(mesh))
    export_surface_brep(result, tmp_path)

    assert result.faceted_fallback
    assert result.faceted_patch_count == 1
    assert result.faceted_face_count == section_count
    assert result.valid
    assert result.closed
    assert result.solid_count == 1
    assert result.free_edge_count == 0
    assert result.face_count == section_count + 2
    assert {face.geomType() for face in result.shape.Faces()} == {
        "PLANE",
        "CYLINDER",
        "BSPLINE",
    }
    graph_payload = json.loads((tmp_path / "surface_graph.json").read_text())
    visualization = graph_payload["visualization"]
    assert visualization["faceted_patch_ids"] == ["organic"]
    assert visualization["faceted_source_face_indices"] == top_indices.tolist()
    assert len(visualization["surface_boundaries"]) == 2
    assert next(
        surface
        for surface in graph_payload["surfaces"]
        if surface["id"] == "organic"
    )["representation"] == "faceted"
    carrier_visualization = surface_graph_json(
        graph,
        faceted_patch_ids=["organic"],
        source_mesh_fallback=True,
    )["visualization"]
    assert carrier_visualization["source_mesh_carrier"]
    assert not carrier_visualization["global_faceted_fallback"]
    assert carrier_visualization["faceted_source_face_indices"] == top_indices.tolist()
    roundtrip = cq.importers.importStep(str(tmp_path / "reconstruction.step")).val()
    assert roundtrip.isValid()
    assert len(roundtrip.Solids()) == 1


def test_tiny_residual_facets_use_local_topology_tolerance() -> None:
    vertices = np.asarray(
        [
            (0.0, 0.0, 0.0),
            (0.04, 0.0, 0.0),
            (0.04, 0.04, 0.0),
            (0.0, 0.04, 0.0),
        ]
    )
    faces = np.asarray([(0, 1, 2), (0, 2, 3)], dtype=np.int64)
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    patch = FreeformPatch(
        "tiny-transition",
        np.arange(len(faces), dtype=np.int64),
        np.arange(len(vertices), dtype=np.int64),
        float(mesh.area),
        [np.vstack((vertices, vertices[0]))],
    )

    rebuilt = surface_brep._faceted_residual_faces(patch, [], mesh, 0.02)

    assert len(rebuilt) == 2
    assert all(cq.Face(face).isValid() for face in rebuilt)


def test_microscopic_closed_sewing_gap_is_capped_below_global_tolerance() -> None:
    points = [
        cq.Vector(0.0, 0.0, 0.0),
        cq.Vector(0.001, 0.0, 0.0),
        cq.Vector(0.0, 0.001, 0.0),
    ]
    wire = cq.Wire.makePolygon(points, close=True)
    edges = [edge.wrapped for edge in wire.Edges()]

    class MicroscopicGap:
        @staticmethod
        def NbFreeEdges() -> int:
            return 3

        @staticmethod
        def FreeEdge(index: int):
            return edges[index - 1]

        @staticmethod
        def SewedShape():
            return cq.Workplane("XY").box(10, 10, 10).val().wrapped

    gap_faces = surface_brep._free_boundary_fill_faces(MicroscopicGap(), 0.01)

    assert len(gap_faces) == 1
    assert cq.Face(gap_faces[0]).Area() == pytest.approx(5e-7)


@pytest.mark.parametrize("bored", [False, True])
def test_chamfered_flats_survive_step_even_when_a_round_fit_passes_distance(tmp_path, bored):
    # The wall vertices are co-circular. The rim bevels can also fit cones,
    # and a through bore makes the whole part look like a turned ring.
    if bored:
        source = (cq.Workplane("XY").polygon(24, 20).extrude(10).edges("|Z")
                  .chamfer(0.4).faces(">Z").workplane().hole(5))
    else:
        source = cq.Workplane("XY").polygon(16, 40).extrude(15).edges().chamfer(1.5)
    path = tmp_path / "input.stl"
    cq.exporters.export(source, str(path), tolerance=0.02, angularTolerance=0.1)

    report = reconstruct_surfaces("flats", path, path.name, isolate=False)
    step = cq.importers.importStep(str(tmp_path / "reconstruction.step")).val()

    assert report.status == "complete" and not report.surface.faceted_fallback
    assert report.score.step_geometry_verified and report.score.local_max_mm < 0.005
    assert step.isValid() and len(step.Solids()) == 1
    expected = sorted(face.geomType() for face in source.val().Faces())
    assert sorted(face.geomType() for face in step.Faces()) == expected


def test_chamfered_slot_recovers_conical_ends_and_tangent_planes(tmp_path):
    source = cq.Workplane("XY").slot2D(10, 4).extrude(3).faces(">Z").edges().chamfer(0.5)
    path = tmp_path / "slot.stl"
    cq.exporters.export(source, str(path), tolerance=0.01, angularTolerance=0.2)
    data = load_mesh(path, path.name)

    result = build_surface_brep(data)
    export_surface_brep(result, tmp_path, data.source_path)
    score = surface_reconstruction.score_exported_shape(data, tmp_path)

    assert result.closed and result.solid_count == 1
    assert result.surface_counts["cone"] == 2
    assert result.surface_counts["plane"] == 6
    assert result.point_fitted_face_count == 0
    assert not result.faceted_fallback
    assert score.valid_solid and score.component_count_match
    assert score.local_max_mm < 0.01
    assert score.volume_error_percent < 0.1


def test_full_angle_cylinders_keep_bridge_cutouts_in_their_sides(tmp_path):
    left = cq.Workplane("XY").center(-6, 0).circle(3).circle(1.5).extrude(4)
    right = cq.Workplane("XY").center(6, 0).circle(3).circle(1.5).extrude(4)
    bridge = cq.Workplane("XY").box(8, 2, 2).translate((0, 0, 2))
    source = left.union(right).union(bridge)
    path = tmp_path / "input.stl"
    cq.exporters.export(source, str(path), tolerance=0.01, angularTolerance=0.06)
    data = load_mesh(path, path.name)

    result = build_surface_brep(data)
    export_surface_brep(result, tmp_path, data.source_path)
    score = surface_reconstruction.score_exported_shape(data, tmp_path)

    assert result.closed and result.solid_count == 1
    assert result.point_fitted_face_count == 0
    assert not result.faceted_fallback
    assert score.valid_solid and score.component_count_match
    assert score.local_max_mm < 0.01
    assert score.volume_error_percent < 0.1


def test_source_topology_faceted_fallback_is_a_valid_step_solid(tmp_path) -> None:
    mesh = trimesh.creation.icosphere(subdivisions=2, radius=4)
    data = _mesh_data(mesh)

    result = build_faceted_brep(data, reason="test recovery")
    export_surface_brep(result, tmp_path)

    assert result.source_mesh_fallback
    assert result.closed
    assert result.free_edge_count == 0
    assert result.face_count == len(mesh.faces)
    assert result.topology_vertex_count == len(mesh.vertices)
    graph_payload = json.loads((tmp_path / "surface_graph.json").read_text())
    assert graph_payload["visualization"]["global_faceted_fallback"]
    assert not graph_payload["visualization"]["faceted_source_face_indices"]
    roundtrip = cq.importers.importStep(str(tmp_path / "reconstruction.step")).val()
    assert roundtrip.isValid()
    assert len(roundtrip.Solids()) == 1


def test_faceted_fallback_preview_uses_scaled_input_units(tmp_path) -> None:
    source = tmp_path / "inch-box.stl"
    source.write_bytes(trimesh.creation.box(extents=(1, 2, 3)).export(file_type="stl"))
    data = load_mesh(source, source.name, "in")
    result = build_faceted_brep(data, reason="test unit recovery")

    export_surface_brep(
        result,
        tmp_path,
        source,
        source_unit_scale=data.report.unit_scale,
        verify_roundtrip=False,
    )

    preview = trimesh.load(tmp_path / "reconstruction.stl", force="mesh", process=False)
    assert preview.extents == pytest.approx((25.4, 50.8, 76.2), rel=1e-5)


def test_source_topology_faceted_fallback_preserves_multiple_bodies(
    tmp_path,
) -> None:
    first = trimesh.creation.box(extents=(10, 8, 6))
    second = trimesh.creation.box(extents=(2, 2, 2))
    second.apply_translation((20, 0, 0))
    mesh = trimesh.util.concatenate((first, second))

    result = build_faceted_brep(
        _mesh_data(mesh),
        reason="test multibody recovery",
    )

    assert result.valid
    assert result.closed
    assert result.free_edge_count == 0
    assert result.solid_count == 2
    assert len(result.shape.Solids()) == 2
    assert all(solid.isValid() for solid in result.shape.Solids())

    export_surface_brep(result, tmp_path, verify_roundtrip=False)
    roundtrip = cq.importers.importStep(str(tmp_path / "reconstruction.step")).val()
    assert roundtrip.isValid()
    assert len(roundtrip.Solids()) == 2
    assert all(solid.isValid() for solid in roundtrip.Solids())


def test_source_topology_faceted_fallback_keeps_single_body_fast_path(
    monkeypatch,
) -> None:
    mesh = trimesh.creation.box(extents=(10, 8, 6))
    assert mesh.body_count == 1

    def unexpected_component_graph(*_args, **_kwargs):
        raise AssertionError("single-body carrier rebuilt the component graph")

    monkeypatch.setattr(
        trimesh.graph,
        "connected_components",
        unexpected_component_graph,
    )

    result = build_faceted_brep(
        _mesh_data(mesh),
        reason="test single-body recovery fast path",
    )

    assert result.valid
    assert result.solid_count == 1


@pytest.mark.parametrize("recovery_scale,attempts", [(1.0, 1), (0.8, 2)])
def test_dense_fallback_verifies_original_mesh_and_preserves_input_units(
    tmp_path, monkeypatch, recovery_scale, attempts,
):
    source = trimesh.creation.box(extents=(0.7, 0.5, 0.3))
    dense = source
    for _ in range(6):
        dense = dense.subdivide()
    path = tmp_path / "input.stl"
    dense.export(path)
    reduced = source.copy()
    reduced.apply_scale(25.4)
    budgets = []

    def decimate(_vertices, _faces, budget):
        budgets.append(budget)
        scale = recovery_scale if len(budgets) == 1 else 1.0
        return reduced.vertices * scale, reduced.faces, None, None

    monkeypatch.setattr(
        surface_reconstruction.pcu, "decimate_triangle_mesh",
        decimate,
    )
    original_score = surface_reconstruction.score_exported_shape

    def score_original(data, directory, **kwargs):
        assert len(data.mesh.faces) == len(dense.faces)
        assert data.report.unit_scale == 25.4
        return original_score(data, directory, **kwargs)

    monkeypatch.setattr(surface_reconstruction, "score_exported_shape", score_original)
    report = surface_reconstruction._reconstruct_faceted_only(
        "dense-recovery", path, path.name, "in", "test recovery", None,
    )

    assert report.status == "best_effort"
    assert report.surface.simplified_fallback
    assert report.surface.faceted_fallback
    assert report.surface.fallback_geometry_verified
    assert len(budgets) == attempts
    preview = trimesh.load(tmp_path / "reconstruction.stl", force="mesh")
    assert preview.extents == pytest.approx(reduced.extents, abs=1e-5)


def test_finer_dense_retry_recovers_detail_from_original_mesh(tmp_path, monkeypatch):
    source = trimesh.creation.box(extents=(7, 5, 0.1))
    dense = source
    for _ in range(7):
        dense = dense.subdivide()
    path = tmp_path / "input.stl"
    dense.export(path)
    calls = []

    def decimate(vertices, faces, budget):
        calls.append((len(faces), budget))
        # The staged approximation has lost thickness. The finer retry can
        # preserve it only if it sees the original dense geometry again.
        scale = 1.0 if budget == 60_000 else 0.8
        return source.vertices * scale, source.faces, None, None

    monkeypatch.setattr(surface_reconstruction.pcu, "decimate_triangle_mesh", decimate)
    report = surface_reconstruction._reconstruct_faceted_only(
        "thin-recovery", path, path.name, "mm", "test recovery", None,
    )

    assert calls == [(len(dense.faces), 48_000), (len(dense.faces), 60_000)]
    assert report.surface.fallback_geometry_verified
    assert report.surface.simplified_fallback
    assert report.score.volume_error_percent < 0.001


@pytest.mark.parametrize("refined_scale,accepted", [(1.0, True), (0.5, False)])
def test_fine_trimming_retry_only_adopts_a_geometrically_verified_solid(
    tmp_path, monkeypatch, refined_scale, accepted,
):
    path = tmp_path / "input.stl"
    trimesh.creation.box(extents=(7, 5, 3)).export(path)
    base = build_surface_brep(load_mesh(path, path.name))
    scales = []

    def build(_data, _update, *, trimming_tolerance_scale=1.0):
        scales.append(trimming_tolerance_scale)
        if len(scales) == 1:
            return replace(base, closed=False, solid_count=0, warnings=[])
        return replace(base, shape=base.shape.scale(refined_scale), warnings=[])

    monkeypatch.setattr(surface_reconstruction, "build_surface_brep", build)
    monkeypatch.setattr(surface_reconstruction, "recover_prismatic_solid", lambda *_: None)
    # Isolate this trim-retry contract from the independent source-plane recovery.
    monkeypatch.setattr(surface_reconstruction, "build_planar_topology_brep", lambda *_: None)
    report = surface_reconstruction._reconstruct_surfaces_direct("retry", path, path.name)

    assert scales == [1.0, 0.1]
    assert (report.status == "complete") is accepted
    # A valid but undersized retry must never overwrite the original artifact.
    delivered = cq.importers.importStep(str(tmp_path / "reconstruction.step")).val()
    assert delivered.Volume() == pytest.approx(105.0)
    assert report.score.volume_error_percent < 0.01


@pytest.mark.parametrize("triangle_count", [12, 50_001, 60_001])
def test_analytic_worker_allows_one_hour_for_all_mesh_sizes(
    monkeypatch,
    tmp_path,
    triangle_count,
) -> None:
    stl_path = tmp_path / "input.stl"
    stl_path.write_bytes(
        b"\0" * 80
        + triangle_count.to_bytes(4, "little")
        + b"\0" * (triangle_count * 50)
    )
    timeouts = []

    def native_worker(*args, **kwargs):
        timeouts.append(kwargs["timeout"])
        return SimpleNamespace(returncode=1, stdout="", stderr="")

    fallback = SimpleNamespace(model_dump_json=lambda indent: "{}")
    monkeypatch.setattr(surface_reconstruction.subprocess, "run", native_worker)
    monkeypatch.setattr(
        surface_reconstruction,
        "_reconstruct_faceted_only",
        lambda *args: fallback,
    )

    assert reconstruct_surfaces("worker-timeout-test", stl_path, "input.stl") is fallback
    assert timeouts == [3600]


@pytest.mark.parametrize("worker_timed_out", [False, True])
def test_native_worker_failure_is_reported_as_faceted_best_effort(
    monkeypatch,
    tmp_path,
    worker_timed_out,
) -> None:
    mesh = trimesh.creation.box(extents=(7, 5, 3))
    stl_path = tmp_path / "input.stl"
    mesh.export(stl_path)
    def failing_worker(command, *, timeout, **kwargs):
        if worker_timed_out:
            raise subprocess.TimeoutExpired(command, timeout)
        return SimpleNamespace(returncode=3221225477)

    monkeypatch.setattr(surface_reconstruction.subprocess, "run", failing_worker)

    report = surface_reconstruction.reconstruct_surfaces(
        "native-failure-test",
        stl_path,
        "input.stl",
    )

    assert report.status == "best_effort"
    assert report.surface is not None
    assert report.surface.faceted_fallback
    assert report.surface.faceted_face_count == len(mesh.faces)
    assert report.surface.closed
    assert report.score is not None and report.score.valid_solid


def test_invalid_worker_solid_preserves_diagnostic_then_uses_faceted_carrier(
    monkeypatch,
    tmp_path,
) -> None:
    mesh = trimesh.creation.box(extents=(7, 5, 3))
    stl_path = tmp_path / "input.stl"
    mesh.export(stl_path)
    invalid_report = ReconstructionReport(
        id="invalid-worker-test",
        status="best_effort",
        engine="surface_brep",
        mesh=MeshReport(
            file_name="input.stl",
            triangle_count=len(mesh.faces),
            vertex_count=len(mesh.vertices),
            watertight=True,
            body_count=1,
            dimensions_mm=tuple(float(value) for value in mesh.extents),
            volume_mm3=float(mesh.volume),
            surface_area_mm2=float(mesh.area),
            input_units="mm",
            unit_scale=1.0,
        ),
        plan=None,
        surface=SurfaceBRepReport(
            recognized_surface_count=6,
            surface_counts={"plane": 6},
            adjacency_count=12,
            brep_face_count=6,
            solid_count=0,
            free_edge_count=3,
            sewing_tolerance_mm=0.01,
            closed=False,
        ),
        score=ScoreReport(
            score=100.0,
            chamfer_rms_mm=0.0,
            chamfer_p95_mm=0.0,
            chamfer_max_mm=0.0,
            volume_error_percent=0.0,
            valid_solid=False,
            candidate_count=1,
            valid_brep=False,
        ),
        warnings=["diagnostic open shell"],
        elapsed_seconds=1.0,
    )

    def invalid_worker(*args, **kwargs):
        (tmp_path / "reconstruction.step").write_text(
            "invalid analytic diagnostic",
            encoding="utf-8",
        )
        (tmp_path / "surface_graph.json").write_text("{}", encoding="utf-8")
        (tmp_path / "report.json").write_text(
            invalid_report.model_dump_json(indent=2),
            encoding="utf-8",
        )
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(surface_reconstruction.subprocess, "run", invalid_worker)

    report = reconstruct_surfaces(
        "invalid-worker-test",
        stl_path,
        "input.stl",
    )

    assert report.surface is not None
    assert report.surface.source_mesh_fallback
    assert report.surface.closed
    assert report.score is not None and report.score.valid_solid
    assert (tmp_path / "analytic_diagnostic.step").read_text(encoding="utf-8") == (
        "invalid analytic diagnostic"
    )
    assert (tmp_path / "analytic_diagnostic_report.json").is_file()
    assert (tmp_path / "analytic_diagnostic_surface_graph.json").is_file()
    roundtrip = cq.importers.importStep(str(tmp_path / "reconstruction.step")).val()
    assert roundtrip.isValid()
    assert len(roundtrip.Solids()) == 1


def test_unverified_blend_candidate_leaves_standard_reconstruction_available(tmp_path, monkeypatch):
    path = tmp_path / "input.stl"
    mesh = trimesh.creation.box(extents=(7, 5, 3))
    mesh.export(path)
    ordinary = build_surface_brep(load_mesh(path, path.name))
    undersized = replace(ordinary, shape=ordinary.shape.scale(0.5))
    monkeypatch.setattr(surface_reconstruction, "recover_prismatic_solid", lambda *_: None)
    monkeypatch.setattr(surface_reconstruction, "build_spherical_blend_brep", lambda _: undersized)
    stages = []

    report = reconstruct_surfaces(
        "blend", path, path.name, progress_callback=stages.append, isolate=False
    )

    assert "surface_spherical_blend_verification_start" in stages
    assert report.status == "complete"
    reopened = cq.importers.importStep(str(tmp_path / "reconstruction.step")).val()
    assert reopened.Volume() == pytest.approx(mesh.volume)
