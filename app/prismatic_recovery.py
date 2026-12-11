"""Recover swept solids before attempting independent face trimming."""

from __future__ import annotations

import json
import math
import shutil
import tempfile
from collections import Counter
from collections.abc import Callable
from functools import cache
from pathlib import Path

import cadquery as cq
import numpy as np
import trimesh

from .cad import build_plan
from .extrusion_end_trims import trimmed_extrusion
from .intersecting_turns import recover_intersecting_turns
from .mesh import MeshData, mesh_warnings
from .profiles import AXES, _clean, generate_layered_candidates, generate_prismatic_candidates
from .ring_recovery import recover_ring_revolution
from .schemas import Axis, ReconstructionReport, SurfaceBRepReport
from .scoring import _point_mesh_distances, _step_mesh, score_exported_shape
from .step import load_step_shape
from .step_preview import export_stl_preview
from .surface_graph import SurfaceGraph, _edge_chains, _plane_basis, detect_surface_graph
from .verification import acceptance_threshold, passes_geometry_gate


def _cut_conical_bores(
    shape: cq.Shape, data: MeshData, graph: SurfaceGraph, axis: Axis,
) -> cq.Shape | None:
    """Restore complete concave cone bands omitted by midpoint layer sections."""
    direction = AXES[axis][0]
    first, second = _plane_basis(direction)
    tolerance = max(data.diagonal * 0.00003, 0.002)
    tools = []
    for patch in graph.conical_patches:
        if abs(float(patch.axis @ direction)) < 1 - 1e-8:
            continue
        points = np.asarray(data.mesh.vertices[patch.vertex_indices])
        relative = points - patch.apex
        angles = np.sort(np.mod(np.arctan2(relative @ second, relative @ first), 2 * math.pi))
        coverage = 2 * math.pi - float(np.max(np.diff(np.r_[angles, angles[0] + 2 * math.pi])))
        if coverage < math.radians(330):
            continue
        heights = points @ direction
        start, end = _clean(float(np.min(heights))), _clean(float(np.max(heights)))
        apex_height = float(patch.apex @ direction)
        tangent = math.tan(patch.semi_angle)
        radius_start = _clean(abs(start - apex_height) * tangent)
        radius_end = _clean(abs(end - apex_height) * tangent)
        if min(radius_start, radius_end) <= tolerance or end - start <= tolerance:
            continue
        if abs(radius_end - radius_start) < 1e-6:
            continue
        origin = np.array([_clean(float(value)) for value in
                           patch.apex + (start - apex_height) * direction])
        # Match the sketch's coordinate precision only when every source node
        # still validates the rounded cone, including both rim radii.
        relative = points - origin
        axial = relative @ direction
        radial = relative - np.outer(axial, direction)
        slope = (radius_end - radius_start) / (end - start)
        errors = np.abs(np.linalg.norm(radial, axis=1) - (radius_start + slope * axial))
        if float(np.max(errors)) > tolerance:
            continue
        centers = np.asarray(data.mesh.triangles_center[patch.face_indices]) - origin
        radial = centers - np.outer(centers @ direction, direction)
        expected = radial / np.maximum(np.linalg.norm(radial, axis=1)[:, None], 1e-12)
        expected -= slope * direction
        expected /= np.linalg.norm(expected, axis=1)[:, None]
        alignment = np.einsum("ij,ij->i", data.mesh.face_normals[patch.face_indices], expected)
        if float(np.median(alignment)) > -0.95:
            continue
        tools.append(cq.Solid.makeCone(
            radius_start, radius_end, end - start, cq.Vector(*origin), cq.Vector(*direction),
        ))
    return shape.cut(*tools) if tools else None


def _preserves_curved_supports(graph: SurfaceGraph, faces: list[cq.Face]) -> bool:
    # A close polygonal silhouette can erase short circular arcs. Preserve
    # curved supports even when their loss would pass the distance gate.
    fitted: Counter[str] = Counter()
    for patch in graph.patches:
        if (patch.kind in {"cylinder", "cone", "sphere", "torus"}
                and patch.normal_error_degrees <= 1):
            fitted[patch.kind] += patch.area
    output: Counter[str] = Counter()
    for face in faces:
        output[face.geomType().lower()] += face.Area()
    return all(output[kind] >= area * 0.95 for kind, area in fitted.items())


def _chamfered_prism(data: MeshData, get_graph: Callable[[], SurfaceGraph]) -> cq.Shape | None:
    """Build 45-degree chamfers on one or both ends of an extrusion."""
    mesh = data.mesh
    # Broad planar triangles provide a stable cap normal without another
    # surface fit. A wrong proposal must fail the full-wall and cap tests.
    axis = mesh.face_normals[np.argmax(mesh.area_faces)]
    heights = mesh.vertices @ axis
    lower, upper = heights.min(), heights.max()
    tolerance = max(1e-7, data.diagonal * 2e-7)
    cosine = mesh.face_normals @ axis
    wall = np.abs(cosine) < 1e-4
    cap = np.abs(cosine) > 1 - 1e-7
    bevel = ~(wall | cap)
    if not (wall.any() and cap.any() and bevel.any()):
        return None
    if np.any(np.abs(np.abs(cosine[bevel]) - math.sqrt(0.5)) > 0.03):
        return None

    face_heights = heights[mesh.faces]
    bottom, top = face_heights[wall].min(), face_heights[wall].max()
    depths = (bottom - lower, upper - top)
    ends = [level for level, depth in zip((lower, upper), depths, strict=True)
            if depth > tolerance]
    if not ends or (len(ends) == 2 and abs(depths[0] - depths[1]) > tolerance):
        return None
    width = max(depths)
    if (np.any(face_heights[cap & (cosine < 0)] > lower + tolerance)
            or np.any(face_heights[cap & (cosine > 0)] < upper - tolerance)
            or np.any(face_heights[bevel & (cosine < 0)] > bottom + tolerance)
            or np.any(face_heights[bevel & (cosine > 0)] < top - tolerance)):
        return None

    def on_base(point):
        return cq.Vector(*(point + (lower - point @ axis) * axis))

    edges = []
    for patch in get_graph().patches:
        faces = patch.face_indices
        if not wall[faces].any():
            continue
        if not wall[faces].all() or patch.kind not in {"plane", "cylinder"}:
            return None
        # Preserve exact shared STL endpoints between adjacent lines and arcs.
        # Only the boundary at the start of the straight wall defines the sketch.
        boundary = mesh.faces[faces][:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)
        rim = boundary[np.all(np.abs(heights[boundary] - bottom) <= tolerance, axis=1)]
        chains = _edge_chains(rim)
        if len(chains) != 1:
            return None
        points = mesh.vertices[chains[0]]
        if patch.kind == "plane":
            edge = cq.Edge.makeLine(on_base(points[0]), on_base(points[-1]))
        elif chains[0][0] == chains[0][-1]:
            edge = cq.Edge.makeCircle(patch.radius, on_base(patch.origin), cq.Vector(*axis))
        else:
            edge = cq.Edge.makeThreePointArc(
                on_base(points[0]), on_base(points[len(points) // 2]), on_base(points[-1]),
            )
        edges.append(edge)

    wires = cq.Wire.combine(edges, tol=tolerance)
    if not wires or not all(wire.IsClosed() for wire in wires):
        return None
    wires.sort(key=lambda wire: cq.Face.makeFromWires(wire).Area(), reverse=True)
    prism = cq.Solid.extrudeLinear(wires[0], wires[1:], cq.Vector(*((upper - lower) * axis)))
    rims = [
        edge for edge in prism.Edges()
        if any(all(abs(axis @ vertex.Center().toTuple() - level) < tolerance
                   for vertex in edge.Vertices()) for level in ends)
    ]
    shape = prism.chamfer(width, None, rims)
    if not shape.isValid() or len(shape.Solids()) != 1:
        return None
    # Measured axial depths and approximately diagonal facet normals only propose
    # the bevel. Check every bevel node on the bounded bevel faces themselves.
    # A cap could otherwise hide a misplaced rim that lands inside its plane.
    fit_tolerance = max(4 * tolerance, width * 0.002)
    bevel_faces = [
        face for face in shape.Faces()
        if face.geomType() == "CONE" or (
            face.geomType() == "PLANE"
            and abs(abs(axis @ face.normalAt().toTuple()) - math.sqrt(0.5)) < 1e-5
        )
    ]
    if not bevel_faces:
        return None
    verification_mesh = _step_mesh(cq.Compound.makeCompound(bevel_faces), fit_tolerance * 0.25)
    nodes = mesh.vertices[np.unique(mesh.faces[bevel])]
    if not np.all(_point_mesh_distances(verification_mesh, nodes) <= fit_tolerance):
        return None
    return shape


def recover_prismatic_solid(
    data: MeshData, run_id: str, directory: Path,
) -> ReconstructionReport | None:
    if not data.report.watertight or data.report.body_count != 1:
        return None
    # Avoid expensive repeated sections of dense scans. The general surface
    # engine handles those without this optional construction attempt.
    if len(data.mesh.faces) > 50_000:
        return None
    def candidates():
        name = Path(data.report.file_name).stem
        for generate, consistency, method in (
            (generate_prismatic_candidates, 1 - 1e-6, "constant_section_extrusion"),
            (generate_layered_candidates, 0.999, "layered_extrusion"),
        ):
            try:
                proposals = (
                    generate(data, name, consistency)
                    if generate is generate_prismatic_candidates
                    else generate(data, name, consistency, 3)
                )
            except Exception:
                continue
            for candidate in proposals:
                if (
                    candidate.section_consistency >= consistency
                    and len(candidate.plan.operations) <= 3
                ):
                    yield candidate, method, False
        # Midpoint sections omit short countersinks at either end of a bore.
        # Thin layered parts can still be reconstructed as sketches plus the
        # independently recognized conical cuts. Full STEP checks decide
        # acceptance; the section-volume estimate only screens proposals.
        if min(data.mesh.extents) / max(data.mesh.extents) < 0.12:
            try:
                proposals = generate_layered_candidates(
                    data, name, 0.98, 3, profile_tolerance_scale=0.1,
                )
            except Exception:
                return
            for candidate in proposals:
                if candidate.section_consistency >= 0.98 and len(candidate.plan.operations) <= 3:
                    yield candidate, "layered_extrusion_with_conical_bores", True

    @cache
    def get_graph():
        return detect_surface_graph(data)

    def shapes():
        try:
            turned = recover_ring_revolution(data)
        except Exception:
            turned = None
        if turned is not None:
            yield turned, "ring_revolution"
        try:
            trimmed = trimmed_extrusion(data)
        except Exception:
            trimmed = None
        if trimmed is not None:
            yield trimmed, "conically_trimmed_extrusion"
        for candidate, method, restore_bores in candidates():
            try:
                shape = build_plan(candidate.plan).val()
                if restore_bores:
                    if not shape.isValid() or len(shape.Solids()) != 1:
                        continue
                    shape = _cut_conical_bores(shape, data, get_graph(),
                                               candidate.plan.base.axis)
                if shape is not None:
                    yield shape, method
            except Exception:
                continue

        try:
            shape = _chamfered_prism(data, get_graph)
        except Exception:
            shape = None
        if shape is not None:
            yield shape, "rim_chamfered_extrusion"
        try:
            intersecting = recover_intersecting_turns(data)
        except Exception:
            return
        if intersecting is not None:
            yield intersecting, "intersecting_turned_walls"

    for shape, method in shapes():
        with tempfile.TemporaryDirectory(dir=directory, prefix="sweep-") as temporary:
            working = Path(temporary)
            try:
                if not shape.isValid() or len(shape.Solids()) != 1:
                    continue
                source_volume = abs(float(data.mesh.volume))
                if abs(shape.Volume() - source_volume) > source_volume * 0.02:
                    continue
                faces = shape.Faces()
                # The turned fits account for every band or patch. Section
                # sketches also need the independent curved-support check.
                if (method not in {"ring_revolution", "intersecting_turned_walls"}
                        and not _preserves_curved_supports(get_graph(), faces)):
                    continue
                cq.exporters.export(shape, str(working / "reconstruction.step"))
                score = score_exported_shape(data, working)
                if not passes_geometry_gate(score, acceptance_threshold(data.diagonal)):
                    continue
                if method == "intersecting_turned_walls":
                    preview_path = working / "reconstruction.stl"
                    delivered = load_step_shape(working / "reconstruction.step")
                    export_stl_preview(delivered, preview_path)
                    preview = trimesh.load_mesh(preview_path)
                    if (not preview.is_volume or preview.body_count != 1
                            or preview.euler_number != data.mesh.euler_number):
                        continue
                elif not shape.exportStl(
                    str(working / "reconstruction.stl"), tolerance=0.01,
                    angularTolerance=0.04, relative=False, parallel=False,
                ):
                    continue
                counts = Counter(face.geomType().lower() for face in faces)
                boundaries = [
                    [point.toTuple() for point in edge.sample(64)[0]]
                    for edge in shape.Edges()
                ]
                graph = {
                    "recovery_method": method,
                    "surfaces": [
                        {"id": f"face-{index}", "kind": face.geomType().lower(),
                         "representation": "fitted", "area_mm2": face.Area()}
                        for index, face in enumerate(faces, 1)
                    ],
                    "adjacency": [],
                    "visualization": {
                        "source_mesh_carrier": False,
                        "global_faceted_fallback": False,
                        "faceted_patch_ids": [],
                        "faceted_source_face_indices": [],
                        "surface_boundaries": boundaries,
                    },
                }
                (working / "surface_graph.json").write_text(
                    json.dumps(graph, indent=2), encoding="utf-8",
                )
                report = ReconstructionReport(
                    id=run_id, status="complete", engine="surface_brep",
                    mesh=data.report, plan=None, score=score,
                    surface=SurfaceBRepReport(
                        recognized_surface_count=len(faces), surface_counts=dict(counts),
                        adjacency_count=len(shape.Edges()), brep_face_count=len(faces),
                        solid_count=1, free_edge_count=0,
                        sewing_tolerance_mm=(
                            data.diagonal * 0.0001 if method == "intersecting_turned_walls" else 0
                        ),
                        closed=True, topology_vertex_count=len(shape.Vertices()),
                        topology_edge_count=len(shape.Edges()),
                    ),
                    warnings=mesh_warnings(data), elapsed_seconds=0,
                )
            except Exception:
                # This construction is optional; its failure must leave the
                # original surface recognizer and exact-facet recovery usable.
                continue
            for name in ("reconstruction.step", "reconstruction.stl", "surface_graph.json"):
                shutil.copy2(working / name, directory / name)
            return report
    return None
