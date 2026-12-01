from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cadquery as cq
import numpy as np
import point_cloud_utils as pcu
import trimesh
from OCP.BRep import BRep_Tool
from OCP.BRepAdaptor import BRepAdaptor_Curve, BRepAdaptor_Surface
from OCP.BRepMesh import BRepMesh_IncrementalMesh
from OCP.BRepTools import BRepTools_WireExplorer
from OCP.GeomAbs import GeomAbs_Line, GeomAbs_Plane
from OCP.TopAbs import TopAbs_FACE, TopAbs_REVERSED, TopAbs_WIRE
from OCP.TopExp import TopExp_Explorer
from OCP.TopLoc import TopLoc_Location
from OCP.TopoDS import TopoDS

from .cad import export_plan
from .mesh import MeshData, surface_samples
from .schemas import ReconstructionPlan, ScoreReport
from .step import (
    load_step_shape,
    shape_is_valid,
    triangulation_arrays,
    unowned_geometry_counts,
)
from .step_preview import premesh_loose_chord_faces


@dataclass(slots=True)
class ScoredCandidate:
    plan: ReconstructionPlan
    report: ScoreReport
    directory: Path


def _load_candidate(path: Path) -> trimesh.Trimesh:
    loaded = trimesh.load(path, force="mesh", process=True)
    if isinstance(loaded, trimesh.Scene):
        loaded = loaded.to_mesh()
    if not isinstance(loaded, trimesh.Trimesh):
        raise ValueError("Candidate did not produce a mesh")
    return loaded


def _step_mesh(shape: cq.Shape, tolerance: float) -> trimesh.Trimesh:
    vertices, triangles, normals = [], [], []
    explorer = TopExp_Explorer(shape.wrapped, TopAbs_FACE)
    while explorer.More():
        face = TopoDS.Face_s(explorer.Current())
        surface = BRepAdaptor_Surface(face)
        wires = TopExp_Explorer(face, TopAbs_WIRE)
        if surface.GetType() != GeomAbs_Plane or not wires.More():
            break
        wire = TopoDS.Wire_s(wires.Current())
        wires.Next()
        if wires.More():
            break
        edges = BRepTools_WireExplorer(wire, face)
        points = []
        while edges.More():
            if BRepAdaptor_Curve(edges.Current()).GetType() != GeomAbs_Line:
                break
            point = BRep_Tool.Pnt_s(edges.CurrentVertex())
            points.append((point.X(), point.Y(), point.Z()))
            edges.Next()
        if edges.More() or len(points) != 3:
            break
        offset = len(vertices)
        vertices.extend(points)
        triangles.append((offset, offset + 1, offset + 2))
        normal = surface.Plane().Axis().Direction()
        sign = -1 if face.Orientation() == TopAbs_REVERSED else 1
        normals.append((sign * normal.X(), sign * normal.Y(), sign * normal.Z()))
        explorer.Next()
    else:
        if triangles:
            # Exact triangles read from the delivered STEP, not its preview.
            # Raw topology traversal avoids remeshing and wrapper allocation
            # for tens of thousands of already triangular planar faces.
            vertices = np.asarray(vertices)
            triangles = np.asarray(triangles)
            corners = vertices[triangles]
            cross = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
            reversed_faces = np.einsum("ij,ij->i", cross, normals) < 0
            triangles[reversed_faces] = triangles[reversed_faces, ::-1]
            return trimesh.Trimesh(vertices=vertices, faces=triangles, process=True)
    # CadQuery's mesh helper uses relative deflection. Verification tolerances
    # are millimetres, so create an absolute-deflection mesh before extracting it.
    premesh_loose_chord_faces(shape, tolerance, 0.04)
    mesher = BRepMesh_IncrementalMesh(shape.wrapped, tolerance, False, 0.04, False)
    if not mesher.IsDone():
        raise ValueError("The exported STEP could not be tessellated for verification")
    # Preserve CadQuery's mesh readiness check before reading native arrays.
    # Some curved trims are remeshed here even after absolute meshing.
    shape.mesh(tolerance, angularTolerance=0.04)
    point_blocks, face_blocks = [], []
    offset = 0
    for face in shape.Faces():
        location = TopLoc_Location()
        poly = BRep_Tool.Triangulation_s(face.wrapped, location)
        if poly is None:
            continue
        points, indices = triangulation_arrays(poly, location)
        indices += offset
        if face.wrapped.Orientation() == TopAbs_REVERSED:
            indices = indices[:, (0, 2, 1)]
        point_blocks.append(points)
        face_blocks.append(indices)
        offset += len(points)
    if not offset or not any(len(block) for block in face_blocks):
        raise ValueError("The exported STEP produced no verification triangles")
    return trimesh.Trimesh(
        vertices=np.concatenate(point_blocks),
        faces=np.concatenate(face_blocks),
        process=True,
    )


def _spatial_samples(points: np.ndarray, maximum: int) -> np.ndarray:
    """Select deterministic voxel representatives and global geometric extrema."""

    ordered = points[np.lexsort((points[:, 2], points[:, 1], points[:, 0]))]
    extrema = []
    for axis in range(3):
        coordinates = ordered[:, axis]
        for value in (np.min(coordinates), np.max(coordinates)):
            # Lexicographic tie-breaking makes the result independent of input order.
            extrema.append(ordered[np.flatnonzero(coordinates == value)[0]])
    extrema = np.unique(np.asarray(extrema), axis=0)
    if len(extrema) >= maximum:
        return extrema[:maximum]

    origin = np.min(ordered, axis=0)
    span = np.ptp(ordered, axis=0)
    span[span == 0] = 1
    budget = maximum - len(extrema)

    point_indices = np.arange(len(points))
    normalized = np.ascontiguousarray(((ordered - origin) / span).T)

    def cell_starts(resolution: int) -> np.ndarray:
        cells = (normalized * resolution).astype(np.int64)
        np.minimum(cells, resolution - 1, out=cells)
        keys = (cells[0] * resolution + cells[1]) * resolution + cells[2]
        # For compact grids reduce directly to the first ordered point per cell.
        if resolution ** 3 <= len(points) * 2:
            first = np.full(resolution ** 3, len(points), dtype=np.intp)
            np.minimum.at(first, keys, point_indices)
            return first[first < len(points)]
        return np.unique(keys, return_index=True)[1]

    # Use the finest grid that fits the budget. On surfaces this adapts to their
    # occupied voxels instead of wasting most probes on an empty 3-D grid.
    low = 1
    best = cell_starts(low)
    high = 2
    while len(best) < budget:
        current = cell_starts(high)
        if len(current) > budget:
            while high - low > 1:
                middle = (low + high) // 2
                candidate = cell_starts(middle)
                if len(candidate) <= budget:
                    low, best = middle, candidate
                else:
                    high = middle
            break
        low, best = high, current
        if len(best) == budget or high == budget:
            break
        high = min(high * 2, budget)

    return np.unique(np.vstack((extrema, ordered[best])), axis=0)


def _local_samples(mesh: trimesh.Trimesh) -> np.ndarray:
    """Include mesh nodes and small triangle interiors regardless of their area.

    Uniform area sampling alone can miss a narrow bore. Bound the extra work on
    dense inputs with spatial representatives rather than arbitrary file ordering;
    component correspondence is checked separately and never sampled.
    """

    maximum = 20_000
    vertices = np.asarray(mesh.vertices)
    if len(vertices) > maximum:
        vertices = _spatial_samples(vertices, maximum)
    centers = mesh.vertices[mesh.faces].mean(axis=1)
    if len(centers) > maximum:
        # Preserve the small-triangle bias, with geometric tie-breaking for the
        # equal-area triangles produced by regular tessellations.
        order = np.lexsort(
            (centers[:, 2], centers[:, 1], centers[:, 0], mesh.area_faces)
        )
        centers = np.unique(
            np.vstack(
                (
                    _spatial_samples(centers, maximum // 2),
                    centers[order[: maximum // 2]],
                )
            ),
            axis=0,
        )
    return np.vstack((vertices, centers))


def _point_mesh_distances(
    mesh: trimesh.Trimesh,
    points: np.ndarray,
) -> np.ndarray:
    """Return exact point-to-triangle distances using a compiled AABB query.

    ``trimesh.proximity.closest_point`` is accurate, but its Python-facing
    traversal is expensive for the dense tessellations used as ground truth.
    Point Cloud Utils performs the same closest-triangle query in compiled
    code. Keep the trimesh path as a compatibility fallback for malformed or
    unusual meshes that the accelerated backend rejects.
    """

    try:
        distances, _, _ = pcu.closest_points_on_mesh(
            np.ascontiguousarray(points, dtype=np.float64),
            np.ascontiguousarray(mesh.vertices, dtype=np.float64),
            np.ascontiguousarray(mesh.faces, dtype=np.int32),
        )
        return np.asarray(distances, dtype=np.float64)
    except (RuntimeError, ValueError):
        return np.asarray(
            trimesh.proximity.closest_point(mesh, points)[1],
            dtype=np.float64,
        )


def score_exported_shape(
    data: MeshData,
    directory: Path,
    candidate_count: int = 1,
    complexity: float = 0.0,
    require_solid: bool = True,
    *,
    verify_step_geometry: bool = True,
) -> ScoreReport:
    """Measure the delivered STEP. Preview-only scoring is restricted to search."""

    step_shape = load_step_shape(directory / "reconstruction.step")
    solids = step_shape.Solids()
    face_count = len(step_shape.Faces()) if shape_is_valid(step_shape) else 0
    valid_brep = bool(face_count)
    if len(solids) == 1 and step_shape.wrapped.IsEqual(solids[0].wrapped):
        # The validated root owns every subshape, including any cavity shells.
        unowned = {}
        valid_solid = valid_brep
    else:
        unowned = unowned_geometry_counts(step_shape)
        valid_solid = bool(
            valid_brep
            and solids
            and all(solid.isValid() for solid in solids)
            and sum(len(solid.Faces()) for solid in solids) == face_count
            and not unowned
        )
    tessellation = max(min(data.diagonal * 0.00005, 0.01), 1e-7)
    candidate_mesh = (
        _step_mesh(step_shape, tessellation)
        if verify_step_geometry
        else _load_candidate(directory / "reconstruction.stl")
    )
    target_points = surface_samples(data.mesh)
    candidate_points = surface_samples(candidate_mesh)
    # Query each mesh once so dense inputs build their spatial index once.
    # Preserve the same area samples and local probes, keeping their statistics
    # separate after the shared distance query.
    candidate_probes = (
        np.vstack((candidate_points, _local_samples(candidate_mesh)))
        if verify_step_geometry else candidate_points
    )
    target_probes = (
        np.vstack((target_points, _local_samples(data.mesh)))
        if verify_step_geometry else target_points
    )
    candidate_distances = _point_mesh_distances(data.mesh, candidate_probes)
    target_distances = _point_mesh_distances(candidate_mesh, target_probes)
    candidate_to_target = candidate_distances[:len(candidate_points)]
    target_to_candidate = target_distances[:len(target_points)]
    distances = np.concatenate((candidate_to_target, target_to_candidate))

    rms = float(np.sqrt(np.mean(distances**2)))
    p95 = float(np.percentile(distances, 95))
    maximum = float(np.max(distances))
    local_max = None
    if verify_step_geometry:
        local_max = max(
            float(np.max(target_distances[len(target_points):])),
            float(np.max(candidate_distances[len(candidate_points):])),
        )
    # Strict scores use the validated STEP solid's volume. Preview-only scores
    # need the tessellation's watertightness before using its mesh volume.
    volume_comparable = bool(
        data.mesh.is_watertight
        and (valid_solid if verify_step_geometry else candidate_mesh.is_watertight)
    )
    volume_error = 0.0
    if volume_comparable:
        target_volume = abs(float(data.mesh.volume))
        candidate_volume = (
            sum(abs(float(solid.Volume())) for solid in solids)
            if verify_step_geometry else abs(float(candidate_mesh.volume))
        )
        volume_error = abs(candidate_volume - target_volume) / max(target_volume, 1e-9) * 100
    valid = valid_solid if require_solid else valid_brep
    diagonal = max(data.diagonal, 1e-9)
    score = (
        rms / diagonal
        + 0.5 * p95 / diagonal
        + 0.2 * volume_error / 100
        + complexity
        + (0 if valid else 100)
    )
    return ScoreReport(
        score=float(score),
        chamfer_rms_mm=rms,
        chamfer_p95_mm=p95,
        chamfer_max_mm=maximum,
        volume_error_percent=float(volume_error),
        valid_solid=valid_solid,
        candidate_count=candidate_count,
        valid_brep=valid_brep,
        volume_comparable=volume_comparable,
        step_geometry_verified=verify_step_geometry,
        component_count_match=(
            data.report.body_count == len(step_shape.Shells())
            and (data.report.solid_count is None or data.report.solid_count == len(solids))
            if data.mesh.is_watertight and verify_step_geometry
            else None
        ),
        source_component_count=data.report.body_count,
        step_shell_count=len(step_shape.Shells()),
        source_solid_count=data.report.solid_count,
        step_solid_count=len(solids),
        unowned_geometry_counts=unowned,
        verification_tessellation_mm=tessellation if verify_step_geometry else None,
        local_max_mm=local_max,
    )


def score_plan(
    data: MeshData,
    plan: ReconstructionPlan,
    directory: Path,
    candidate_count: int,
) -> ScoredCandidate:
    # Search candidates use a coarser preview tessellation. The STEP B-rep is
    # identical, while avoiding high-quality browser meshing for every plan in
    # the search. The selected final model is exported at display quality.
    export_plan(plan, directory, high_quality_stl=False)
    # Conciseness is only a tie-breaker. A larger penalty caused small real
    # fillets, chamfers, and holes to be deleted because omitting them reduced
    # the score more than their localized surface error increased it.
    active_operation_count = sum(
        not operation.suppressed for operation in plan.operations
    )
    complexity = (
        active_operation_count + len(getattr(plan.base, "holes", []))
    ) * 0.00001
    report = score_exported_shape(
        data,
        directory,
        candidate_count=candidate_count,
        complexity=complexity,
        verify_step_geometry=False,
    )
    return ScoredCandidate(plan=plan, report=report, directory=directory)
