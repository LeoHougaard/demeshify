from __future__ import annotations

import math
from copy import copy
from dataclasses import dataclass, field, replace
from fractions import Fraction
from typing import Literal, TypeAlias

import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.csgraph import connected_components, dijkstra, minimum_spanning_tree
from scipy.spatial import cKDTree
from shapely.geometry import Point, Polygon

from .mesh import MeshData

SurfaceKind: TypeAlias = Literal[
    "plane",
    "cylinder",
    "cone",
    "sphere",
    "torus",
    "extrusion",
    "revolution",
    "freeform",
]


@dataclass(slots=True)
class PlanarPatch:
    """One maximal connected planar surface and its local sketch frame."""

    patch_id: str
    face_indices: np.ndarray
    vertex_indices: np.ndarray
    origin: np.ndarray
    normal: np.ndarray
    x_direction: np.ndarray
    y_direction: np.ndarray
    area: float
    boundary_loops: list[np.ndarray]
    polygon: Polygon | None
    boundary_loops_3d: list[np.ndarray] = field(default_factory=list)
    rms_error: float = 0.0
    max_error: float = 0.0
    normal_error_degrees: float = 0.0
    kind: Literal["plane"] = field(default="plane", init=False)

    def project(self, point: np.ndarray) -> np.ndarray:
        relative = np.asarray(point, dtype=float) - self.origin
        return np.asarray(
            [relative @ self.x_direction, relative @ self.y_direction],
            dtype=float,
        )

    def contains_projected(self, point: np.ndarray, tolerance: float) -> bool:
        return bool(
            self.polygon is None
            or self.polygon.buffer(tolerance).covers(Point(self.project(point)))
        )


@dataclass(slots=True)
class CylindricalPatch:
    """A connected portion of an infinite analytic cylinder."""

    patch_id: str
    face_indices: np.ndarray
    vertex_indices: np.ndarray
    origin: np.ndarray
    axis: np.ndarray
    radius: float
    start: float
    end: float
    area: float
    boundary_loops: list[np.ndarray]
    rms_error: float
    max_error: float
    normal_error_degrees: float
    kind: Literal["cylinder"] = field(default="cylinder", init=False)


@dataclass(slots=True)
class ConicalPatch:
    """A connected portion of an analytic cone or conical frustum."""

    patch_id: str
    face_indices: np.ndarray
    vertex_indices: np.ndarray
    apex: np.ndarray
    axis: np.ndarray
    semi_angle: float
    start: float
    end: float
    area: float
    boundary_loops: list[np.ndarray]
    rms_error: float
    max_error: float
    normal_error_degrees: float
    shared_fillet_trim: bool = False
    kind: Literal["cone"] = field(default="cone", init=False)


@dataclass(slots=True)
class SphericalPatch:
    """A connected portion of an analytic sphere."""

    patch_id: str
    face_indices: np.ndarray
    vertex_indices: np.ndarray
    center: np.ndarray
    radius: float
    area: float
    boundary_loops: list[np.ndarray]
    rms_error: float
    max_error: float
    normal_error_degrees: float
    kind: Literal["sphere"] = field(default="sphere", init=False)


@dataclass(slots=True)
class ToroidalPatch:
    """A connected portion of an analytic torus."""

    patch_id: str
    face_indices: np.ndarray
    vertex_indices: np.ndarray
    center: np.ndarray
    axis: np.ndarray
    major_radius: float
    minor_radius: float
    area: float
    boundary_loops: list[np.ndarray]
    rms_error: float
    max_error: float
    normal_error_degrees: float
    kind: Literal["torus"] = field(default="torus", init=False)


@dataclass(slots=True)
class LinearExtrusionPatch:
    """A B-spline/profile curve translated along one constant direction."""

    patch_id: str
    face_indices: np.ndarray
    vertex_indices: np.ndarray
    direction: np.ndarray
    profile_points: np.ndarray
    start: float
    end: float
    area: float
    boundary_loops: list[np.ndarray]
    rms_error: float
    max_error: float
    normal_error_degrees: float
    kind: Literal["extrusion"] = field(default="extrusion", init=False)


@dataclass(slots=True)
class SurfaceOfRevolutionPatch:
    """A general B-spline/profile curve revolved around a fixed axis."""

    patch_id: str
    face_indices: np.ndarray
    vertex_indices: np.ndarray
    origin: np.ndarray
    axis: np.ndarray
    radial_direction: np.ndarray
    profile_points: np.ndarray
    area: float
    boundary_loops: list[np.ndarray]
    rms_error: float
    max_error: float
    normal_error_degrees: float
    kind: Literal["revolution"] = field(default="revolution", init=False)


@dataclass(slots=True)
class FreeformPatch:
    """A connected residual surface that is not one elementary analytic type.

    These faces are deliberately retained instead of being forced into a bad
    primitive.  A later B-spline/NURBS fitting stage can parameterize them.
    """

    patch_id: str
    face_indices: np.ndarray
    vertex_indices: np.ndarray
    area: float
    boundary_loops: list[np.ndarray]
    kind: Literal["freeform"] = field(default="freeform", init=False)


SurfacePatch: TypeAlias = (
    PlanarPatch
    | CylindricalPatch
    | ConicalPatch
    | SphericalPatch
    | ToroidalPatch
    | LinearExtrusionPatch
    | SurfaceOfRevolutionPatch
    | FreeformPatch
)


@dataclass(slots=True)
class SurfaceAdjacency:
    """Shared mesh boundary between two recognized surface patches."""

    first_patch_id: str
    second_patch_id: str
    boundary_curves: list[np.ndarray]


@dataclass(slots=True)
class SurfaceGraph:
    planar_patches: list[PlanarPatch] = field(default_factory=list)
    cylindrical_patches: list[CylindricalPatch] = field(default_factory=list)
    conical_patches: list[ConicalPatch] = field(default_factory=list)
    spherical_patches: list[SphericalPatch] = field(default_factory=list)
    toroidal_patches: list[ToroidalPatch] = field(default_factory=list)
    extrusion_patches: list[LinearExtrusionPatch] = field(default_factory=list)
    revolution_patches: list[SurfaceOfRevolutionPatch] = field(default_factory=list)
    freeform_patches: list[FreeformPatch] = field(default_factory=list)
    adjacency: list[SurfaceAdjacency] = field(default_factory=list)
    face_patch_ids: np.ndarray = field(
        default_factory=lambda: np.empty(0, dtype=object)
    )
    source_face_indices: np.ndarray | None = None

    @property
    def patches(self) -> list[SurfacePatch]:
        return [
            *self.planar_patches,
            *self.cylindrical_patches,
            *self.conical_patches,
            *self.spherical_patches,
            *self.toroidal_patches,
            *self.extrusion_patches,
            *self.revolution_patches,
            *self.freeform_patches,
        ]

    def patch(self, patch_id: str) -> SurfacePatch | None:
        return next(
            (patch for patch in self.patches if patch.patch_id == patch_id),
            None,
        )


@dataclass(slots=True)
class _AnalyticFit:
    kind: Literal["cylinder", "cone", "sphere", "torus"]
    parameters: dict[str, np.ndarray | float]
    rms_error: float
    max_error: float
    normal_error_degrees: float
    score: float


def _canonical_direction(direction: np.ndarray) -> np.ndarray:
    result = np.asarray(direction, dtype=float)
    result /= max(float(np.linalg.norm(result)), 1e-15)
    dominant = int(np.argmax(np.abs(result)))
    if result[dominant] < 0:
        result = -result
    return result


def _plane_basis(normal: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    reference = (
        np.asarray([1.0, 0.0, 0.0])
        if abs(float(normal[0])) < 0.8
        else np.asarray([0.0, 1.0, 0.0])
    )
    x_direction = np.cross(normal, reference)
    x_direction /= np.linalg.norm(x_direction)
    return x_direction, np.cross(normal, x_direction)


def _edge_chains(edges: np.ndarray) -> list[np.ndarray]:
    """Turn unordered vertex-index edges into maximal open or closed chains."""

    if len(edges) == 0:
        return []
    adjacency: dict[int, list[int]] = {}
    remaining: set[tuple[int, int]] = set()
    for raw_first, raw_second in np.asarray(edges, dtype=np.int64):
        first, second = int(raw_first), int(raw_second)
        if first == second:
            continue
        key = tuple(sorted((first, second)))
        remaining.add(key)
        adjacency.setdefault(first, []).append(second)
        adjacency.setdefault(second, []).append(first)

    chains: list[np.ndarray] = []
    while remaining:
        degree_one = next(
            (
                vertex
                for edge in remaining
                for vertex in edge
                if sum(
                    tuple(sorted((vertex, neighbor))) in remaining
                    for neighbor in adjacency.get(vertex, [])
                )
                == 1
            ),
            None,
        )
        start = degree_one if degree_one is not None else next(iter(remaining))[0]
        chain = [start]
        previous: int | None = None
        current = start
        while True:
            choices = [
                neighbor
                for neighbor in adjacency.get(current, [])
                if neighbor != previous
                and tuple(sorted((current, neighbor))) in remaining
            ]
            if not choices:
                break
            following = choices[0]
            remaining.remove(tuple(sorted((current, following))))
            chain.append(following)
            previous, current = current, following
            if current == start:
                break
        if len(chain) >= 2:
            chains.append(np.asarray(chain, dtype=np.int64))
    simple_chains: list[np.ndarray] = []
    pending = chains
    while pending:
        chain = pending.pop()
        positions: dict[int, int] = {}
        split: tuple[int, int] | None = None
        for index, raw_vertex in enumerate(chain):
            vertex = int(raw_vertex)
            previous = positions.get(vertex)
            if previous is not None and not (
                previous == 0 and index == len(chain) - 1
            ):
                split = (previous, index)
                break
            positions[vertex] = index
        if split is None:
            simple_chains.append(chain)
            continue
        first, second = split
        cycle = chain[first : second + 1]
        remainder = np.r_[chain[: first + 1], chain[second + 1 :]]
        if len(cycle) >= 3:
            pending.append(cycle)
        if len(remainder) >= 2:
            pending.append(remainder)
    return simple_chains




class DenseFacetingAbort(RuntimeError):
    """The full-resolution B-rep would need more per-triangle facets than allowed."""


# Recognition this fragmented cannot be trimmed and sewn into a fitted solid:
# more surfaces than this, averaging fewer triangles than this each.
FRAGMENTED_SURFACE_COUNT = 2_000
FRAGMENTED_TRIANGLES_PER_SURFACE = 30


def _is_fragmented(triangle_count: int, surface_count: int) -> bool:
    return bool(
        surface_count > FRAGMENTED_SURFACE_COUNT
        and triangle_count < surface_count * FRAGMENTED_TRIANGLES_PER_SURFACE
    )

def _adjacency_rows_within(mesh: object, faces: set[int]) -> np.ndarray:
    """Face-adjacency rows whose two faces both lie in ``faces``, in mesh order.

    Equivalent to scanning every row and keeping those with both faces in the
    set, without a Python-level pass over the whole mesh for each region.
    """

    adjacency = np.asarray(mesh.face_adjacency, dtype=np.int64)
    member = np.zeros(len(mesh.faces), dtype=bool)
    if faces:
        member[np.fromiter(faces, dtype=np.int64, count=len(faces))] = True
    if not len(adjacency):
        return adjacency.reshape((0, 2))
    return adjacency[member[adjacency[:, 0]] & member[adjacency[:, 1]]]


def _boundary_loops(mesh: object, face_indices: np.ndarray) -> list[np.ndarray]:
    faces = np.asarray(mesh.faces[face_indices], dtype=np.int64)
    if len(faces) == 0:
        return []
    all_edges = np.sort(
        np.vstack((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]])),
        axis=1,
    )
    unique_edges, counts = np.unique(all_edges, axis=0, return_counts=True)
    boundary_edges = unique_edges[counts == 1]
    return [
        np.asarray(mesh.vertices[chain], dtype=float)
        for chain in _edge_chains(boundary_edges)
    ]


def _longest_cyclic_run(mask: np.ndarray) -> np.ndarray:
    """Return indices of the longest true run in a cyclic boundary mask."""

    mask = np.asarray(mask, dtype=bool)
    if not np.any(mask):
        return np.empty(0, dtype=np.int64)
    doubled = np.r_[mask, mask]
    best_start = 0
    best_length = 0
    run_start: int | None = None
    for index, selected in enumerate(doubled):
        if selected and run_start is None:
            run_start = index
        if run_start is None:
            continue
        if selected and index != len(doubled) - 1:
            continue
        run_end = index + 1 if selected else index
        run_length = min(run_end - run_start, len(mask))
        if run_start < len(mask) and run_length > best_length:
            best_start, best_length = run_start, run_length
        run_start = None
    return np.arange(best_start, best_start + best_length, dtype=np.int64) % len(mask)


def _point_to_polyline_distances(
    points: np.ndarray,
    polyline: np.ndarray,
) -> np.ndarray:
    """Return nearest-segment distances without assuming equal sampling."""

    distances = np.full(len(points), math.inf, dtype=float)
    for start, end in zip(polyline[:-1], polyline[1:], strict=False):
        vector = end - start
        length_squared = float(vector @ vector)
        if length_squared <= 1e-20:
            continue
        parameters = np.clip(((points - start) @ vector) / length_squared, 0.0, 1.0)
        projected = start + parameters[:, None] * vector
        distances = np.minimum(distances, np.linalg.norm(points - projected, axis=1))
    return distances



def _points_near_polyline(
    points: np.ndarray,
    polyline: np.ndarray,
    limit: float,
) -> np.ndarray:
    """``_point_to_polyline_distances(points, polyline) <= limit``, skipping far segments.

    A segment whose bounding box is farther than ``limit`` from the points'
    bounding box along some axis is farther than ``limit`` from every point,
    so it cannot change the result. The margin covers rounding in the
    distances; every remaining segment is evaluated exactly as before.
    """

    if len(points) == 0 or len(polyline) < 2:
        return _point_to_polyline_distances(points, polyline) <= limit
    starts, ends = polyline[:-1], polyline[1:]
    low = np.minimum(starts, ends)
    high = np.maximum(starts, ends)
    point_low, point_high = points.min(axis=0), points.max(axis=0)
    scale = 1.0 + float(max(np.max(np.abs(points)), np.max(np.abs(polyline))))
    reach = limit + 1e-9 * scale
    near = np.all((low <= point_high + reach) & (high >= point_low - reach), axis=1)
    if near.all():
        return _point_to_polyline_distances(points, polyline) <= limit
    near_points = np.zeros(len(points), dtype=bool)
    # Evaluate each maximal run of nearby segments as its own polyline, which
    # visits exactly those segments with the original arithmetic.
    kept = np.flatnonzero(near)
    for run in np.split(kept, np.flatnonzero(np.diff(kept) != 1) + 1):
        if len(run):
            segment_points = polyline[run[0]:run[-1] + 2]
            near_points |= _point_to_polyline_distances(points, segment_points) <= limit
    return near_points


def _ordered_cloud_path(
    coordinates: np.ndarray,
    distance_tolerance: float,
) -> np.ndarray | None:
    """Order a dense 2-D sampling of one non-branching curve."""

    coordinates = np.asarray(coordinates, dtype=float)
    local_scale = float(np.linalg.norm(np.ptp(coordinates, axis=0)))
    cell = max(distance_tolerance * 0.4, local_scale * 1e-7, 1e-9)
    keys = np.round(coordinates / cell).astype(np.int64)
    _, unique_indices = np.unique(keys, axis=0, return_index=True)
    unique = coordinates[np.sort(unique_indices)]
    if len(unique) < 4:
        return None

    neighbor_count = min(9, len(unique))
    neighbor_distances, neighbor_indices = cKDTree(unique).query(
        unique,
        k=neighbor_count,
    )
    rows: list[int] = []
    columns: list[int] = []
    weights: list[float] = []
    for source in range(len(unique)):
        for distance, target in zip(
            np.atleast_1d(neighbor_distances[source])[1:],
            np.atleast_1d(neighbor_indices[source])[1:],
            strict=False,
        ):
            if not math.isfinite(float(distance)) or int(target) == source:
                continue
            rows.extend((source, int(target)))
            columns.extend((int(target), source))
            weights.extend((float(distance), float(distance)))
    graph = csr_matrix(
        (weights, (rows, columns)),
        shape=(len(unique), len(unique)),
    )
    tree = minimum_spanning_tree(graph)
    tree = tree + tree.T
    from_seed = np.asarray(dijkstra(tree, indices=0), dtype=float)
    if not np.any(np.isfinite(from_seed)):
        return None
    first_end = int(np.argmax(np.where(np.isfinite(from_seed), from_seed, -1.0)))
    from_end, predecessors = dijkstra(
        tree,
        indices=first_end,
        return_predecessors=True,
    )
    from_end = np.asarray(from_end, dtype=float)
    second_end = int(np.argmax(np.where(np.isfinite(from_end), from_end, -1.0)))
    path = [second_end]
    while path[-1] != first_end:
        predecessor = int(predecessors[path[-1]])
        if predecessor < 0:
            return None
        path.append(predecessor)
    return unique[np.asarray(path[::-1], dtype=np.int64)]


def _profile_from_reduced_cloud(
    reduced: np.ndarray,
    direction: np.ndarray,
    start: float,
    distance_tolerance: float,
) -> np.ndarray | None:
    """Order a trimmed extrusion profile from all collapsed surface nodes.

    Boolean intersections can remove both constant-parameter end curves from
    an extrusion. Collapsing every node along the sweep direction still leaves
    a dense one-dimensional cloud. The weighted diameter of its k-nearest-
    neighbor minimum spanning tree recovers the profile order; the caller then
    rejects shortcuts or branches with an explicit node-to-polyline residual.
    """

    first, second = _plane_basis(direction)
    coordinates = np.column_stack((reduced @ first, reduced @ second))
    ordered = _ordered_cloud_path(coordinates, distance_tolerance)
    if ordered is None:
        return None
    profile = (
        ordered[:, 0, None] * first
        + ordered[:, 1, None] * second
        + start * direction
    )
    return profile if len(profile) >= 4 else None


def _fit_linear_extrusion_patch(
    mesh: object,
    face_indices: np.ndarray,
    distance_tolerance: float,
    normal_tolerance_degrees: float,
    index: int,
) -> LinearExtrusionPatch | None:
    """Recognize a general profile translated along a constant direction."""

    normals = np.asarray(mesh.face_normals[face_indices], dtype=float)
    # Three quadrilateral strips (six triangles) are the smallest profile run
    # that supplies two consistent local circumcircles. Shorter runs remain
    # underdetermined and are left in their original representation.
    if len(normals) < 6:
        return None
    _, singular_values, directions = np.linalg.svd(normals, full_matrices=False)
    if singular_values[1] <= 1e-12:
        return None
    direction = _canonical_direction(directions[-1])
    normal_alignment = np.abs(normals @ direction)
    normal_errors = np.degrees(np.arcsin(np.clip(normal_alignment, 0.0, 1.0)))
    normal_error = float(np.percentile(normal_errors, 95))
    if normal_error > normal_tolerance_degrees:
        return None

    vertex_indices = np.unique(mesh.faces[face_indices])
    points = np.asarray(mesh.vertices[vertex_indices], dtype=float)
    axial = points @ direction
    start, end = float(np.min(axial)), float(np.max(axial))
    span = end - start
    if span <= distance_tolerance * 5:
        return None
    loops = _boundary_loops(mesh, face_indices)
    if not loops:
        return None

    threshold = max(distance_tolerance * 3, span * 0.002)
    profile_points: np.ndarray | None = None
    for loop in sorted(loops, key=len, reverse=True):
        loop_axial = loop @ direction
        indices = _longest_cyclic_run(loop_axial <= start + threshold)
        if len(indices) >= 4:
            profile_points = np.asarray(loop[indices], dtype=float)
            break

    # Every surface node should reduce to the same transverse profile after
    # removing its displacement along the extrusion direction.
    reduced = points - np.outer(axial - start, direction)
    if profile_points is None:
        profile_points = _profile_from_reduced_cloud(
            reduced,
            direction,
            start,
            distance_tolerance,
        )
    if profile_points is None:
        return None
    errors = _point_to_polyline_distances(reduced, profile_points)
    rms_error, max_error = _fit_statistics(errors)
    if rms_error > distance_tolerance * 2 or max_error > distance_tolerance * 5:
        cloud_profile = _profile_from_reduced_cloud(
            reduced,
            direction,
            start,
            distance_tolerance,
        )
        if cloud_profile is not None:
            cloud_errors = _point_to_polyline_distances(reduced, cloud_profile)
            cloud_rms, cloud_max = _fit_statistics(cloud_errors)
            if (cloud_rms, cloud_max) < (rms_error, max_error):
                profile_points = cloud_profile
                rms_error, max_error = cloud_rms, cloud_max
    if rms_error > distance_tolerance * 2 or max_error > distance_tolerance * 5:
        return None
    return LinearExtrusionPatch(
        patch_id=f"extrusion-{index:03d}",
        face_indices=np.asarray(face_indices, dtype=np.int64),
        vertex_indices=vertex_indices,
        direction=direction,
        profile_points=profile_points,
        start=start,
        end=end,
        area=float(np.sum(mesh.area_faces[face_indices])),
        boundary_loops=loops,
        rms_error=rms_error,
        max_error=max_error,
        normal_error_degrees=normal_error,
    )


def _revolution_normal_jacobian(
    parameters: np.ndarray, centers: np.ndarray, normals: np.ndarray, scale: float,
) -> np.ndarray:
    raw_axis = parameters[:3]
    length = max(float(np.linalg.norm(raw_axis)), 1e-12)
    axis = raw_axis / length
    # Shifting the origin along the axis leaves the cross product invariant.
    offsets = centers - parameters[3:]
    tangents = np.cross(axis, offsets)
    radii = np.linalg.norm(tangents, axis=1)
    floor = scale * 1e-5
    denominator = np.maximum(radii, floor)
    projection = np.einsum("ij,ij->i", normals, tangents) / denominator**2
    projection[radii <= floor] = 0.0
    gradient = (normals - projection[:, None] * tangents) / denominator[:, None]
    axis_gradient = np.cross(offsets, gradient)
    jac = np.zeros((len(centers) + 1, 6))
    if length > 1e-12:
        axis_gradient -= np.outer(axis_gradient @ axis, axis)
        jac[-1, :3] = 0.1 * axis
    jac[:-1, :3] = axis_gradient / length
    jac[:-1, 3:] = np.cross(axis, gradient)
    return jac


def _fit_surface_of_revolution_patch(
    mesh: object,
    face_indices: np.ndarray,
    distance_tolerance: float,
    normal_tolerance_degrees: float,
    index: int,
) -> SurfaceOfRevolutionPatch | None:
    """Fit ``profile(v)`` rotated about one line from nodes and normals."""

    if len(face_indices) < 16:
        return None
    vertex_indices = np.unique(mesh.faces[face_indices])
    points = np.asarray(mesh.vertices[vertex_indices], dtype=float)
    sample_indices = np.linspace(
        0,
        len(face_indices) - 1,
        min(1200, len(face_indices)),
        dtype=int,
    )
    centers = np.asarray(mesh.triangles_center[face_indices[sample_indices]], dtype=float)
    normals = np.asarray(mesh.face_normals[face_indices[sample_indices]], dtype=float)
    center = np.mean(centers, axis=0)
    scale = float(np.linalg.norm(np.ptp(centers, axis=0)))
    if scale <= distance_tolerance * 5:
        return None

    candidates: list[np.ndarray] = []
    for values in (centers - center, normals):
        _, _, directions = np.linalg.svd(values, full_matrices=False)
        candidates.extend(directions)
    best: tuple[float, np.ndarray, np.ndarray, np.ndarray] | None = None
    lower = np.r_[[-1.5] * 3, center - scale * 2]
    upper = np.r_[[1.5] * 3, center + scale * 2]
    for raw_direction in candidates:
        initial_axis = _canonical_direction(raw_direction)
        plane_normals = np.cross(normals, np.broadcast_to(initial_axis, normals.shape))
        matrix = np.vstack((plane_normals, initial_axis))
        target = np.r_[
            np.einsum("ij,ij->i", plane_normals, centers),
            float(initial_axis @ center),
        ]
        initial_origin = np.linalg.lstsq(matrix, target, rcond=None)[0]
        initial_origin = np.clip(
            initial_origin,
            center - scale * 2,
            center + scale * 2,
        )

        def objective(parameters: np.ndarray) -> np.ndarray:
            raw_axis = parameters[:3]
            raw_length = max(float(np.linalg.norm(raw_axis)), 1e-12)
            axis = raw_axis / raw_length
            origin = parameters[3:]
            # An axis origin is invariant to translation along the axis. Pin
            # that null degree of freedom at the patch center for stable fits.
            origin = origin - axis * float((origin - center) @ axis)
            tangents = np.cross(np.broadcast_to(axis, centers.shape), centers - origin)
            radii = np.linalg.norm(tangents, axis=1)
            residuals = np.einsum("ij,ij->i", normals, tangents)
            residuals /= np.maximum(radii, scale * 1e-5)
            return np.r_[residuals, (raw_length - 1.0) * 0.1]

        try:
            fitted = least_squares(
                objective,
                np.r_[initial_axis, initial_origin],
                jac=lambda x: _revolution_normal_jacobian(x, centers, normals, scale),
                bounds=(lower, upper),
                max_nfev=300,
                loss="soft_l1",
                f_scale=max(math.sin(math.radians(normal_tolerance_degrees)) * 0.3, 0.01),
            )
        except Exception:
            continue
        raw_axis = fitted.x[:3]
        axis = _canonical_direction(raw_axis)
        origin = np.asarray(fitted.x[3:], dtype=float)
        origin -= axis * float((origin - center) @ axis)
        residuals = np.abs(objective(fitted.x)[:-1])
        normal_error = float(
            np.degrees(np.arcsin(np.clip(np.percentile(residuals, 95), 0.0, 1.0)))
        )
        if best is None or normal_error < best[0]:
            best = (normal_error, axis, origin, residuals)
    if best is None or best[0] > normal_tolerance_degrees:
        return None
    normal_error, axis, origin, _ = best

    relative = points - origin
    axial = relative @ axis
    radial_vectors = relative - np.outer(axial, axis)
    radial = np.linalg.norm(radial_vectors, axis=1)
    profile_coordinates = np.column_stack((axial, radial))
    ordered = _ordered_cloud_path(profile_coordinates, distance_tolerance)
    if ordered is None:
        return None
    profile_errors = _point_to_polyline_distances(profile_coordinates, ordered)
    rms_error, max_error = _fit_statistics(profile_errors)
    if rms_error > distance_tolerance * 2 or max_error > distance_tolerance * 5:
        return None
    radial_direction, _ = _plane_basis(axis)
    profile_points = (
        origin
        + ordered[:, 0, None] * axis
        + ordered[:, 1, None] * radial_direction
    )
    return SurfaceOfRevolutionPatch(
        patch_id=f"revolution-{index:03d}",
        face_indices=np.asarray(face_indices, dtype=np.int64),
        vertex_indices=vertex_indices,
        origin=origin,
        axis=axis,
        radial_direction=radial_direction,
        profile_points=profile_points,
        area=float(np.sum(mesh.area_faces[face_indices])),
        boundary_loops=_boundary_loops(mesh, face_indices),
        rms_error=rms_error,
        max_error=max_error,
        normal_error_degrees=normal_error,
    )


def _circular_extrusion_axis(
    patch: LinearExtrusionPatch,
    distance_tolerance: float,
) -> tuple[np.ndarray, np.ndarray, float] | None:
    """Recover the axis line when an extrusion profile is a circular arc."""

    points = np.asarray(patch.profile_points, dtype=float)
    if len(points) < 6:
        return None
    first, second = _plane_basis(patch.direction)
    x = points @ first
    y = points @ second
    matrix = np.column_stack((2 * x, 2 * y, np.ones(len(points))))
    center_x, center_y, constant = np.linalg.lstsq(
        matrix,
        x**2 + y**2,
        rcond=None,
    )[0]
    radius_squared = float(constant + center_x**2 + center_y**2)
    if radius_squared <= distance_tolerance**2:
        return None
    radius = math.sqrt(radius_squared)
    errors = np.abs(np.hypot(x - center_x, y - center_y) - radius)
    if float(np.max(errors)) > distance_tolerance * 3:
        return None
    origin = center_x * first + center_y * second
    return _canonical_direction(patch.direction), origin, radius


def _cylinder_normals_follow_chords(
    triangles: np.ndarray, normals: np.ndarray, axis: np.ndarray, origin: np.ndarray,
    *, allow_transition_slivers: bool = False,
) -> bool:
    """Allow tessellation error without absorbing a flat wall's rounded ends."""
    relative = triangles - origin
    radial = relative - np.einsum("ijk,k->ij", relative, axis)[..., None] * axis
    radial /= np.maximum(np.linalg.norm(radial, axis=2)[..., None], 1e-15)
    middle = np.mean(radial, axis=1)
    middle /= np.maximum(np.linalg.norm(middle, axis=1)[:, None], 1e-15)
    span = np.arccos(np.clip(np.einsum("ijk,ik->ij", radial, middle), -1, 1)).max(axis=1)
    error = np.arccos(np.clip(np.abs(np.einsum("ij,ij->i", normals, middle)), 0, 1))
    if np.percentile(error - span, 95) <= math.radians(0.5):
        return True
    if not allow_transition_slivers:
        return False
    areas = np.linalg.norm(np.cross(
        triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0],
    ), axis=1)
    # Tiny transition triangles should not outweigh the cylinder they border.
    # Weight support by area so the result does not depend on local tessellation
    # density; a broad flat wall still fails this check.
    supported = error - span <= math.radians(0.5)
    if np.sum(areas[supported]) < 0.95 * np.sum(areas):
        return False
    mean_normal = np.average(normals[supported], axis=0, weights=areas[supported])
    variation = np.average(
        np.linalg.norm(np.cross(normals[supported], mean_normal), axis=1) ** 2,
        weights=areas[supported],
    )
    # Area alone would let one broad plane overwhelm its rounded ends. Require
    # measurable curvature in the supporting normals before tolerating slivers.
    return bool(variation >= math.sin(math.radians(1.0)) ** 2)


def _validated_seeded_cylinder_fit(
    mesh: object,
    face_indices: np.ndarray,
    axis: np.ndarray,
    origin: np.ndarray,
    radius: float,
    distance_tolerance: float,
    normal_tolerance_degrees: float,
) -> _AnalyticFit | None:
    """Validate a known circular profile without requiring broad angular support.

    A short CAD arc may contain too little normal variation for the generic
    cylinder least-squares seed. Its profile still determines an exact circle.
    Accept that stronger seed only when every mesh node and face normal agrees
    with the resulting cylinder.
    """

    indices = np.asarray(face_indices, dtype=np.int64)
    if len(indices) < 6:
        return None
    axis = _canonical_direction(np.asarray(axis, dtype=float))
    origin = np.asarray(origin, dtype=float)
    vertex_indices = np.unique(mesh.faces[indices])
    if len(vertex_indices) < 8 or radius <= distance_tolerance:
        return None
    points = np.asarray(mesh.vertices[vertex_indices], dtype=float)
    relative = points - origin
    axial = relative @ axis
    radial = relative - np.outer(axial, axis)
    errors = np.abs(np.linalg.norm(radial, axis=1) - radius)
    rms_error, max_error = _fit_statistics(errors)
    if rms_error > distance_tolerance or max_error > distance_tolerance * 3:
        return None

    centers = np.asarray(mesh.triangles_center[indices], dtype=float)
    center_relative = centers - origin
    center_axial = center_relative @ axis
    expected = center_relative - np.outer(center_axial, axis)
    lengths = np.linalg.norm(expected, axis=1)
    if np.any(lengths <= 1e-12):
        return None
    # End nodes alone can fit a shallow circle across a long flat wall. Check
    # triangle interiors too so that sparse planar spans cannot become bows.
    # Allow ordinary tessellation chord error up to the final geometric budget.
    if float(np.max(np.abs(lengths - radius))) > max(distance_tolerance * 10, 0.12):
        return None
    expected /= lengths[:, None]
    normals = np.asarray(mesh.face_normals[indices], dtype=float)
    normal_error = _normal_error_degrees(normals, expected)
    if normal_error > normal_tolerance_degrees or not _cylinder_normals_follow_chords(
        np.asarray(mesh.triangles[indices]), normals, axis, origin,
    ):
        return None
    start, end = float(np.min(axial)), float(np.max(axial))
    if end - start <= distance_tolerance * 2:
        return None
    axis_origin = origin + start * axis
    return _AnalyticFit(
        kind="cylinder",
        parameters={
            "origin": axis_origin,
            "axis": axis,
            "radius": float(radius),
            "start": 0.0,
            "end": end - start,
        },
        rms_error=rms_error,
        max_error=max_error,
        normal_error_degrees=normal_error,
        score=_fit_score(
            rms_error,
            max_error,
            normal_error,
            distance_tolerance,
            normal_tolerance_degrees,
            0.02,
        ),
    )


def _circular_extrusion_cylinder(
    patch: LinearExtrusionPatch,
    mesh: object,
    distance_tolerance: float,
    normal_tolerance_degrees: float,
    index: int,
) -> CylindricalPatch | None:
    """Promote an entirely circular linear extrusion to an elementary cylinder."""

    candidate = _circular_extrusion_axis(patch, distance_tolerance)
    if candidate is None:
        return None
    axis, origin, radius = candidate
    fit = _validated_seeded_cylinder_fit(
        mesh,
        patch.face_indices,
        axis,
        origin,
        radius,
        distance_tolerance,
        normal_tolerance_degrees,
    )
    if fit is None:
        return None
    cylinder = _make_analytic_patch(mesh, fit, patch.face_indices, index)
    return cylinder if isinstance(cylinder, CylindricalPatch) else None


def _piecewise_linear_revolution_regions(
    data: MeshData,
    patch: SurfaceOfRevolutionPatch,
    distance_tolerance: float,
    normal_tolerance_degrees: float,
    minimum_area: float,
) -> list[tuple[_AnalyticFit, np.ndarray]]:
    return _piecewise_linear_axis_regions(
        data, patch.face_indices, patch.axis, distance_tolerance,
        normal_tolerance_degrees, minimum_area,
    )


def _piecewise_linear_axis_regions(
    data: MeshData,
    face_indices: np.ndarray,
    axis: np.ndarray,
    distance_tolerance: float,
    normal_tolerance_degrees: float,
    minimum_area: float,
) -> list[tuple[_AnalyticFit, np.ndarray]]:
    """Recover complete straight meridian runs without approximating fillets.

    Cone/cylinder normals have a constant axial component. Source adjacency
    separates their plateaus at existing meridian breakpoints; every entire
    plateau must then pass the original primitive fit, or nothing is changed.
    """

    mesh = data.mesh
    indices = np.asarray(face_indices, dtype=np.int64)
    if len(indices) < 16:
        return []
    local_index = np.full(len(mesh.faces), -1, dtype=np.int64)
    local_index[indices] = np.arange(len(indices))
    adjacency = np.asarray(mesh.face_adjacency, dtype=np.int64)
    pairs = local_index[adjacency]
    pairs = pairs[np.all(pairs >= 0, axis=1)]
    normals = np.asarray(mesh.face_normals[indices], dtype=float)
    axial_angles = np.arcsin(np.clip(normals @ axis, -1.0, 1.0))
    # Unequal angular rows can alternate the axial facet normal even on an
    # exact cone. Use the caller's existing normal envelope for proposals;
    # the original complete-union fits still decide acceptance below.
    seed_angle = math.radians(normal_tolerance_degrees)
    pairs = pairs[np.abs(axial_angles[pairs[:, 0]] - axial_angles[pairs[:, 1]]) <= seed_angle]
    graph = coo_matrix(
        (np.ones(len(pairs), dtype=np.uint8), (pairs[:, 0], pairs[:, 1])),
        shape=(len(indices), len(indices)),
    )
    count, labels = connected_components(graph, directed=False)
    # Retain the existing conservative local-consensus limit for smaller
    # mechanical parts rather than launching an unbounded new set of fits.
    maximum_regions = 24 if len(mesh.faces) >= 60_000 else 4
    if not 2 <= count <= maximum_regions:
        return []
    components = [indices[labels == label] for label in range(count)]
    if any(len(component) < 8 or float(np.sum(mesh.area_faces[component])) < minimum_area
           for component in components):
        return []
    result: list[tuple[_AnalyticFit, np.ndarray]] = []
    for component in components:
        fit = _fit_component(
            data, component, distance_tolerance, normal_tolerance_degrees,
            allowed_kinds=("cylinder", "cone"),
        )
        # A straight meridian needs stronger evidence than a generic surface
        # approximation. Keep the existing one-tenth-tolerance convention.
        if fit is None or fit.max_error > distance_tolerance * 0.1:
            return []
        if fit.kind == "cone":
            points = np.asarray(mesh.vertices[np.unique(mesh.faces[component])], dtype=float)
            axial = np.sort(points @ np.asarray(fit.parameters["axis"], dtype=float))
            level_tolerance = max(distance_tolerance * 0.1, data.diagonal * 1e-7)
            level_count = 1 + int(np.sum(np.diff(axial) > level_tolerance))
            # Two rings also describe one chord of a true rounded meridian.
            # Require an independently sampled interior level before calling
            # a sloped run elementary, and retain the whole original if not.
            if level_count < 3:
                return []
        result.append((fit, component))
    return result if any(fit.kind == "cone" for fit, _ in result) else []


def _blended_cone_regions(
    data: MeshData, indices: np.ndarray, loops: list[np.ndarray],
    tolerance: float, normal_tolerance_degrees: float, minimum_area: float,
) -> list[tuple[_AnalyticFit, np.ndarray]]:
    """Split a straight meridian and a round at their shared source ring."""
    if len(loops) != 2 or any(len(loop) < 9 for loop in loops):
        return []
    precision = min(tolerance * 0.1, data.diagonal * 1e-6)
    rim = loops[0][:-1]
    origin = np.mean(rim, axis=0)
    _, _, frame = np.linalg.svd(rim - origin, full_matrices=False)
    axis = frame[-1]
    # Fit a common axis to the first circular rim. Require both loops to be
    # closed, planar circles about this axis before interpreting axial rows.
    xy = (rim - origin) @ frame[:2].T
    offsets = np.linalg.lstsq(
        np.column_stack((2 * xy, np.ones(len(xy)))), np.sum(xy**2, axis=1), rcond=None,
    )[0][:2]
    origin += offsets @ frame[:2]
    for loop in loops:
        relative = loop - origin
        radii = np.linalg.norm(relative @ frame[:2].T, axis=1)
        if (np.linalg.norm(loop[0] - loop[-1]) > precision
                or np.ptp(relative @ axis) > precision or np.ptp(radii) > precision):
            return []
    mesh = data.mesh
    vertices, inverse = np.unique(mesh.faces[indices], return_inverse=True)
    relative = mesh.vertices[vertices] - origin
    heights = relative @ axis
    planar = relative @ frame[:2].T
    radii = np.linalg.norm(planar, axis=1)
    angles = np.arctan2(planar[:, 1], planar[:, 0])
    order = np.argsort(heights)
    rows = np.split(order, np.flatnonzero(np.diff(heights[order]) > precision) + 1)
    if len(rows) < 6:
        return []
    profile = np.empty((len(rows), 2))
    labels = np.empty(len(vertices), dtype=int)
    for number, row in enumerate(rows):
        if len(row) < 8 or np.ptp(radii[row]) > precision or np.ptp(heights[row]) > precision:
            return []
        ordered_angles = np.sort(angles[row])
        gaps = np.diff(np.r_[ordered_angles, ordered_angles[0] + math.tau])
        if np.max(gaps) > math.radians(30):
            return []
        profile[number] = heights[row].mean(), radii[row].mean()
        labels[row] = number
    face_rows = labels[inverse.reshape(-1, 3)]
    if np.any(np.ptp(face_rows, axis=1) != 1):
        return []
    for reverse in (False, True):
        meridian = profile[::-1] if reverse else profile
        line = meridian[1] - meridian[0]
        delta = meridian - meridian[0]
        errors = np.abs(delta[:, 0] * line[1] - delta[:, 1] * line[0])
        departures = np.flatnonzero(errors > precision * np.linalg.norm(line))
        if not len(departures):
            continue
        last = int(departures[0]) - 1
        if last < 2 or len(rows) - last < 4:
            continue
        if reverse:
            mask = face_rows.min(axis=1) >= len(rows) - 1 - last
        else:
            mask = face_rows.max(axis=1) <= last
        straight, rounded = indices[mask], indices[~mask]
        if min(mesh.area_faces[straight].sum(), mesh.area_faces[rounded].sum()) < minimum_area:
            continue
        cone = _fit_component(
            data, straight, tolerance, normal_tolerance_degrees, allowed_kinds=("cone",),
        )
        if cone is None or cone.max_error > tolerance * 0.1:
            continue
        # The circle in the axial/radial plane fixes the torus's center and
        # both radii, including when only its inner flank was tessellated.
        arc = meridian[last:]
        matrix = np.column_stack((2 * arc, np.ones(len(arc))))
        params, _, rank, _ = np.linalg.lstsq(matrix, np.sum(arc**2, axis=1), rcond=None)
        center_height, major_radius, constant = params
        radius_squared = constant + center_height**2 + major_radius**2
        if (rank != 3 or not 0 < radius_squared <= data.diagonal**2
                or not 0 < major_radius <= 2 * data.diagonal):
            continue
        torus = _validated_torus_fit(
            mesh.vertices[np.unique(mesh.faces[rounded])], mesh.triangles_center[rounded],
            mesh.face_normals[rounded], origin + center_height * axis, axis,
            major_radius, math.sqrt(radius_squared), tolerance, normal_tolerance_degrees,
        )
        if torus is not None and torus.max_error <= precision:
            return [(cone, straight), (torus, rounded)]
    return []


def _coaxial_profile_regions(
    data: MeshData, face_indices: np.ndarray, axis: np.ndarray,
    distance_tolerance: float, normal_tolerance_degrees: float, minimum_area: float,
) -> list[tuple[_AnalyticFit, np.ndarray]]:
    """Prefer an entire source cone before proposing meridian breakpoints."""
    indices = np.asarray(face_indices, dtype=np.int64)
    if len(indices) < 16 or float(np.sum(data.mesh.area_faces[indices])) < minimum_area:
        return []
    fit = _fit_component(
        data, indices, distance_tolerance, normal_tolerance_degrees,
        allowed_kinds=("cone",),
    )
    if fit is not None and fit.max_error <= distance_tolerance * 0.1:
        points = np.asarray(data.mesh.vertices[np.unique(data.mesh.faces[indices])], dtype=float)
        axial = np.sort(points @ np.asarray(fit.parameters["axis"], dtype=float))
        level_tolerance = max(distance_tolerance * 0.1, data.diagonal * 1e-7)
        if 1 + int(np.sum(np.diff(axial) > level_tolerance)) >= 3:
            return [(fit, indices)]
    return _piecewise_linear_axis_regions(
        data, indices, axis, distance_tolerance, normal_tolerance_degrees, minimum_area,
    )


def _coaxial_cylinder_axis(
    cylinders: list[CylindricalPatch], diagonal: float, distance_tolerance: float,
) -> np.ndarray | None:
    """Propose one source-supported axis before local fits fragment a profile."""
    ordered = sorted(cylinders, key=lambda patch: -patch.area)
    for number, first in enumerate(ordered):
        axis = _canonical_direction(first.axis)
        for second in ordered[number + 1:]:
            if first.patch_id == second.patch_id:
                continue
            other_axis = _canonical_direction(second.axis)
            if np.linalg.norm(np.cross(axis, other_axis)) * diagonal > distance_tolerance:
                continue
            delta = second.origin - first.origin
            if np.linalg.norm(delta - float(delta @ axis) * axis) > distance_tolerance:
                continue
            if np.intersect1d(first.face_indices, second.face_indices).size:
                continue
            return axis
    return None



def _constant_radius_revolution_cylinder(
    patch: SurfaceOfRevolutionPatch,
    mesh: object,
    distance_tolerance: float,
    index: int,
) -> CylindricalPatch | None:
    """Promote a straight constant-radius revolution profile to a cylinder."""

    profile = np.asarray(patch.profile_points, dtype=float)
    relative = profile - patch.origin
    axial = relative @ patch.axis
    radial = np.linalg.norm(relative - np.outer(axial, patch.axis), axis=1)
    radius = float(np.median(radial))
    if (
        len(profile) < 4
        or radius <= distance_tolerance
        or float(np.max(np.abs(radial - radius))) > distance_tolerance * 3
    ):
        return None
    points = np.asarray(mesh.vertices[patch.vertex_indices], dtype=float)
    point_relative = points - patch.origin
    point_axial = point_relative @ patch.axis
    point_radial = np.linalg.norm(
        point_relative - np.outer(point_axial, patch.axis),
        axis=1,
    )
    errors = np.abs(point_radial - radius)
    rms_error, max_error = _fit_statistics(errors)
    if max_error > distance_tolerance * 3:
        return None
    return CylindricalPatch(
        patch_id=f"cylinder-{index:03d}",
        face_indices=patch.face_indices,
        vertex_indices=patch.vertex_indices,
        origin=patch.origin,
        axis=patch.axis,
        radius=radius,
        start=float(np.min(point_axial)),
        end=float(np.max(point_axial)),
        area=patch.area,
        boundary_loops=patch.boundary_loops,
        rms_error=rms_error,
        max_error=max_error,
        normal_error_degrees=patch.normal_error_degrees,
    )


def _split_tangent_swept_surfaces(
    data: MeshData,
    freeform_patches: list[FreeformPatch],
    extrusion_patches: list[LinearExtrusionPatch],
    cylindrical_patches: list[CylindricalPatch],
    distance_tolerance: float,
    normal_tolerance_degrees: float,
    minimum_area: float,
) -> tuple[
    list[FreeformPatch],
    list[CylindricalPatch],
    list[SurfaceOfRevolutionPatch],
]:
    """Separate tangent coaxial cylinders and revolved profiles.

    STL connectivity erases CAD face boundaries when two faces are tangent.
    Circular swept patches elsewhere on the same body provide a reliable axis
    hypothesis. Constant-radius regions are extracted against that axis using
    node residuals, after which disconnected general profiles can each be fit
    as one surface of revolution.
    """

    mesh = data.mesh
    axis_candidates: list[tuple[np.ndarray, np.ndarray, float]] = []
    for patch in cylindrical_patches:
        axis_candidates.append((patch.axis, patch.origin, patch.radius))
    for patch in extrusion_patches:
        candidate = _circular_extrusion_axis(patch, distance_tolerance)
        if candidate is not None:
            axis_candidates.append(candidate)
    if not axis_candidates:
        return freeform_patches, [], []

    residuals: list[FreeformPatch] = []
    cylinders: list[CylindricalPatch] = []
    revolutions: list[SurfaceOfRevolutionPatch] = []
    for original in freeform_patches:
        remaining = np.asarray(original.face_indices, dtype=np.int64)
        for _ in range(16):
            best_split: (
                tuple[float, np.ndarray, np.ndarray, np.ndarray, float] | None
            ) = None
            face_centers = np.asarray(mesh.triangles_center[remaining], dtype=float)
            normals = np.asarray(mesh.face_normals[remaining], dtype=float)
            for raw_axis, origin, _ in axis_candidates:
                axis = _canonical_direction(raw_axis)
                relative = face_centers - origin
                axial = relative @ axis
                radial_vectors = relative - np.outer(axial, axis)
                radial_distances = np.linalg.norm(radial_vectors, axis=1)
                expected = radial_vectors / np.maximum(
                    radial_distances[:, None],
                    1e-15,
                )
                angles = np.degrees(
                    np.arccos(
                        np.clip(
                            np.abs(np.einsum("ij,ij->i", normals, expected)),
                            -1.0,
                            1.0,
                        )
                    )
                )
                seed_indices = np.flatnonzero(
                    angles < max(0.5, normal_tolerance_degrees * 0.1)
                )
                if len(seed_indices) < 8:
                    continue
                ordered = seed_indices[np.argsort(radial_distances[seed_indices])]
                ordered_radii = radial_distances[ordered]
                breaks = np.flatnonzero(
                    np.diff(ordered_radii) > distance_tolerance * 4
                ) + 1
                for cluster in np.split(ordered, breaks):
                    if len(cluster) < 8:
                        continue
                    seed_faces = remaining[cluster]
                    seed_vertices = np.unique(mesh.faces[seed_faces])
                    seed_points = np.asarray(mesh.vertices[seed_vertices], dtype=float)
                    seed_relative = seed_points - origin
                    seed_axial = seed_relative @ axis
                    seed_radial = seed_relative - np.outer(seed_axial, axis)
                    radius = float(np.median(np.linalg.norm(seed_radial, axis=1)))

                    face_points = np.asarray(
                        mesh.vertices[mesh.faces[remaining]],
                        dtype=float,
                    )
                    face_relative = face_points - origin
                    face_axial = np.einsum("fvi,i->fv", face_relative, axis)
                    face_radial = face_relative - face_axial[:, :, None] * axis
                    vertex_errors = np.max(
                        np.abs(np.linalg.norm(face_radial, axis=2) - radius),
                        axis=1,
                    )
                    inlier_faces = remaining[
                        (vertex_errors <= distance_tolerance * 1.5)
                        & (angles <= normal_tolerance_degrees)
                    ]
                    available = np.zeros(len(mesh.faces), dtype=bool)
                    available[inlier_faces] = True
                    for component in _smooth_components(mesh, available, 30.0):
                        if len(component) < 8:
                            continue
                        area = float(np.sum(mesh.area_faces[component]))
                        if area < minimum_area:
                            continue
                        if best_split is None or area > best_split[0]:
                            best_split = (area, component, axis, origin, radius)
            if best_split is None:
                break
            _, cylinder_faces, axis, origin, radius = best_split
            cylinder_set = set(int(value) for value in cylinder_faces)
            remaining = np.asarray(
                [value for value in remaining if int(value) not in cylinder_set],
                dtype=np.int64,
            )
            cylinder_vertices = np.unique(mesh.faces[cylinder_faces])
            cylinder_points = np.asarray(mesh.vertices[cylinder_vertices], dtype=float)
            relative = cylinder_points - origin
            axial = relative @ axis
            radial = relative - np.outer(axial, axis)
            fitted_radius = float(np.median(np.linalg.norm(radial, axis=1)))
            errors = np.abs(np.linalg.norm(radial, axis=1) - fitted_radius)
            centers = np.asarray(mesh.triangles_center[cylinder_faces], dtype=float)
            measured = np.asarray(mesh.face_normals[cylinder_faces], dtype=float)
            center_relative = centers - origin
            center_axial = center_relative @ axis
            expected = center_relative - np.outer(center_axial, axis)
            expected /= np.maximum(np.linalg.norm(expected, axis=1)[:, None], 1e-15)
            cylinders.append(
                CylindricalPatch(
                    patch_id=f"cylinder-{len(cylindrical_patches) + len(cylinders) + 1:03d}",
                    face_indices=cylinder_faces,
                    vertex_indices=cylinder_vertices,
                    origin=np.asarray(origin, dtype=float),
                    axis=axis,
                    radius=fitted_radius,
                    start=float(np.min(axial)),
                    end=float(np.max(axial)),
                    area=float(np.sum(mesh.area_faces[cylinder_faces])),
                    boundary_loops=_boundary_loops(mesh, cylinder_faces),
                    rms_error=float(np.sqrt(np.mean(errors**2))),
                    max_error=float(np.max(errors)),
                    normal_error_degrees=_normal_error_degrees(measured, expected),
                )
            )
            if len(remaining) < 8:
                break

        available = np.zeros(len(mesh.faces), dtype=bool)
        available[remaining] = True
        components = _smooth_components(mesh, available, 30.0)
        for component in components:
            component_area = float(np.sum(mesh.area_faces[component]))
            extrusion = (
                _fit_linear_extrusion_patch(
                    mesh,
                    component,
                    distance_tolerance,
                    normal_tolerance_degrees,
                    len(extrusion_patches) + 1,
                )
                if component_area >= minimum_area
                else None
            )
            if extrusion is not None:
                extrusion_patches.append(extrusion)
                continue
            revolution = _fit_surface_of_revolution_patch(
                mesh,
                component,
                distance_tolerance,
                normal_tolerance_degrees,
                len(revolutions) + 1,
            )
            if revolution is not None:
                cylinder = _constant_radius_revolution_cylinder(
                    revolution,
                    mesh,
                    distance_tolerance,
                    len(cylindrical_patches) + len(cylinders) + 1,
                )
                if cylinder is not None:
                    cylinders.append(cylinder)
                else:
                    revolutions.append(revolution)
            else:
                # Keep a smooth tangent chain intact here.  Normal-span charts
                # turn one swept surface into many artificial fragments before
                # the robust analytic peelers have a chance to recover its full
                # support (a torus necessarily spans every normal direction).
                for chart in [component]:
                    residuals.append(
                        FreeformPatch(
                            patch_id="",
                            face_indices=chart,
                            vertex_indices=np.unique(mesh.faces[chart]),
                            area=float(np.sum(mesh.area_faces[chart])),
                            boundary_loops=_boundary_loops(mesh, chart),
                        )
                    )

    for index, patch in enumerate(residuals, start=1):
        patch.patch_id = f"freeform-{index:03d}"
    return residuals, cylinders, revolutions


def _normal_error_degrees(
    measured: np.ndarray,
    expected: np.ndarray,
) -> float:
    valid = np.all(np.isfinite(expected), axis=1)
    if not np.any(valid):
        return math.inf
    alignment = np.abs(
        np.einsum("ij,ij->i", measured[valid], expected[valid])
    )
    angles = np.degrees(np.arccos(np.clip(alignment, -1.0, 1.0)))
    return float(np.percentile(angles, 95))


def _fit_statistics(errors: np.ndarray) -> tuple[float, float]:
    errors = np.abs(np.asarray(errors, dtype=float))
    return float(np.sqrt(np.mean(errors**2))), float(np.max(errors))


def _fit_score(
    rms_error: float,
    max_error: float,
    normal_error: float,
    distance_tolerance: float,
    normal_tolerance_degrees: float,
    complexity_penalty: float,
) -> float:
    return float(
        rms_error / distance_tolerance
        + 0.15 * max_error / distance_tolerance
        + 0.35 * normal_error / normal_tolerance_degrees
        + complexity_penalty
    )


def _fit_cylinder(
    points: np.ndarray,
    face_centers: np.ndarray,
    normals: np.ndarray,
    distance_tolerance: float,
    normal_tolerance_degrees: float,
    triangles: np.ndarray,
    *, allow_transition_slivers: bool = False,
) -> _AnalyticFit | None:
    _, singular_values, vectors = np.linalg.svd(normals, full_matrices=False)
    if (
        singular_values[0] <= 1e-12
        or singular_values[1] / singular_values[0] < 0.08
        or singular_values[2] / max(singular_values[1], 1e-12) > 0.08
    ):
        return None
    axis = _canonical_direction(vectors[-1])
    first, second = _plane_basis(axis)
    first_coordinates = points @ first
    second_coordinates = points @ second
    matrix = np.column_stack(
        (2 * first_coordinates, 2 * second_coordinates, np.ones(len(points)))
    )
    target = first_coordinates**2 + second_coordinates**2
    center_first, center_second, constant = np.linalg.lstsq(
        matrix,
        target,
        rcond=None,
    )[0]
    radius_squared = constant + center_first**2 + center_second**2
    if radius_squared <= distance_tolerance**2:
        return None
    radius = math.sqrt(float(radius_squared))
    radial_distances = np.hypot(
        first_coordinates - center_first,
        second_coordinates - center_second,
    )
    errors = radial_distances - radius
    rms_error, max_error = _fit_statistics(errors)

    center_perpendicular = center_first * first + center_second * second
    axial = points @ axis
    start, end = float(np.min(axial)), float(np.max(axial))
    if end - start <= distance_tolerance * 2:
        return None
    radial_vectors = (
        face_centers
        - np.outer(face_centers @ axis, axis)
        - center_perpendicular
    )
    radial_lengths = np.linalg.norm(radial_vectors, axis=1)
    expected = radial_vectors / np.maximum(radial_lengths[:, None], 1e-15)
    normal_error = _normal_error_degrees(normals, expected)
    if (
        rms_error > distance_tolerance
        or max_error > distance_tolerance * 3
        or float(np.max(np.abs(radial_lengths - radius))) > max(distance_tolerance * 10, 0.12)
        or normal_error > normal_tolerance_degrees
        or not _cylinder_normals_follow_chords(
            triangles, normals, axis, center_perpendicular,
            allow_transition_slivers=allow_transition_slivers,
        )
    ):
        return None
    origin = center_perpendicular + axis * start
    return _AnalyticFit(
        kind="cylinder",
        parameters={
            "origin": origin,
            "axis": axis,
            "radius": radius,
            "start": start,
            "end": end,
        },
        rms_error=rms_error,
        max_error=max_error,
        normal_error_degrees=normal_error,
        score=_fit_score(
            rms_error,
            max_error,
            normal_error,
            distance_tolerance,
            normal_tolerance_degrees,
            0.02,
        ),
    )


def _fit_sphere(
    points: np.ndarray,
    face_centers: np.ndarray,
    normals: np.ndarray,
    distance_tolerance: float,
    normal_tolerance_degrees: float,
) -> _AnalyticFit | None:
    centered_normals = normals - np.mean(normals, axis=0)
    singular_values = np.linalg.svd(centered_normals, compute_uv=False)
    if (
        singular_values[0] <= 1e-12
        or singular_values[1] / singular_values[0] < 0.08
        or singular_values[2] / max(singular_values[1], 1e-12) < 0.025
    ):
        return None
    matrix = np.column_stack((2 * points, np.ones(len(points))))
    target = np.einsum("ij,ij->i", points, points)
    solution = np.linalg.lstsq(matrix, target, rcond=None)[0]
    center = solution[:3]
    radius_squared = float(solution[3] + center @ center)
    if radius_squared <= distance_tolerance**2:
        return None
    radius = math.sqrt(radius_squared)
    distances = np.linalg.norm(points - center, axis=1)
    rms_error, max_error = _fit_statistics(distances - radius)
    radial = face_centers - center
    expected = radial / np.maximum(np.linalg.norm(radial, axis=1)[:, None], 1e-15)
    normal_error = _normal_error_degrees(normals, expected)
    if (
        rms_error > distance_tolerance
        or max_error > distance_tolerance * 3
        or normal_error > normal_tolerance_degrees
    ):
        return None
    return _AnalyticFit(
        kind="sphere",
        parameters={"center": center, "radius": radius},
        rms_error=rms_error,
        max_error=max_error,
        normal_error_degrees=normal_error,
        score=_fit_score(
            rms_error,
            max_error,
            normal_error,
            distance_tolerance,
            normal_tolerance_degrees,
            0.03,
        ),
    )


def _fit_partial_cone(
    points: np.ndarray,
    face_centers: np.ndarray,
    normals: np.ndarray,
    axis: np.ndarray,
    distance_tolerance: float,
    normal_tolerance_degrees: float,
    diagonal: float,
) -> _AnalyticFit | None:
    """Fit a narrow cone sector without letting it collapse to a cylinder.

    On a conical face, every surface normal has the same axial component:
    ``abs(dot(normal, axis)) == sin(semi_angle)``.  A narrow angular sector
    makes the normal covariance ill-conditioned, so an unconstrained point fit
    can move the apex far away and converge to a near-cylinder.  Deriving the
    angle from the normal field removes that ambiguity; the final all-node and
    normal checks remain the acceptance gate.
    """

    initial_axial_normal = abs(float(np.mean(normals @ axis)))
    maximum_axial_normal = math.sin(math.radians(87.0))
    if not 0.01 <= initial_axial_normal < maximum_axial_normal:
        return None
    initial_tangent = initial_axial_normal / math.sqrt(
        max(1.0 - initial_axial_normal**2, 1e-15)
    )
    first, second = _plane_basis(axis)
    u = points @ first
    v = points @ second
    z = points @ axis
    center_u, center_v = float(np.mean(u)), float(np.mean(v))
    radii = np.hypot(u - center_u, v - center_v)
    slope, intercept = np.polyfit(z, radii, 1)
    initial_apex_z = float(
        -intercept / slope
        if abs(float(slope)) >= 1e-3
        else np.mean(z) - np.mean(radii) / initial_tangent
    )
    sample_indices = np.linspace(
        0,
        len(points) - 1,
        min(len(points), 2000),
        dtype=int,
    )
    sample_u = u[sample_indices]
    sample_v = v[sample_indices]
    sample_z = z[sample_indices]
    sample_points = points[sample_indices]
    margin = max(diagonal, distance_tolerance * 20)

    def fit_with_bounds(
        radial_scale: float,
        axial_scale: float,
    ) -> _AnalyticFit | None:
        def fixed_axis_residual(parameters: np.ndarray) -> np.ndarray:
            candidate_u, candidate_v, apex_z = parameters
            radial = np.hypot(sample_u - candidate_u, sample_v - candidate_v)
            return radial - np.abs(sample_z - apex_z) * initial_tangent

        lower = np.asarray(
            [
                float(np.min(u) - radial_scale * margin),
                float(np.min(v) - radial_scale * margin),
                float(np.min(z) - axial_scale * margin),
            ]
        )
        upper = np.asarray(
            [
                float(np.max(u) + radial_scale * margin),
                float(np.max(v) + radial_scale * margin),
                float(np.max(z) + axial_scale * margin),
            ]
        )
        seeded = least_squares(
            fixed_axis_residual,
            np.clip(
                np.asarray([center_u, center_v, initial_apex_z]),
                lower + 1e-12,
                upper - 1e-12,
            ),
            bounds=(lower, upper),
            loss="soft_l1",
            f_scale=distance_tolerance,
            max_nfev=180,
        )
        if not seeded.success:
            return None
        fitted_u, fitted_v, fitted_apex_z = seeded.x
        seeded_apex = fitted_u * first + fitted_v * second + fitted_apex_z * axis
        world_margin = 5 * margin
        world_lower = np.r_[
            np.min(points, axis=0) - world_margin,
            [-1.0, -1.0, -1.0],
        ]
        world_upper = np.r_[
            np.max(points, axis=0) + world_margin,
            [1.0, 1.0, 1.0],
        ]

        def joint_residual(parameters: np.ndarray) -> np.ndarray:
            candidate_apex = parameters[:3]
            raw_axis = parameters[3:6]
            axis_length = max(float(np.linalg.norm(raw_axis)), 1e-15)
            candidate_axis = raw_axis / axis_length
            candidate_axial_normal = min(
                abs(float(np.mean(normals @ candidate_axis))),
                maximum_axial_normal,
            )
            candidate_tangent = candidate_axial_normal / math.sqrt(
                max(1.0 - candidate_axial_normal**2, 1e-15)
            )
            relative = sample_points - candidate_apex
            axial = relative @ candidate_axis
            radial = relative - np.outer(axial, candidate_axis)
            surface_error = (
                np.linalg.norm(radial, axis=1)
                - np.abs(axial) * candidate_tangent
            )
            axial_variation = normals @ candidate_axis
            axial_variation -= np.mean(axial_variation)
            return np.r_[
                surface_error,
                axial_variation * distance_tolerance * 2.0,
                (axis_length - 1.0) * distance_tolerance,
            ]

        joint = least_squares(
            joint_residual,
            np.clip(
                np.r_[seeded_apex, axis],
                world_lower + 1e-12,
                world_upper - 1e-12,
            ),
            bounds=(world_lower, world_upper),
            loss="soft_l1",
            f_scale=distance_tolerance,
            max_nfev=300,
        )
        if not joint.success:
            return None
        apex = np.asarray(joint.x[:3], dtype=float)
        fitted_axis = _canonical_direction(joint.x[3:6])
        axial_normal = min(
            abs(float(np.mean(normals @ fitted_axis))),
            maximum_axial_normal,
        )
        tangent = axial_normal / math.sqrt(
            max(1.0 - axial_normal**2, 1e-15)
        )
        semi_angle = math.atan(tangent)
        if not math.radians(0.5) <= semi_angle <= math.radians(87.0):
            return None
        relative = points - apex
        axial = relative @ fitted_axis
        radial = relative - np.outer(axial, fitted_axis)
        errors = np.linalg.norm(radial, axis=1) - np.abs(axial) * tangent
        rms_error, max_error = _fit_statistics(errors)
        center_relative = face_centers - apex
        center_axial = center_relative @ fitted_axis
        center_radial = center_relative - np.outer(center_axial, fitted_axis)
        radial_unit = center_radial / np.maximum(
            np.linalg.norm(center_radial, axis=1)[:, None],
            1e-15,
        )
        side = np.sign(center_axial)
        expected = radial_unit - side[:, None] * tangent * fitted_axis
        expected /= np.maximum(
            np.linalg.norm(expected, axis=1)[:, None],
            1e-15,
        )
        normal_error = _normal_error_degrees(normals, expected)
        if (
            rms_error > distance_tolerance
            or max_error > distance_tolerance * 3
            or normal_error > normal_tolerance_degrees
        ):
            return None
        return _AnalyticFit(
            kind="cone",
            parameters={
                "apex": apex,
                "axis": fitted_axis,
                "semi_angle": semi_angle,
                "start": float(np.min(axial)),
                "end": float(np.max(axial)),
            },
            rms_error=rms_error,
            max_error=max_error,
            normal_error_degrees=normal_error,
            score=_fit_score(
                rms_error,
                max_error,
                normal_error,
                distance_tolerance,
                normal_tolerance_degrees,
                0.04,
            ),
        )

    return fit_with_bounds(1.0, 5.0) or fit_with_bounds(5.0, 20.0)


def _fit_cone(
    points: np.ndarray,
    face_centers: np.ndarray,
    normals: np.ndarray,
    distance_tolerance: float,
    normal_tolerance_degrees: float,
    diagonal: float,
) -> _AnalyticFit | None:
    centered_normals = normals - np.mean(normals, axis=0)
    _, singular_values, vectors = np.linalg.svd(
        centered_normals,
        full_matrices=False,
    )
    if (
        singular_values[0] <= 1e-12
        or singular_values[1] / singular_values[0] < 0.04
    ):
        return None
    axis = _canonical_direction(vectors[-1])
    if singular_values[2] / max(singular_values[1], 1e-12) > 0.30:
        return _fit_partial_cone(
            points,
            face_centers,
            normals,
            axis,
            distance_tolerance,
            normal_tolerance_degrees,
            diagonal,
        )
    axial_normals = normals @ axis
    if abs(float(np.mean(axial_normals))) < 0.01:
        return None
    first, second = _plane_basis(axis)
    u = points @ first
    v = points @ second
    z = points @ axis
    center_u, center_v = float(np.mean(u)), float(np.mean(v))
    radii = np.hypot(u - center_u, v - center_v)
    slope, intercept = np.polyfit(z, radii, 1)
    if abs(float(slope)) < 0.005:
        return None
    initial_tangent = float(np.clip(abs(slope), 0.005, 20.0))
    initial_apex_z = float(-intercept / slope)

    sample_indices = np.linspace(
        0,
        len(points) - 1,
        min(len(points), 2000),
        dtype=int,
    )
    sample_u, sample_v, sample_z = u[sample_indices], v[sample_indices], z[sample_indices]

    def residual(parameters: np.ndarray) -> np.ndarray:
        candidate_u, candidate_v, apex_z, log_tangent = parameters
        tangent = math.exp(float(log_tangent))
        radial = np.hypot(sample_u - candidate_u, sample_v - candidate_v)
        return radial - np.abs(sample_z - apex_z) * tangent

    margin = max(diagonal, distance_tolerance * 20)
    # A shallow cone can have its apex far outside the sampled band. Include
    # the estimated apex in the search interval so a valid initial estimate
    # cannot abort recognition of the entire mesh. The fit checks below still
    # require the original node and normal tolerances.
    lower_apex = min(float(np.min(z) - 5 * margin), initial_apex_z - margin)
    upper_apex = max(float(np.max(z) + 5 * margin), initial_apex_z + margin)
    result = least_squares(
        residual,
        np.asarray(
            [center_u, center_v, initial_apex_z, math.log(initial_tangent)]
        ),
        bounds=(
            np.asarray(
                [
                    float(np.min(u) - margin),
                    float(np.min(v) - margin),
                    lower_apex,
                    math.log(0.005),
                ]
            ),
            np.asarray(
                [
                    float(np.max(u) + margin),
                    float(np.max(v) + margin),
                    upper_apex,
                    math.log(20.0),
                ]
            ),
        ),
        loss="soft_l1",
        f_scale=distance_tolerance,
        max_nfev=160,
    )
    if not result.success:
        return None
    fitted_u, fitted_v, apex_z, log_tangent = result.x
    tangent = math.exp(float(log_tangent))
    semi_angle = math.atan(tangent)
    if not math.radians(0.5) <= semi_angle <= math.radians(87.0):
        return None
    radial = np.hypot(u - fitted_u, v - fitted_v)
    errors = radial - np.abs(z - apex_z) * tangent
    rms_error, max_error = _fit_statistics(errors)

    center_line = fitted_u * first + fitted_v * second
    center_radial = (
        face_centers
        - np.outer(face_centers @ axis, axis)
        - center_line
    )
    radial_lengths = np.linalg.norm(center_radial, axis=1)
    radial_unit = center_radial / np.maximum(radial_lengths[:, None], 1e-15)
    side = np.sign(face_centers @ axis - apex_z)
    expected = radial_unit - side[:, None] * tangent * axis
    expected /= np.maximum(np.linalg.norm(expected, axis=1)[:, None], 1e-15)
    normal_error = _normal_error_degrees(normals, expected)
    if (
        rms_error > distance_tolerance
        or max_error > distance_tolerance * 3
        or normal_error > normal_tolerance_degrees
    ):
        return None
    apex = center_line + axis * apex_z
    axial = (points - apex) @ axis
    return _AnalyticFit(
        kind="cone",
        parameters={
            "apex": apex,
            "axis": axis,
            "semi_angle": semi_angle,
            "start": float(np.min(axial)),
            "end": float(np.max(axial)),
        },
        rms_error=rms_error,
        max_error=max_error,
        normal_error_degrees=normal_error,
        score=_fit_score(
            rms_error,
            max_error,
            normal_error,
            distance_tolerance,
            normal_tolerance_degrees,
            0.04,
        ),
    )


def _torus_errors(
    points: np.ndarray,
    center: np.ndarray,
    axis: np.ndarray,
    major_radius: float,
    minor_radius: float,
) -> np.ndarray:
    relative = points - center
    axial = relative @ axis
    planar = relative - np.outer(axial, axis)
    radial = np.linalg.norm(planar, axis=1)
    return np.hypot(radial - major_radius, axial) - minor_radius


def _torus_jacobian(
    parameters: np.ndarray, points: np.ndarray, distance_tolerance: float
) -> np.ndarray:
    relative = points - parameters[:3]
    raw_axis = parameters[3:6]
    length = float(np.linalg.norm(raw_axis))
    scale = max(length, 1e-15)
    axis = raw_axis / scale
    major, minor = np.exp(parameters[6:8])
    axial = relative @ axis
    planar = relative - np.outer(axial, axis)
    radial = np.linalg.norm(planar, axis=1)
    tube = np.hypot(radial - major, axial)
    # Use zero subgradients at the axis and the tube centerline.
    radial_unit = planar / np.where(radial > 0, radial, 1.0)[:, None]
    denominator = np.where(tube > 0, tube, 1.0)
    dr = (radial - major) / denominator
    dz = axial / denominator
    planar_gradient = dr[:, None] * radial_unit
    axial_gradient = dz - planar_gradient @ axis
    jac = np.zeros((len(points) + 1, 8))
    jac[:-1, :3] = -planar_gradient - np.outer(axial_gradient, axis)
    axis_gradient = axial_gradient[:, None] * relative - axial[:, None] * planar_gradient
    if length > 1e-15:
        axis_gradient -= np.outer(axis_gradient @ axis, axis)
        jac[-1, 3:6] = axis * distance_tolerance
    jac[:-1, 3:6] = axis_gradient / scale
    jac[:-1, 6] = -major * dr
    jac[:-1, 7] = -minor
    return jac


def _fit_torus(
    points: np.ndarray,
    face_centers: np.ndarray,
    normals: np.ndarray,
    distance_tolerance: float,
    normal_tolerance_degrees: float,
    diagonal: float,
    max_nfev: int = 180,
) -> _AnalyticFit | None:
    centered_normals = normals - np.mean(normals, axis=0)
    normal_singular_values = np.linalg.svd(centered_normals, compute_uv=False)
    if (
        normal_singular_values[1] <= 1e-12
        or normal_singular_values[2] / normal_singular_values[1] < 0.025
    ):
        return None
    center_guess = np.mean(points, axis=0)
    _, _, point_directions = np.linalg.svd(
        points - center_guess,
        full_matrices=False,
    )
    sample_indices = np.linspace(
        0,
        len(points) - 1,
        min(len(points), 1200),
        dtype=int,
    )
    sample_points = points[sample_indices]
    lower_center = np.min(points, axis=0) - diagonal
    upper_center = np.max(points, axis=0) + diagonal
    best: tuple[float, np.ndarray, np.ndarray, float, float] | None = None
    for initial_axis in point_directions:
        initial_axis = _canonical_direction(initial_axis)
        relative = points - center_guess
        axial = relative @ initial_axis
        planar = relative - np.outer(axial, initial_axis)
        radial = np.linalg.norm(planar, axis=1)
        initial_major = float(np.median(radial))
        initial_minor = float(
            np.median(np.hypot(radial - initial_major, axial))
        )
        if initial_major <= distance_tolerance or initial_minor <= distance_tolerance:
            continue

        def residual(parameters: np.ndarray) -> np.ndarray:
            center = parameters[:3]
            raw_axis = parameters[3:6]
            axis_length = max(float(np.linalg.norm(raw_axis)), 1e-15)
            axis = raw_axis / axis_length
            major_radius = math.exp(float(parameters[6]))
            minor_radius = math.exp(float(parameters[7]))
            surface_errors = _torus_errors(
                sample_points,
                center,
                axis,
                major_radius,
                minor_radius,
            )
            return np.r_[surface_errors, (axis_length - 1.0) * distance_tolerance]

        result = least_squares(
            residual,
            np.r_[
                center_guess,
                initial_axis,
                math.log(initial_major),
                math.log(initial_minor),
            ],
            bounds=(
                np.r_[
                    lower_center,
                    [-1.0, -1.0, -1.0],
                    math.log(max(distance_tolerance, diagonal * 1e-5)),
                    math.log(max(distance_tolerance, diagonal * 1e-5)),
                ],
                np.r_[
                    upper_center,
                    [1.0, 1.0, 1.0],
                    math.log(diagonal * 2.0),
                    math.log(diagonal),
                ],
            ),
            jac=lambda x: _torus_jacobian(x, sample_points, distance_tolerance),
            loss="soft_l1",
            f_scale=distance_tolerance,
            max_nfev=max_nfev,
        )
        if not result.success:
            continue
        center = result.x[:3]
        axis = _canonical_direction(result.x[3:6])
        major_radius = math.exp(float(result.x[6]))
        minor_radius = math.exp(float(result.x[7]))
        errors = _torus_errors(
            points,
            center,
            axis,
            major_radius,
            minor_radius,
        )
        rms_error, _ = _fit_statistics(errors)
        if best is None or rms_error < best[0]:
            best = (rms_error, center, axis, major_radius, minor_radius)
    if best is None:
        return None
    _, center, axis, major_radius, minor_radius = best
    return _validated_torus_fit(
        points, face_centers, normals, center, axis, major_radius, minor_radius,
        distance_tolerance, normal_tolerance_degrees,
    )


def _validated_torus_fit(
    points: np.ndarray, face_centers: np.ndarray, normals: np.ndarray,
    center: np.ndarray, axis: np.ndarray, major_radius: float, minor_radius: float,
    distance_tolerance: float, normal_tolerance_degrees: float,
) -> _AnalyticFit | None:
    if major_radius <= distance_tolerance or minor_radius <= distance_tolerance:
        return None
    errors = _torus_errors(
        points,
        center,
        axis,
        major_radius,
        minor_radius,
    )
    rms_error, max_error = _fit_statistics(errors)
    relative = face_centers - center
    axial = relative @ axis
    planar = relative - np.outer(axial, axis)
    planar_length = np.linalg.norm(planar, axis=1)
    ring_points = center + (
        major_radius * planar / np.maximum(planar_length[:, None], 1e-15)
    )
    expected = face_centers - ring_points
    expected /= np.maximum(np.linalg.norm(expected, axis=1)[:, None], 1e-15)
    normal_error = _normal_error_degrees(normals, expected)
    if (
        rms_error > distance_tolerance
        or max_error > distance_tolerance * 3
        or normal_error > normal_tolerance_degrees
    ):
        return None
    return _AnalyticFit(
        kind="torus",
        parameters={
            "center": center,
            "axis": axis,
            "major_radius": major_radius,
            "minor_radius": minor_radius,
        },
        rms_error=rms_error,
        max_error=max_error,
        normal_error_degrees=normal_error,
        score=_fit_score(
            rms_error,
            max_error,
            normal_error,
            distance_tolerance,
            normal_tolerance_degrees,
            0.08,
        ),
    )


def _smooth_components(
    mesh: object,
    available: np.ndarray,
    smooth_angle_degrees: float,
) -> list[np.ndarray]:
    """Connected groups of available faces joined across smooth edges.

    Groups are ordered by their lowest face index and list their faces in
    ascending order. Only rows between two available faces are examined, so
    the cost follows the selection rather than the whole mesh; callers ask for
    many small selections of dense models.
    """

    adjacency = np.asarray(mesh.face_adjacency, dtype=np.int64)
    if len(adjacency) == 0:
        return [np.flatnonzero(available)] if np.any(available) else []
    selected = np.flatnonzero(available)
    if len(selected) == 0:
        return []
    candidates = adjacency[available[adjacency[:, 0]] & available[adjacency[:, 1]]]
    normals = np.asarray(mesh.face_normals, dtype=float)
    normal_alignment = np.einsum(
        "ij,ij->i",
        normals[candidates[:, 0]],
        normals[candidates[:, 1]],
    )
    edges = candidates[normal_alignment >= math.cos(math.radians(smooth_angle_degrees))]
    # Number the selected faces in ascending order. Connected-component labels
    # then increase with each group's lowest face index, as on the full graph.
    local = np.searchsorted(selected, edges) if len(edges) else np.empty((0, 2), np.int64)
    rows = np.concatenate((local[:, 0], local[:, 1]))
    columns = np.concatenate((local[:, 1], local[:, 0]))
    graph = coo_matrix(
        (np.ones(len(rows), dtype=np.uint8), (rows, columns)),
        shape=(len(selected), len(selected)),
    )
    _, labels = connected_components(graph, directed=False)
    order = np.argsort(labels, kind="stable")
    ordered = selected[order]
    ordered_labels = labels[order]
    return [
        np.asarray(component, dtype=np.int64)
        for component in np.split(
            ordered,
            np.flatnonzero(np.diff(ordered_labels) != 0) + 1,
        )
        if len(component) > 0
    ]


def _freeform_charts(
    mesh: object,
    face_indices: np.ndarray,
    smooth_angle_degrees: float,
    normal_span_degrees: float = 30.0,
    force: bool = False,
) -> list[np.ndarray]:
    """Split a residual at creases into node-fit-friendly surface charts.

    A smooth closed surface is deliberately retained as one region. Splitting is
    only activated when the component contains a sharp internal adjacency, which
    means one smooth graph path has looped around and joined distinct surface
    sheets. Each resulting chart is connected, contains no accepted crease edge,
    and has a bounded normal span suitable for one B-spline parameterization.
    """

    selected = set(int(index) for index in face_indices)
    adjacency: dict[int, list[int]] = {index: [] for index in selected}
    normals = np.asarray(mesh.face_normals, dtype=float)
    local_limit = math.cos(math.radians(smooth_angle_degrees))
    has_internal_crease = False
    face_adjacency = np.asarray(mesh.face_adjacency, dtype=np.int64)
    chart_membership = np.zeros(len(mesh.faces), dtype=bool)
    chart_membership[face_indices] = True
    internal_adjacency = face_adjacency[
        chart_membership[face_adjacency[:, 0]] & chart_membership[face_adjacency[:, 1]]
    ]
    for raw_first, raw_second in internal_adjacency:
        first, second = int(raw_first), int(raw_second)
        if first not in selected or second not in selected:
            continue
        adjacency[first].append(second)
        adjacency[second].append(first)
        if float(normals[first] @ normals[second]) < local_limit:
            has_internal_crease = True
    if not has_internal_crease and not force:
        return [np.asarray(face_indices, dtype=np.int64)]

    areas = np.asarray(mesh.area_faces, dtype=float)
    span_limit = math.cos(math.radians(normal_span_degrees))
    remaining = set(selected)
    charts: list[np.ndarray] = []
    while remaining:
        seed = max(remaining, key=lambda index: float(areas[index]))
        seed_normal = normals[seed]
        queue = [seed]
        chart = {seed}
        remaining.remove(seed)
        while queue:
            current = queue.pop()
            for candidate in adjacency[current]:
                if candidate not in remaining:
                    continue
                if float(normals[candidate] @ seed_normal) < span_limit:
                    continue
                chart_neighbors = [
                    neighbor
                    for neighbor in adjacency[candidate]
                    if neighbor in chart
                ]
                if any(
                    float(normals[candidate] @ normals[neighbor]) < local_limit
                    for neighbor in chart_neighbors
                ):
                    continue
                remaining.remove(candidate)
                chart.add(candidate)
                queue.append(candidate)
        charts.append(np.asarray(sorted(chart), dtype=np.int64))
    return charts


def _bounded_connected_charts(
    mesh: object,
    face_indices: np.ndarray,
    maximum_faces: int = 400,
) -> list[np.ndarray]:
    """Partition an oversized residual into compact connected fitting charts."""

    if len(face_indices) <= maximum_faces:
        return [np.asarray(face_indices, dtype=np.int64)]
    remaining = set(int(index) for index in face_indices)
    adjacency: dict[int, list[int]] = {index: [] for index in remaining}
    for first, second in _adjacency_rows_within(mesh, remaining).tolist():
        adjacency[first].append(second)
        adjacency[second].append(first)
    charts: list[np.ndarray] = []
    while remaining:
        seed = next(iter(remaining))
        remaining.remove(seed)
        queue = [seed]
        cursor = 0
        chart = [seed]
        while cursor < len(queue) and len(chart) < maximum_faces:
            current = queue[cursor]
            cursor += 1
            for candidate in adjacency[current]:
                if candidate not in remaining:
                    continue
                remaining.remove(candidate)
                chart.append(candidate)
                queue.append(candidate)
                if len(chart) >= maximum_faces:
                    break
        charts.append(np.asarray(sorted(chart), dtype=np.int64))
    return charts


def _coplanar_components(
    mesh: object,
    distance_tolerance: float,
) -> list[np.ndarray]:
    """Grow planes against one seed equation so curvature cannot creep in."""

    adjacency = np.asarray(mesh.face_adjacency, dtype=np.int64)
    if len(adjacency) == 0:
        return [np.arange(len(mesh.faces), dtype=np.int64)]
    normals = np.asarray(mesh.face_normals, dtype=float)
    centers = np.asarray(mesh.triangles_center, dtype=float)
    areas = np.asarray(mesh.area_faces, dtype=float)
    neighbors: list[list[int]] = [[] for _ in range(len(mesh.faces))]
    for raw_first, raw_second in adjacency:
        first, second = int(raw_first), int(raw_second)
        neighbors[first].append(second)
        neighbors[second].append(first)
    remaining = np.ones(len(mesh.faces), dtype=bool)
    seed_order = np.argsort(-areas, kind="stable")
    plane_distance_tolerance = max(distance_tolerance * 0.1, 1e-8)
    normal_limit = math.cos(math.radians(0.25))
    components: list[np.ndarray] = []
    for seed in seed_order:
        seed = int(seed)
        if not remaining[seed]:
            continue
        seed_normal = normals[seed]
        seed_origin = centers[seed]
        remaining[seed] = False
        queue = [seed]
        cursor = 0
        component = [seed]
        while cursor < len(queue):
            current = queue[cursor]
            cursor += 1
            for candidate in neighbors[current]:
                if not remaining[candidate]:
                    continue
                if float(normals[candidate] @ seed_normal) < normal_limit:
                    continue
                candidate_points = np.asarray(
                    mesh.vertices[mesh.faces[candidate]],
                    dtype=float,
                )
                if float(
                    np.max(np.abs((candidate_points - seed_origin) @ seed_normal))
                ) > plane_distance_tolerance:
                    continue
                remaining[candidate] = False
                component.append(candidate)
                queue.append(candidate)
        components.append(np.asarray(component, dtype=np.int64))
    return components


def _locally_coplanar_components(
    mesh: object,
    distance_tolerance: float,
) -> list[np.ndarray]:
    """Group locally coplanar facets before whole-node surface competition."""

    adjacency = np.asarray(mesh.face_adjacency, dtype=np.int64)
    if len(adjacency) == 0:
        return [np.arange(len(mesh.faces), dtype=np.int64)]
    normals = np.asarray(mesh.face_normals, dtype=float)
    centers = np.asarray(mesh.triangles_center, dtype=float)
    alignment = np.einsum(
        "ij,ij->i",
        normals[adjacency[:, 0]],
        normals[adjacency[:, 1]],
    )
    candidates = adjacency[alignment >= math.cos(math.radians(1.0))]
    accepted: list[tuple[int, int]] = []
    for raw_first, raw_second in candidates:
        first, second = int(raw_first), int(raw_second)
        first_error = abs(float((centers[second] - centers[first]) @ normals[first]))
        second_error = abs(float((centers[first] - centers[second]) @ normals[second]))
        if max(first_error, second_error) <= distance_tolerance:
            accepted.append((first, second))
    if accepted:
        edges = np.asarray(accepted, dtype=np.int64)
        rows = np.r_[edges[:, 0], edges[:, 1]]
        columns = np.r_[edges[:, 1], edges[:, 0]]
    else:
        rows = columns = np.empty(0, dtype=np.int64)
    graph = coo_matrix(
        (np.ones(len(rows), dtype=np.uint8), (rows, columns)),
        shape=(len(mesh.faces), len(mesh.faces)),
    )
    _, labels = connected_components(graph, directed=False)
    order = np.argsort(labels, kind="stable")
    ordered_labels = labels[order]
    return [
        np.asarray(component, dtype=np.int64)
        for component in np.split(
            order,
            np.flatnonzero(np.diff(ordered_labels) != 0) + 1,
        )
        if len(component) > 0
    ]


def _recovers_dominant_planes(
    mesh: object, local_components: list[np.ndarray], local: list[PlanarPatch],
    strict: list[PlanarPatch], tolerance: float,
) -> bool:
    """Resolve a patch-count disagreement using coplanar source area."""
    local_regions = {frozenset(p.face_indices) for p in local}
    strict_regions = {frozenset(p.face_indices) for p in strict}
    if not local_regions or not local_regions.issubset(strict_regions):
        return False

    # Gradual curvature can chain a whole flat wall into a rejected local
    # component. Many short planar chord strips can also boost the seed-based
    # count. Credit at most one well-supported wall per split component so
    # a series of individually flat chords cannot accumulate planar evidence.
    gained_area = 0.0
    supported_area = np.zeros(len(local_components))
    owners = np.empty(len(mesh.faces), dtype=np.int64)
    for index, component in enumerate(local_components):
        owners[component] = index
    for patch in strict:
        indices = patch.face_indices
        region = frozenset(indices)
        if region in local_regions:
            continue
        gained_area += patch.area
        owner = int(owners[indices[0]])
        if (
            len(indices) < 8 or patch.area < mesh.area * 0.01
            or len(indices) >= len(local_components[owner])
            or not np.all(owners[indices] == owner)
        ):
            continue
        areas = mesh.area_faces[indices]
        seed = indices[np.argmax(areas)]
        normal = mesh.face_normals[seed]
        origin = mesh.vertices[mesh.faces[seed, 0]]
        distances = (mesh.vertices[mesh.faces[indices]] - origin) @ normal
        on_plane = np.max(np.abs(distances), axis=1) <= tolerance * 0.001
        if np.count_nonzero(on_plane) >= 8:
            area = float(areas[on_plane].sum())
            supported_area[owner] = max(supported_area[owner], area)
    return float(supported_area.sum()) > max(gained_area * 0.5, sum(p.area for p in local))


def _detect_planar_patches(
    data: MeshData,
    components: list[np.ndarray],
    distance_tolerance: float,
    minimum_area: float,
    continuous_angle_degrees: float,
) -> list[PlanarPatch]:
    mesh = data.mesh
    normals = np.asarray(mesh.face_normals, dtype=float)
    centers = np.asarray(mesh.triangles_center, dtype=float)
    component_labels = np.full(len(mesh.faces), -1, dtype=np.int64)
    for component_index, face_indices in enumerate(components):
        component_labels[face_indices] = component_index
    adjacent = np.asarray(mesh.face_adjacency, dtype=np.int64)
    labels = component_labels[adjacent]
    crosses = labels[:, 0] != labels[:, 1]
    first, second = adjacent[crosses].T
    labels = labels[crosses]
    alignments = (normals[first, None, :] @ normals[second, :, None]).ravel()
    smooth = alignments >= math.cos(math.radians(continuous_angle_degrees))
    boundary_labels = labels.ravel()
    smooth_labels = labels[smooth].ravel()
    boundary_counts = np.bincount(boundary_labels[boundary_labels >= 0], minlength=len(components))
    smooth_counts = np.bincount(smooth_labels[smooth_labels >= 0], minlength=len(components))
    area_faces = np.asarray(mesh.area_faces)
    mesh_area = float(mesh.area)
    raw: list[tuple[float, np.ndarray, np.ndarray, np.ndarray, float, float]] = []
    for component_index, face_indices in enumerate(components):
        area = float(np.sum(area_faces[face_indices]))
        if area < minimum_area:
            continue
        # A tessellated cylinder, cone, sphere, torus, or freeform consists of
        # locally flat facets too. A small facet is not a plane surface when its
        # neighboring nodes continue through a smooth normal field. Keep those
        # facets together so their combined node set can compete for one best-fit
        # mathematical surface below. Large planes remain reliable seeds even
        # when they meet a tangent blend.
        boundary_count = boundary_counts[component_index]
        smooth_fraction = smooth_counts[component_index] / boundary_count if boundary_count else 0.0
        if (
            smooth_fraction >= 0.4
            and (
                area < mesh_area * 0.01
                or (
                    area < mesh_area * 0.08
                    and len(face_indices) < 8
                )
            )
        ):
            continue
        weights = np.asarray(area_faces[face_indices], dtype=float)
        normal = np.average(normals[face_indices], axis=0, weights=weights)
        normal /= max(float(np.linalg.norm(normal)), 1e-12)
        origin = np.average(centers[face_indices], axis=0, weights=weights)
        vertex_indices = np.unique(mesh.faces[face_indices])
        residual = np.abs((mesh.vertices[vertex_indices] - origin) @ normal)
        rms_error, max_error = _fit_statistics(residual)
        patch_normal_error = _normal_error_degrees(
            normals[face_indices],
            np.tile(normal, (len(face_indices), 1)),
        )
        if (
            max_error > max(distance_tolerance * 0.1, 1e-8)
            or patch_normal_error > 0.25
        ):
            continue
        raw.append(
            (
                area,
                face_indices,
                origin,
                normal,
                rms_error,
                max_error,
            )
        )

    patches: list[PlanarPatch] = []
    for index, (
        area,
        face_indices,
        origin,
        normal,
        rms_error,
        max_error,
    ) in enumerate(sorted(raw, key=lambda item: -item[0]), start=1):
        x_direction, y_direction = _plane_basis(normal)
        loops_3d = _boundary_loops(mesh, face_indices)
        loops_2d = [
            np.column_stack(
                (
                    (loop - origin) @ x_direction,
                    (loop - origin) @ y_direction,
                )
            )
            for loop in loops_3d
        ]
        polygons = [Polygon(loop) for loop in loops_2d if len(loop) >= 4]
        polygons = [polygon.buffer(0) for polygon in polygons if polygon.area > 0]
        outer_index = (
            max(range(len(polygons)), key=lambda item: polygons[item].area)
            if polygons
            else None
        )
        polygon = polygons[outer_index] if outer_index is not None else None
        if polygon is not None and outer_index is not None:
            for candidate_index, candidate in enumerate(polygons):
                if candidate_index == outer_index:
                    continue
                if polygon.contains(candidate.representative_point()):
                    polygon = polygon.difference(candidate)
            if not isinstance(polygon, Polygon):
                polygon = max(polygon.geoms, key=lambda item: item.area)
        patches.append(
            PlanarPatch(
                patch_id=f"plane-{index:03d}",
                face_indices=face_indices,
                vertex_indices=np.unique(mesh.faces[face_indices]),
                origin=origin,
                normal=normal,
                x_direction=x_direction,
                y_direction=y_direction,
                area=area,
                boundary_loops=loops_2d,
                polygon=polygon,
                boundary_loops_3d=loops_3d,
                rms_error=rms_error,
                max_error=max_error,
            )
        )
    return patches


def _fit_component(
    data: MeshData,
    face_indices: np.ndarray,
    distance_tolerance: float,
    normal_tolerance_degrees: float,
    *,
    torus_max_nfev: int = 180,
    allowed_kinds: tuple[str, ...] = ("cylinder", "cone", "sphere", "torus"),
    allow_transition_slivers: bool = False,
) -> _AnalyticFit | None:
    mesh = data.mesh
    vertex_indices = np.unique(mesh.faces[face_indices])
    points = np.asarray(mesh.vertices[vertex_indices], dtype=float)
    face_centers = np.asarray(mesh.triangles_center[face_indices], dtype=float)
    normals = np.asarray(mesh.face_normals[face_indices], dtype=float)
    if len(points) < 8 or len(face_indices) < 8:
        return None
    candidates = [
        _fit_cylinder(
            points,
            face_centers,
            normals,
            distance_tolerance,
            normal_tolerance_degrees,
            np.asarray(mesh.triangles[face_indices]),
            allow_transition_slivers=allow_transition_slivers,
        )
        if "cylinder" in allowed_kinds
        else None,
        _fit_cone(
            points,
            face_centers,
            normals,
            distance_tolerance,
            normal_tolerance_degrees,
            data.diagonal,
        )
        if "cone" in allowed_kinds
        else None,
        _fit_sphere(
            points,
            face_centers,
            normals,
            distance_tolerance,
            normal_tolerance_degrees,
        )
        if "sphere" in allowed_kinds
        else None,
        _fit_torus(
            points,
            face_centers,
            normals,
            distance_tolerance,
            normal_tolerance_degrees,
            data.diagonal,
            max_nfev=torus_max_nfev,
        )
        if "torus" in allowed_kinds
        else None,
    ]
    valid = [candidate for candidate in candidates if candidate is not None]
    return min(valid, key=lambda candidate: candidate.score, default=None)


def _fit_seeded_torus(
    data: MeshData,
    face_indices: np.ndarray,
    distance_tolerance: float,
    normal_tolerance_degrees: float,
) -> _AnalyticFit | None:
    """Fit a torus from a local revolution axis and circular meridian."""

    mesh = data.mesh
    proposal = _fit_surface_of_revolution_patch(
        mesh,
        face_indices,
        distance_tolerance * 2,
        normal_tolerance_degrees * 1.25,
        1,
    )
    if proposal is None:
        return None
    vertex_indices = np.unique(mesh.faces[face_indices])
    points = np.asarray(mesh.vertices[vertex_indices], dtype=float)
    relative = points - proposal.origin
    axial = relative @ proposal.axis
    radial = np.linalg.norm(
        relative - np.outer(axial, proposal.axis),
        axis=1,
    )
    matrix = np.column_stack((2 * axial, 2 * radial, np.ones(len(points))))
    axial_center, major_radius, constant = np.linalg.lstsq(
        matrix,
        axial**2 + radial**2,
        rcond=None,
    )[0]
    minor_squared = float(
        constant + axial_center**2 + major_radius**2
    )
    major_radius = abs(float(major_radius))
    if minor_squared <= distance_tolerance**2 or major_radius <= distance_tolerance:
        return None
    minor_radius = math.sqrt(minor_squared)
    center = proposal.origin + float(axial_center) * proposal.axis

    def residual(parameters: np.ndarray) -> np.ndarray:
        raw_axis = parameters[3:6]
        axis_length = max(float(np.linalg.norm(raw_axis)), 1e-15)
        axis = raw_axis / axis_length
        return np.r_[
            _torus_errors(
                points,
                parameters[:3],
                axis,
                math.exp(float(parameters[6])),
                math.exp(float(parameters[7])),
            ),
            (axis_length - 1.0) * distance_tolerance,
        ]

    try:
        result = least_squares(
            residual,
            np.r_[
                center,
                proposal.axis,
                math.log(major_radius),
                math.log(minor_radius),
            ],
            jac=lambda x: _torus_jacobian(x, points, distance_tolerance),
            loss="soft_l1",
            f_scale=distance_tolerance,
            max_nfev=100,
        )
    except Exception:
        return None
    center = np.asarray(result.x[:3], dtype=float)
    axis = _canonical_direction(result.x[3:6])
    major_radius = math.exp(float(result.x[6]))
    minor_radius = math.exp(float(result.x[7]))
    errors = _torus_errors(points, center, axis, major_radius, minor_radius)
    rms_error, max_error = _fit_statistics(errors)
    centers = np.asarray(mesh.triangles_center[face_indices], dtype=float)
    normals = np.asarray(mesh.face_normals[face_indices], dtype=float)
    center_relative = centers - center
    center_axial = center_relative @ axis
    planar = center_relative - np.outer(center_axial, axis)
    planar_length = np.linalg.norm(planar, axis=1)
    ring_points = center + (
        major_radius * planar / np.maximum(planar_length[:, None], 1e-15)
    )
    expected = centers - ring_points
    expected /= np.maximum(np.linalg.norm(expected, axis=1)[:, None], 1e-15)
    normal_error = _normal_error_degrees(normals, expected)
    if (
        rms_error > distance_tolerance
        or max_error > distance_tolerance * 3
        or normal_error > normal_tolerance_degrees
    ):
        return None
    return _AnalyticFit(
        kind="torus",
        parameters={
            "center": center,
            "axis": axis,
            "major_radius": major_radius,
            "minor_radius": minor_radius,
        },
        rms_error=rms_error,
        max_error=max_error,
        normal_error_degrees=normal_error,
        score=_fit_score(
            rms_error,
            max_error,
            normal_error,
            distance_tolerance,
            normal_tolerance_degrees,
            0.08,
        ),
    )


SPHERE_NODE_SCORED_SPAN = math.sin(0.4)
STAGED_REGION_FACES = 32
SPHERE_NODE_SCORED_RADIUS_FRACTION = 0.5


def _analytic_inlier_faces(
    fit: _AnalyticFit,
    mesh: object,
    face_indices: np.ndarray,
    distance_tolerance: float,
    normal_tolerance_degrees: float,
) -> np.ndarray:
    """Score a fitted primitive against face centers and normals for RANSAC."""

    centers = np.asarray(mesh.triangles_center[face_indices], dtype=float)
    normals = np.asarray(mesh.face_normals[face_indices], dtype=float)
    parameters = fit.parameters
    if fit.kind == "cylinder":
        axis = np.asarray(parameters["axis"], dtype=float)
        relative = centers - np.asarray(parameters["origin"], dtype=float)
        axial = relative @ axis
        radial = relative - np.outer(axial, axis)
        lengths = np.linalg.norm(radial, axis=1)
        face_points = np.asarray(mesh.vertices[mesh.faces[face_indices]], dtype=float)
        point_relative = face_points - np.asarray(parameters["origin"], dtype=float)
        point_axial = np.einsum("fvi,i->fv", point_relative, axis)
        point_radial = point_relative - point_axial[:, :, None] * axis
        residuals = np.max(
            np.abs(
                np.linalg.norm(point_radial, axis=2)
                - float(parameters["radius"])
            ),
            axis=1,
        )
        expected = radial / np.maximum(lengths[:, None], 1e-15)
    elif fit.kind == "cone":
        axis = np.asarray(parameters["axis"], dtype=float)
        relative = centers - np.asarray(parameters["apex"], dtype=float)
        axial = relative @ axis
        radial = relative - np.outer(axial, axis)
        lengths = np.linalg.norm(radial, axis=1)
        tangent = math.tan(float(parameters["semi_angle"]))
        point_relative = (
            np.asarray(mesh.vertices[mesh.faces[face_indices]], dtype=float)
            - np.asarray(parameters["apex"], dtype=float)
        )
        point_axial = np.einsum("fvi,i->fv", point_relative, axis)
        point_radial = point_relative - point_axial[:, :, None] * axis
        residuals = np.max(
            np.abs(np.linalg.norm(point_radial, axis=2) - np.abs(point_axial) * tangent),
            axis=1,
        )
        expected = radial / np.maximum(lengths[:, None], 1e-15)
        expected -= np.sign(axial)[:, None] * tangent * axis
        expected /= np.maximum(np.linalg.norm(expected, axis=1)[:, None], 1e-15)
    elif fit.kind == "sphere":
        center = np.asarray(parameters["center"], dtype=float)
        radius = float(parameters["radius"])
        relative = centers - center
        lengths = np.linalg.norm(relative, axis=1)
        residuals = np.abs(lengths - radius)
        # A triangle's centroid lies inside the sphere by its chord sagitta,
        # which on a coarse mesh is several times the tolerance even when every
        # node is on the surface. A small triangle whose nodes are all on the
        # sphere is scored by its nodes instead; its centroid may then lie
        # deeper by at most its own sagitta. Large triangles keep the centroid
        # test, so a flat face cannot pass just because its corners touch.
        face_points = np.asarray(mesh.vertices[mesh.faces[face_indices]], dtype=float)
        node_residuals = np.max(
            np.abs(np.linalg.norm(face_points - center, axis=2) - radius), axis=1,
        )
        edges = np.linalg.norm(face_points - np.roll(face_points, 1, axis=1), axis=2)
        doubled_area = np.linalg.norm(
            np.cross(face_points[:, 1] - face_points[:, 0], face_points[:, 2] - face_points[:, 0]),
            axis=1,
        )
        circumradius = np.prod(edges, axis=1) / np.maximum(2.0 * doubled_area, 1e-30)
        # A sphere much larger than the part is a near-plane: it fits a flat
        # face at every node, and only the centroid test tells them apart.
        compact = radius <= SPHERE_NODE_SCORED_RADIUS_FRACTION * float(
            np.linalg.norm(np.asarray(mesh.extents, dtype=float))
        )
        small = compact & (circumradius <= radius * SPHERE_NODE_SCORED_SPAN)
        span = np.minimum(circumradius, radius)
        sagitta = radius - np.sqrt(np.maximum(radius**2 - span**2, 0.0))
        node_scored = small & (residuals <= sagitta + distance_tolerance)
        residuals = np.where(node_scored, node_residuals, residuals)
        expected = relative / np.maximum(lengths[:, None], 1e-15)
    else:
        axis = np.asarray(parameters["axis"], dtype=float)
        center = np.asarray(parameters["center"], dtype=float)
        relative = centers - center
        axial = relative @ axis
        planar = relative - np.outer(axial, axis)
        planar_lengths = np.linalg.norm(planar, axis=1)
        ring_points = center + (
            float(parameters["major_radius"])
            * planar
            / np.maximum(planar_lengths[:, None], 1e-15)
        )
        ring_relative = centers - ring_points
        ring_lengths = np.linalg.norm(ring_relative, axis=1)
        face_points = np.asarray(mesh.vertices[mesh.faces[face_indices]], dtype=float)
        point_errors = _torus_errors(
            face_points.reshape((-1, 3)),
            center,
            axis,
            float(parameters["major_radius"]),
            float(parameters["minor_radius"]),
        ).reshape((-1, 3))
        residuals = np.max(np.abs(point_errors), axis=1)
        expected = ring_relative / np.maximum(ring_lengths[:, None], 1e-15)
    angles = np.degrees(
        np.arccos(
            np.clip(
                np.abs(np.einsum("ij,ij->i", normals, expected)),
                -1.0,
                1.0,
            )
        )
    )
    return np.asarray(face_indices)[
        (residuals <= distance_tolerance * 0.5)
        & (angles <= normal_tolerance_degrees * 1.5)
    ]


def _extract_local_analytic_regions(
    data: MeshData,
    face_indices: np.ndarray,
    distance_tolerance: float,
    normal_tolerance_degrees: float,
    minimum_area: float,
    *,
    allowed_kinds: tuple[str, ...] = ("cylinder",),
    maximum_regions: int | None = None,
    kind_stages: tuple[tuple[str, ...], ...] | None = None,
    coverage_goal: tuple[float, float] | None = None,
) -> tuple[list[tuple[_AnalyticFit, np.ndarray]], list[np.ndarray]]:
    """Detect tangent primitives by deterministic local-sample consensus.

    ``coverage_goal`` is (area the caller needs claimed, area it can count
    without regions). Regions come largest first, so once the claimed area
    plus that allowance plus the remaining rounds at the latest region's size
    falls short of the goal, further rounds cannot help and the peel stops.
    """

    mesh = data.mesh
    remaining = set(int(index) for index in face_indices)
    if len(remaining) < 20:
        return [], [np.asarray(sorted(remaining), dtype=np.int64)]
    neighbors: dict[int, list[int]] = {index: [] for index in remaining}
    for first, second in _adjacency_rows_within(mesh, remaining).tolist():
        neighbors[first].append(second)
        neighbors[second].append(first)
    detected: list[tuple[_AnalyticFit, np.ndarray]] = []
    stages = kind_stages if kind_stages is not None else (allowed_kinds,)
    claimed_area = 0.0
    sample_fits: dict[tuple[object, ...], _AnalyticFit | None] = {}
    refined_fits: dict[tuple[object, ...], _AnalyticFit | None] = {}
    # Very large filleted parts can contain many distinct cylinders in one
    # tangent chain. On smaller mixed/freeform models, a deep peel starts
    # approximating local B-spline fragments as unrelated primitives, so keep
    # the conservative historical cap there.
    if maximum_regions is None:
        maximum_regions = 24 if len(mesh.faces) >= 60_000 else 4
    for _ in range(maximum_regions):
        if len(remaining) < 20:
            break
        ordered_remaining = np.asarray(sorted(remaining), dtype=np.int64)
        seeds = ordered_remaining[
            np.linspace(
                0,
                len(ordered_remaining) - 1,
                min(16, len(ordered_remaining)),
                dtype=int,
            )
        ]
        best: tuple[float, _AnalyticFit, np.ndarray] | None = None
        samples: list[np.ndarray] = []
        for raw_seed in seeds:
            seed = int(raw_seed)
            # Multi-scale neighborhoods keep small cylindrical islands from
            # being drowned by hundreds of adjacent fillet triangles, while
            # retaining the larger samples needed for sparse broad cylinders.
            neighborhood_sizes = (
                (12, 24, 48)
                if "cone" in allowed_kinds or len(remaining) < 160
                else (64, 160, 400)
            )
            for maximum_faces in neighborhood_sizes:
                queue = [seed]
                visited = {seed}
                cursor = 0
                while cursor < len(queue) and len(visited) < maximum_faces:
                    current = queue[cursor]
                    cursor += 1
                    for candidate in neighbors[current]:
                        if candidate not in remaining or candidate in visited:
                            continue
                        visited.add(candidate)
                        queue.append(candidate)
                        if len(visited) >= maximum_faces:
                            break
                if len(visited) >= 8:
                    samples.append(np.asarray(sorted(visited), dtype=np.int64))

        # Dense fillets often surround a sparsely tessellated large-radius
        # cylinder. A fixed-face-count neighborhood then contains mostly the
        # fillet and obscures the cylinder's normal nullspace. Grow additional
        # deterministic seeds through neighboring faces of comparable area;
        # the full-region inlier/refit checks below still decide acceptance.
        face_areas = np.asarray(mesh.area_faces, dtype=float)
        area_seeds = ordered_remaining[
            np.argsort(-face_areas[ordered_remaining], kind="stable")[
                : min(8, len(ordered_remaining))
            ]
        ]
        for raw_seed in area_seeds:
            seed = int(raw_seed)
            for ratio in (0.3, 0.1):
                minimum_seed_area = float(face_areas[seed]) * ratio
                queue = [seed]
                visited = {seed}
                cursor = 0
                while cursor < len(queue) and len(visited) < 400:
                    current = queue[cursor]
                    cursor += 1
                    for candidate in neighbors[current]:
                        if (
                            candidate not in remaining
                            or candidate in visited
                            or face_areas[candidate] < minimum_seed_area
                        ):
                            continue
                        visited.add(candidate)
                        queue.append(candidate)
                        if len(visited) >= 400:
                            break
                if len(visited) >= 8:
                    samples.append(np.asarray(sorted(visited), dtype=np.int64))

        # Kinds are tried in stages, simpler kinds first.
        for stage_kinds in stages:
            # A small region from a simpler kind can be a local fit to part of
            # a larger cone or torus, so later stages still run and the larger
            # region wins, unless the simpler kind already claimed a large one.
            if best is not None and len(best[2]) >= STAGED_REGION_FACES:
                break
            seen_samples: set[tuple[int, ...]] = set()
            for sample in samples:
                sample_key = tuple(int(value) for value in sample)
                if sample_key in seen_samples:
                    continue
                seen_samples.add(sample_key)
                # Fits depend only on the sample's faces, and most samples recur
                # unchanged in later rounds, so reuse them within this call.
                if (stage_kinds, sample_key) in sample_fits:
                    fit = sample_fits[(stage_kinds, sample_key)]
                else:
                    fit = _fit_component(
                        data,
                        sample,
                        distance_tolerance * 2,
                        normal_tolerance_degrees * 1.25,
                        torus_max_nfev=30,
                        allowed_kinds=stage_kinds,
                    )
                    sample_fits[(stage_kinds, sample_key)] = fit
                if fit is None:
                    continue
                inliers = _analytic_inlier_faces(
                    fit,
                    mesh,
                    ordered_remaining,
                    distance_tolerance,
                    normal_tolerance_degrees,
                )
                available = np.zeros(len(mesh.faces), dtype=bool)
                available[inliers] = True
                for component in _smooth_components(mesh, available, 30.0):
                    area = float(np.sum(mesh.area_faces[component]))
                    if len(component) < 12 or area < minimum_area:
                        continue
                    refinement_faces = component[
                        np.linspace(
                            0,
                            len(component) - 1,
                            min(240, len(component)),
                            dtype=int,
                        )
                    ]
                    refinement_key = tuple(int(value) for value in refinement_faces)
                    if (stage_kinds, refinement_key) in refined_fits:
                        refined = refined_fits[(stage_kinds, refinement_key)]
                    else:
                        refined = _fit_component(
                            data,
                            refinement_faces,
                            distance_tolerance,
                            normal_tolerance_degrees,
                            torus_max_nfev=45,
                            allowed_kinds=stage_kinds,
                        )
                        refined_fits[(stage_kinds, refinement_key)] = refined
                    if refined is None and fit.kind == "cylinder":
                        axis = np.asarray(fit.parameters["axis"], dtype=float)
                        origin = np.asarray(fit.parameters["origin"], dtype=float)
                        radius = float(fit.parameters["radius"])
                        component_vertices = np.unique(mesh.faces[component])
                        component_points = np.asarray(
                            mesh.vertices[component_vertices],
                            dtype=float,
                        )
                        relative = component_points - origin
                        axial = relative @ axis
                        radial = relative - np.outer(axial, axis)
                        errors = np.abs(np.linalg.norm(radial, axis=1) - radius)
                        rms_error, max_error = _fit_statistics(errors)
                        centers = np.asarray(
                            mesh.triangles_center[component],
                            dtype=float,
                        )
                        measured = np.asarray(mesh.face_normals[component], dtype=float)
                        center_relative = centers - origin
                        center_axial = center_relative @ axis
                        expected = center_relative - np.outer(center_axial, axis)
                        expected /= np.maximum(
                            np.linalg.norm(expected, axis=1)[:, None],
                            1e-15,
                        )
                        normal_error = _normal_error_degrees(measured, expected)
                        if (
                            rms_error <= distance_tolerance
                            and max_error <= distance_tolerance * 0.5
                            and normal_error <= normal_tolerance_degrees
                        ):
                            parameters = dict(fit.parameters)
                            parameters["start"] = float(np.min(axial))
                            parameters["end"] = float(np.max(axial))
                            refined = _AnalyticFit(
                                kind="cylinder",
                                parameters=parameters,
                                rms_error=rms_error,
                                max_error=max_error,
                                normal_error_degrees=normal_error,
                                score=_fit_score(
                                    rms_error,
                                    max_error,
                                    normal_error,
                                    distance_tolerance,
                                    normal_tolerance_degrees,
                                    0.02,
                                ),
                            )
                    if refined is None:
                        continue
                    confirmed = _analytic_inlier_faces(
                        refined,
                        mesh,
                        component,
                        distance_tolerance,
                        normal_tolerance_degrees,
                    )
                    if len(confirmed) < len(component) * 0.95:
                        continue
                    if best is None or area > best[0]:
                        best = (area, refined, component)
        if best is None:
            break
        region_area, fit, component = best
        detected.append((fit, component))
        for face_index in component:
            remaining.discard(int(face_index))
        if coverage_goal is not None:
            claimed_area += region_area
            goal, allowance = coverage_goal
            rounds_left = maximum_regions - len(detected)
            if claimed_area + allowance + rounds_left * region_area < goal:
                break

    available = np.zeros(len(mesh.faces), dtype=bool)
    if remaining:
        available[np.asarray(sorted(remaining), dtype=np.int64)] = True
    residuals = _smooth_components(mesh, available, 30.0)
    return detected, residuals


def _extrusion_profile_cylinder_regions(
    data: MeshData,
    patch: LinearExtrusionPatch,
    distance_tolerance: float,
    normal_tolerance_degrees: float,
) -> list[tuple[_AnalyticFit, np.ndarray]]:
    """Recover circular profile runs hidden inside a general extrusion."""

    profile = np.asarray(patch.profile_points, dtype=float)
    if len(profile) > 1:
        keep = np.r_[
            True,
            np.linalg.norm(np.diff(profile, axis=0), axis=1)
            > max(distance_tolerance * 0.01, 1e-10),
        ]
        profile = profile[keep]
    if len(profile) < 4:
        return []
    first, second = _plane_basis(patch.direction)
    coordinates = np.column_stack((profile @ first, profile @ second))
    local_circles: list[tuple[int, np.ndarray, float] | None] = []
    for index in range(1, len(coordinates) - 1):
        low, middle, high = coordinates[index - 1 : index + 2]
        matrix = 2 * np.asarray([middle - low, high - low], dtype=float)
        if abs(float(np.linalg.det(matrix))) <= 1e-12:
            local_circles.append(None)
            continue
        target = np.asarray(
            [middle @ middle - low @ low, high @ high - low @ low],
            dtype=float,
        )
        center = np.linalg.solve(matrix, target)
        radius = float(np.linalg.norm(low - center))
        local_circles.append(
            (index, center, radius)
            if math.isfinite(radius) and radius > distance_tolerance
            else None
        )

    runs: list[list[tuple[int, np.ndarray, float]]] = []
    current: list[tuple[int, np.ndarray, float]] = []
    relation_tolerance = max(distance_tolerance * 2, 1e-7)
    for circle in local_circles:
        if circle is None:
            if current:
                runs.append(current)
                current = []
            continue
        if current:
            _, previous_center, previous_radius = current[-1]
            _, center, radius = circle
            if (
                np.linalg.norm(center - previous_center) > relation_tolerance
                or abs(radius - previous_radius) > relation_tolerance
            ):
                runs.append(current)
                current = []
        current.append(circle)
    if current:
        runs.append(current)

    mesh = data.mesh
    candidates: list[tuple[float, _AnalyticFit, np.ndarray]] = []
    for run in runs:
        # Three adjacent profile chords provide four distinct circular nodes.
        # Two consistent local circumcircles are therefore sufficient to seed
        # a short CAD arc; the all-node and all-normal validation below is the
        # actual acceptance gate.
        if len(run) < 2:
            continue
        centers = np.asarray([item[1] for item in run], dtype=float)
        radii = np.asarray([item[2] for item in run], dtype=float)
        center = np.median(centers, axis=0)
        radius = float(np.median(radii))
        if (
            float(np.percentile(np.linalg.norm(centers - center, axis=1), 90))
            > relation_tolerance
            or float(np.percentile(np.abs(radii - radius), 90))
            > relation_tolerance
        ):
            continue
        origin = (
            center[0] * first
            + center[1] * second
            + patch.start * patch.direction
        )
        provisional = _AnalyticFit(
            kind="cylinder",
            parameters={
                "origin": origin,
                "axis": patch.direction,
                "radius": radius,
                "start": 0.0,
                "end": patch.end - patch.start,
            },
            rms_error=0.0,
            max_error=0.0,
            normal_error_degrees=0.0,
            score=0.0,
        )
        inliers = _analytic_inlier_faces(
            provisional,
            mesh,
            patch.face_indices,
            distance_tolerance,
            normal_tolerance_degrees,
        )
        available = np.zeros(len(mesh.faces), dtype=bool)
        available[inliers] = True
        for component in _smooth_components(mesh, available, 30.0):
            if len(component) < 6:
                continue
            refined = _fit_component(
                data,
                component,
                distance_tolerance,
                normal_tolerance_degrees,
                allowed_kinds=("cylinder",),
                # A circular profile and a normal-derived axis independently
                # support this fit. Broad local fits and profile-only seeded
                # fits retain the stricter triangle-count consensus.
                allow_transition_slivers=True,
            )
            if refined is None:
                refined = _validated_seeded_cylinder_fit(
                    mesh,
                    component,
                    patch.direction,
                    origin,
                    radius,
                    distance_tolerance,
                    normal_tolerance_degrees,
                )
            if refined is None:
                continue
            area = float(np.sum(mesh.area_faces[component]))
            candidates.append((area, refined, component))

    claimed: set[int] = set()
    result: list[tuple[_AnalyticFit, np.ndarray]] = []
    for _, fit, component in sorted(candidates, key=lambda item: -item[0]):
        if any(int(face) in claimed for face in component):
            continue
        result.append((fit, component))
        claimed.update(int(face) for face in component)
    return result


def _extract_local_torus_regions(
    data: MeshData,
    face_indices: np.ndarray,
    distance_tolerance: float,
    normal_tolerance_degrees: float,
    minimum_area: float,
) -> tuple[list[tuple[_AnalyticFit, np.ndarray]], list[np.ndarray]]:
    """Peel tori from tangent chains using local revolution-axis seeds."""

    mesh = data.mesh
    remaining = set(int(index) for index in face_indices)
    if len(remaining) < 40:
        return [], [np.asarray(sorted(remaining), dtype=np.int64)]
    neighbors: dict[int, list[int]] = {index: [] for index in remaining}
    for first, second in _adjacency_rows_within(mesh, remaining).tolist():
        neighbors[first].append(second)
        neighbors[second].append(first)
    detected: list[tuple[_AnalyticFit, np.ndarray]] = []
    # Use the extended peel only for dense models where many true fillets can
    # share one connected region; retain the conservative cap for smaller
    # freeform/revolved parts.
    maximum_regions = 24 if len(mesh.faces) >= 60_000 else 6
    for _ in range(maximum_regions):
        if len(remaining) < 40:
            break
        ordered_remaining = np.asarray(sorted(remaining), dtype=np.int64)
        seeds = ordered_remaining[
            np.linspace(
                0,
                len(ordered_remaining) - 1,
                min(8, len(ordered_remaining)),
                dtype=int,
            )
        ]
        best: tuple[float, _AnalyticFit, np.ndarray] | None = None
        seen_supports: set[frozenset[int]] = set()
        for raw_seed in seeds:
            seed = int(raw_seed)
            queue = [seed]
            visited = {seed}
            cursor = 0
            while cursor < len(queue) and len(visited) < 400:
                current = queue[cursor]
                cursor += 1
                for candidate in neighbors[current]:
                    if candidate not in remaining or candidate in visited:
                        continue
                    visited.add(candidate)
                    queue.append(candidate)
                    if len(visited) >= 400:
                        break
            # Within this peel both the sorted fit input and the inlier search
            # are identical for seeds that reach exactly the same faces.
            support = frozenset(visited)
            if support in seen_supports:
                continue
            seen_supports.add(support)
            sample = np.asarray(sorted(visited), dtype=np.int64)
            fit = _fit_seeded_torus(
                data,
                sample,
                distance_tolerance,
                normal_tolerance_degrees,
            )
            if fit is None:
                continue
            inliers = _analytic_inlier_faces(
                fit,
                mesh,
                ordered_remaining,
                distance_tolerance,
                normal_tolerance_degrees,
            )
            available = np.zeros(len(mesh.faces), dtype=bool)
            available[inliers] = True
            for component in _smooth_components(mesh, available, 30.0):
                area = float(np.sum(mesh.area_faces[component]))
                if len(component) < 16 or area < minimum_area:
                    continue
                vertex_indices = np.unique(mesh.faces[component])
                points = np.asarray(mesh.vertices[vertex_indices], dtype=float)
                parameters = fit.parameters
                errors = _torus_errors(
                    points,
                    np.asarray(parameters["center"], dtype=float),
                    np.asarray(parameters["axis"], dtype=float),
                    float(parameters["major_radius"]),
                    float(parameters["minor_radius"]),
                )
                rms_error, max_error = _fit_statistics(errors)
                centers = np.asarray(mesh.triangles_center[component], dtype=float)
                normals = np.asarray(mesh.face_normals[component], dtype=float)
                axis = np.asarray(parameters["axis"], dtype=float)
                center = np.asarray(parameters["center"], dtype=float)
                relative = centers - center
                axial = relative @ axis
                planar = relative - np.outer(axial, axis)
                planar_length = np.linalg.norm(planar, axis=1)
                ring_points = center + (
                    float(parameters["major_radius"])
                    * planar
                    / np.maximum(planar_length[:, None], 1e-15)
                )
                expected = centers - ring_points
                expected /= np.maximum(
                    np.linalg.norm(expected, axis=1)[:, None],
                    1e-15,
                )
                normal_error = _normal_error_degrees(normals, expected)
                if (
                    rms_error > distance_tolerance
                    or max_error > distance_tolerance * 0.5
                    or normal_error > normal_tolerance_degrees
                ):
                    continue
                validated = _AnalyticFit(
                    kind="torus",
                    parameters=dict(parameters),
                    rms_error=rms_error,
                    max_error=max_error,
                    normal_error_degrees=normal_error,
                    score=_fit_score(
                        rms_error,
                        max_error,
                        normal_error,
                        distance_tolerance,
                        normal_tolerance_degrees,
                        0.08,
                    ),
                )
                if best is None or area > best[0]:
                    best = (area, validated, component)
        if best is None:
            break
        _, fit, component = best
        detected.append((fit, component))
        for face_index in component:
            remaining.discard(int(face_index))

    available = np.zeros(len(mesh.faces), dtype=bool)
    if remaining:
        available[np.asarray(sorted(remaining), dtype=np.int64)] = True
    residuals = _smooth_components(mesh, available, 30.0)
    return detected, residuals



# Blend-network peel of residual freeform regions (see detect_surface_graph).
BLEND_NETWORK_MINIMUM_FACES = 40
BLEND_NETWORK_REGIONS = 64
BLEND_NETWORK_COVERAGE = 0.95
BLEND_NETWORK_KINDS = ("cylinder", "cone", "sphere", "torus")
# Cylinders and spheres have cheap closed-form fits and are the simplest
# explanation when they fit; cones and tori are tried only when they do not.
BLEND_NETWORK_KIND_STAGES = (("cylinder", "sphere"), ("cone", "torus"))
BLEND_NETWORK_PROBE_SEEDS = 8
BLEND_NETWORK_PROBE_FACES = 24
BLEND_NETWORK_PROBE_HITS = 2
BLEND_NETWORK_PROBE_CONE_ATTEMPTS = 4


def _coplanar_chart_area(mesh: object, face_indices: np.ndarray) -> float:
    """Area of a region's coplanar charts of two or more triangles.

    An upper bound on what a peel can count as exactly planar leftovers.
    """

    indices = np.asarray(face_indices, dtype=np.int64)
    position = np.full(len(mesh.faces), -1, dtype=np.int64)
    position[indices] = np.arange(len(indices))
    adjacency = np.asarray(mesh.face_adjacency, dtype=np.int64)
    angles = np.degrees(np.asarray(mesh.face_adjacency_angles, dtype=float))
    inside = (position[adjacency[:, 0]] >= 0) & (position[adjacency[:, 1]] >= 0)
    joined = position[adjacency[inside & (angles <= PLANE_PROMOTION_NORMAL_DEGREES)]]
    graph = coo_matrix(
        (np.ones(len(joined)), (joined[:, 0], joined[:, 1])), shape=(len(indices), len(indices)),
    )
    count, labels = connected_components(graph, directed=False)
    sizes = np.bincount(labels, minlength=count)
    weights = np.asarray(mesh.area_faces[indices], dtype=float)
    areas = np.bincount(labels, weights=weights, minlength=count)
    return float(np.sum(areas[sizes >= 2]))


def _blend_network_probe(
    data: MeshData,
    face_indices: np.ndarray,
    distance_tolerance: float,
    normal_tolerance_degrees: float,
) -> bool:
    """Whether enough small neighbourhoods of a freeform region fit a primitive.

    A blend network is made of primitives, so most small neighbourhoods fit
    one: measured blend networks fit at least three of eight probes, mostly six
    to eight. A genuine freeform loft can look locally spherical in one probe
    at most. Requiring two hits rejects it here and avoids the much larger
    sample set of the full peel. The probe uses the peel's first-pass fit and
    tolerances, so it only decides whether to run the peel, never what the
    peel finds.

    The cheap closed-form kinds go first over every seed. Fillet networks pass
    on those alone; only chamfer bands need the iterative cone fit, so the cone
    pass makes at most four attempts, and one cone hit is enough: lofts never
    produced one in measurement, while a coarse chamfer band may offer only
    one. Tori never
    decided a probe in measurement, and their fit is the slowest, so the probe
    leaves them to the full peel.
    """

    mesh = data.mesh
    remaining = set(int(index) for index in face_indices)
    neighbors: dict[int, list[int]] = {index: [] for index in remaining}
    for first, second in _adjacency_rows_within(mesh, remaining).tolist():
        neighbors[first].append(second)
        neighbors[second].append(first)
    ordered = np.asarray(sorted(remaining), dtype=np.int64)
    seeds = ordered[
        np.linspace(0, len(ordered) - 1, min(BLEND_NETWORK_PROBE_SEEDS, len(ordered)), dtype=int)
    ]
    samples = []
    for raw_seed in seeds:
        seed = int(raw_seed)
        queue, visited, cursor = [seed], {seed}, 0
        while cursor < len(queue) and len(visited) < BLEND_NETWORK_PROBE_FACES:
            current = queue[cursor]
            cursor += 1
            for candidate in neighbors[current]:
                if candidate in visited:
                    continue
                visited.add(candidate)
                queue.append(candidate)
                if len(visited) >= BLEND_NETWORK_PROBE_FACES:
                    break
        if len(visited) >= 8:
            samples.append(np.asarray(sorted(visited), dtype=np.int64))
    unmatched = list(samples)
    hits = 0
    for kinds in (("cylinder", "sphere"), ("cone",)):
        if kinds == ("cone",):
            unmatched = unmatched[:BLEND_NETWORK_PROBE_CONE_ATTEMPTS]
        still_unmatched = []
        for sample in unmatched:
            fit = _fit_component(
                data,
                sample,
                distance_tolerance * 2,
                normal_tolerance_degrees * 1.25,
                torus_max_nfev=30,
                allowed_kinds=kinds,
            )
            if fit is None:
                still_unmatched.append(sample)
                continue
            # Freeform lofts never produced a cone hit in measurement, while a
            # coarse chamfer band can offer only one, so a cone hit decides.
            if kinds == ("cone",):
                return True
            hits += 1
            if hits >= BLEND_NETWORK_PROBE_HITS:
                return True
        unmatched = still_unmatched
    return False


PLANE_PROMOTION_NODE_FACTOR = 0.1
PLANE_PROMOTION_NORMAL_DEGREES = 0.25


def _passes_plane_promotion_gate(
    mesh: object, face_indices: np.ndarray, tolerance: float,
) -> bool:
    """The final plane promotion's gate: every node and normal on one plane."""

    indices = np.asarray(face_indices, dtype=np.int64)
    if not len(indices):
        return False
    normals = np.asarray(mesh.face_normals, dtype=float)[indices]
    weights = np.asarray(mesh.area_faces[indices], dtype=float)
    normal = np.average(normals, axis=0, weights=weights)
    normal /= max(float(np.linalg.norm(normal)), 1e-12)
    centers = np.asarray(mesh.triangles_center, dtype=float)[indices]
    origin = np.average(centers, axis=0, weights=weights)
    vertices = np.asarray(mesh.vertices[np.unique(mesh.faces[indices])], dtype=float)
    max_error = float(np.max(np.abs((vertices - origin) @ normal)))
    normal_error = _normal_error_degrees(normals, np.tile(normal, (len(indices), 1)))
    return (
        max_error <= max(tolerance * PLANE_PROMOTION_NODE_FACTOR, 1e-8)
        and normal_error <= PLANE_PROMOTION_NORMAL_DEGREES
    )


def _promoted_plane(
    mesh: object,
    indices: np.ndarray,
    origin: np.ndarray,
    normal: np.ndarray,
    rms_error: float,
    max_error: float,
    patch_id: str,
) -> PlanarPatch:
    """A planar patch over faces that already passed the promotion gate."""

    x_direction, y_direction = _plane_basis(normal)
    loops_3d = _boundary_loops(mesh, indices)
    loops_2d = [
        np.column_stack(((loop - origin) @ x_direction, (loop - origin) @ y_direction))
        for loop in loops_3d
    ]
    polygons = [
        Polygon(loop).buffer(0)
        for loop in loops_2d
        if len(loop) >= 4 and Polygon(loop).area > 0
    ]
    polygon = max(polygons, key=lambda item: item.area) if polygons else None
    return PlanarPatch(
        patch_id=patch_id,
        face_indices=indices,
        vertex_indices=np.unique(mesh.faces[indices]),
        origin=origin,
        normal=normal,
        x_direction=x_direction,
        y_direction=y_direction,
        area=float(np.sum(mesh.area_faces[indices])),
        boundary_loops=loops_2d,
        polygon=polygon,
        boundary_loops_3d=loops_3d,
        rms_error=rms_error,
        max_error=max_error,
    )


def _absorb_peel_leftovers(
    data: MeshData,
    detected: list[tuple[_AnalyticFit, np.ndarray]],
    residuals: list[np.ndarray],
    distance_tolerance: float,
    normal_tolerance_degrees: float,
) -> tuple[list[tuple[_AnalyticFit, np.ndarray]], list[np.ndarray]]:
    """Give leftover triangles of a peel to an adjacent region they fit.

    On a coarse mesh a peeled region can stop short of its true boundary, and
    a region fitted from part of its surface can be slightly off. A leftover
    triangle joins a region it shares a node with when that region's fit
    accepts it under the ordinary inlier test. A region that grew is refitted
    on all its faces, and the refit is kept only if it still accepts every one
    of them. Joining and refitting repeat until nothing changes. Exactly
    planar leftovers are left for the plane promotion.
    """

    mesh = data.mesh
    if not detected or not residuals:
        return detected, residuals
    regions = [(fit, np.asarray(component, dtype=np.int64)) for fit, component in detected]
    candidates = [
        int(face)
        for component in residuals
        if not _is_exactly_planar(mesh, component, distance_tolerance)
        for face in component
    ]
    if not candidates:
        return detected, residuals
    absorbed: set[int] = set()
    changed = True
    while changed:
        changed = False
        grown: set[int] = set()
        nodes = [set(np.unique(mesh.faces[component]).tolist()) for _, component in regions]
        for face in candidates:
            if face in absorbed:
                continue
            corners = set(mesh.faces[face].tolist())
            for index, (fit, component) in enumerate(regions):
                if corners.isdisjoint(nodes[index]):
                    continue
                accepted = _analytic_inlier_faces(
                    fit, mesh, np.asarray([face]), distance_tolerance, normal_tolerance_degrees,
                )
                if len(accepted):
                    regions[index] = (fit, np.union1d(component, [face]))
                    nodes[index] |= corners
                    absorbed.add(face)
                    grown.add(index)
                    changed = True
                    break
        for index in sorted(grown):
            fit, component = regions[index]
            refit = _fit_component(
                data, component, distance_tolerance, normal_tolerance_degrees,
                allowed_kinds=(fit.kind,),
            )
            if refit is not None and len(_analytic_inlier_faces(
                refit, mesh, component, distance_tolerance, normal_tolerance_degrees,
            )) == len(component):
                regions[index] = (refit, component)
    if not absorbed:
        return detected, residuals
    remaining = np.zeros(len(mesh.faces), dtype=bool)
    for component in residuals:
        remaining[np.asarray(component, dtype=np.int64)] = True
    remaining[np.fromiter(absorbed, dtype=np.int64)] = False
    return regions, _smooth_components(mesh, remaining, 30.0)


def _merge_split_cones(
    data: MeshData,
    cones: list[object],
    cylinders: list[CylindricalPatch],
    face_patch_ids: np.ndarray,
    distance_tolerance: float,
    normal_tolerance_degrees: float,
) -> tuple[list[object], list[CylindricalPatch]]:
    """Rejoin a cone that region growing split into pieces.

    The peel grows each region from its best local sample, so the middle of a
    chamfer cone can be claimed first by a cylinder that fits it locally,
    leaving a cone piece on either side. Two adjacent cone pieces merge, and a
    cylinder merges together with all of its adjacent cone pieces when there
    are at least two, only if one cone fit covers every face of the union
    under the ordinary node, normal and inlier checks. A cylinder next to a
    single cone is a different surface, so it is never absorbed.
    """

    mesh = data.mesh
    cones, cylinders = list(cones), list(cylinders)
    changed = False

    def covering_cone(union: np.ndarray) -> _AnalyticFit | None:
        fit = _fit_component(
            data, union, distance_tolerance, normal_tolerance_degrees,
            allowed_kinds=("cone",),
        )
        if fit is None or len(_analytic_inlier_faces(
            fit, mesh, union, distance_tolerance, normal_tolerance_degrees,
        )) != len(union):
            return None
        return fit

    merged = True
    while merged:
        merged = False
        cone_nodes = [set(patch.vertex_indices.tolist()) for patch in cones]
        for position, cylinder in enumerate(cylinders):
            nodes = set(cylinder.vertex_indices.tolist())
            touching = [
                index for index, other in enumerate(cone_nodes) if not nodes.isdisjoint(other)
            ]
            if len(touching) < 2:
                continue
            union = np.union1d(
                cylinder.face_indices,
                np.concatenate([cones[index].face_indices for index in touching]),
            )
            fit = covering_cone(union)
            if fit is None:
                continue
            keep = touching[0]
            cones[keep] = _make_analytic_patch(mesh, fit, union, keep + 1)
            for index in sorted(touching[1:], reverse=True):
                del cones[index]
            del cylinders[position]
            merged = changed = True
            break
        if merged:
            continue
        for first in range(len(cones)):
            for second in range(first + 1, len(cones)):
                if cone_nodes[first].isdisjoint(cone_nodes[second]):
                    continue
                union = np.union1d(cones[first].face_indices, cones[second].face_indices)
                fit = covering_cone(union)
                if fit is None:
                    continue
                cones[first] = _make_analytic_patch(mesh, fit, union, first + 1)
                del cones[second]
                merged = changed = True
                break
            if merged:
                break
    if changed:
        for index, patch in enumerate(cones, start=1):
            patch.patch_id = f"cone-{index:03d}"
            face_patch_ids[patch.face_indices] = patch.patch_id
        for index, patch in enumerate(cylinders, start=1):
            patch.patch_id = f"cylinder-{index:03d}"
            face_patch_ids[patch.face_indices] = patch.patch_id
    return cones, cylinders


def _node_errors(patch: object, points: np.ndarray) -> np.ndarray:
    """Distances of points from a cylinder's or cone's surface."""

    if isinstance(patch, CylindricalPatch):
        relative = points - patch.origin
        radial = relative - np.outer(relative @ patch.axis, patch.axis)
        return np.abs(np.linalg.norm(radial, axis=1) - patch.radius)
    relative = points - patch.apex
    axial = relative @ patch.axis
    radial = np.linalg.norm(relative - np.outer(axial, patch.axis), axis=1)
    return np.abs(radial - np.abs(axial) * math.tan(patch.semi_angle))


def _faces_onto_cylinders(
    mesh: object,
    faces: list[int],
    cylinders: list[object],
    tolerance: float,
) -> dict[int, object] | None:
    """Assign every face to a cylinder or cone it reaches and fits by its nodes.

    A face reaches a surface by sharing a node with it or with a face already
    assigned to it, so a run of strips can join through each other. Returns
    None unless every face is assigned.
    """

    destinations: dict[int, CylindricalPatch] = {}
    reach = {id(other): set(other.vertex_indices.tolist()) for other in cylinders}
    pending = list(faces)
    progress = True
    while pending and progress:
        progress = False
        for face in list(pending):
            nodes = mesh.faces[face]
            points = np.asarray(mesh.vertices[nodes], dtype=float)
            for other in cylinders:
                if reach[id(other)].isdisjoint(nodes.tolist()):
                    continue
                if np.all(_node_errors(other, points) <= tolerance):
                    destinations[face] = other
                    reach[id(other)].update(nodes.tolist())
                    pending.remove(face)
                    progress = True
                    break
    return None if pending else destinations


def _refresh_cylinder(mesh: object, patch: CylindricalPatch) -> None:
    patch.vertex_indices = np.unique(mesh.faces[patch.face_indices])
    patch.area = float(np.sum(mesh.area_faces[patch.face_indices]))
    patch.boundary_loops = _boundary_loops(mesh, patch.face_indices)
    nodes = np.asarray(mesh.vertices[patch.vertex_indices], dtype=float)
    axial = (nodes - patch.origin) @ patch.axis
    patch.start, patch.end = float(np.min(axial)), float(np.max(axial))


FREEFORM_SLIVER_FACES = 32


FACETED_CREASE_DEGREES = 8.0
FACETED_AREA_RATIO = 2.0


SMOOTH_JOIN_DEGREES = 30.0


DISK_CHART_CUTS = 4


PLANAR_ISLAND_FACES = 8


def _absorb_planar_islands(
    mesh: object,
    planes: list[PlanarPatch],
    freeforms: list[FreeformPatch],
    face_patch_ids: np.ndarray,
) -> tuple[list[PlanarPatch], list[FreeformPatch]]:
    """Fold small flat islands inside a freeform surface back into it.

    A few triangles of a smooth loft can be exactly coplanar and get promoted
    to a plane, leaving the loft as an annulus that no boundary fill can
    cover. A planar patch of at most eight triangles whose every boundary edge
    borders the same freeform region, at a crease shallower than a faceting
    crease, is part of that region.
    """

    if not planes or not freeforms:
        return planes, freeforms
    owner = {patch.patch_id: patch for patch in freeforms}
    adjacency = np.asarray(mesh.face_adjacency, dtype=np.int64)
    angles = np.degrees(np.asarray(mesh.face_adjacency_angles, dtype=float))
    kept: list[PlanarPatch] = []
    grown: dict[str, list[np.ndarray]] = {}
    for plane in planes:
        faces = np.asarray(plane.face_indices, dtype=np.int64)
        if len(faces) > PLANAR_ISLAND_FACES:
            kept.append(plane)
            continue
        inside = np.isin(adjacency, faces)
        crossing = inside[:, 0] ^ inside[:, 1]
        if not np.any(crossing):
            kept.append(plane)
            continue
        outside = np.where(inside[crossing, 0], adjacency[crossing, 1], adjacency[crossing, 0])
        neighbours = set(face_patch_ids[outside].tolist())
        if (
            len(neighbours) != 1
            or next(iter(neighbours)) not in owner
            or float(np.max(angles[crossing])) >= FACETED_CREASE_DEGREES
        ):
            kept.append(plane)
            continue
        grown.setdefault(next(iter(neighbours)), []).append(faces)
    if not grown:
        return planes, freeforms
    merged: list[FreeformPatch] = []
    for patch in freeforms:
        extra = grown.get(patch.patch_id)
        if not extra:
            merged.append(patch)
            continue
        faces = np.unique(np.concatenate([patch.face_indices, *extra]))
        face_patch_ids[faces] = patch.patch_id
        merged.append(FreeformPatch(
            patch_id=patch.patch_id, face_indices=faces,
            vertex_indices=np.unique(mesh.faces[faces]),
            area=float(np.sum(mesh.area_faces[faces])),
            boundary_loops=_boundary_loops(mesh, faces),
        ))
    for index, plane in enumerate(kept, start=1):
        plane.patch_id = f"plane-{index:03d}"
        face_patch_ids[plane.face_indices] = plane.patch_id
    return kept, merged


def _disk_charts(mesh: object, face_indices: np.ndarray) -> list[np.ndarray] | None:
    """Cut a freeform region with several boundary loops into disk-like charts.

    A boundary-filled surface needs one closed boundary, but a loft's side is a
    tube with two loops, and a region around a planar island is an annulus.
    For each extra loop, cut along shortest mesh-edge paths from evenly spaced
    nodes of that loop to the longest loop. Four cuts per loop keep each chart
    to about a quarter turn. The charts share the cut polylines as edges.
    Returns None unless every chart ends with exactly one boundary loop.
    """

    faces = np.asarray(face_indices, dtype=np.int64)
    triangles = np.asarray(mesh.faces[faces], dtype=np.int64)
    edges = np.sort(
        np.vstack((triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]])), axis=1,
    )
    unique_edges, counts = np.unique(edges, axis=0, return_counts=True)
    loops = [np.asarray(chain, dtype=np.int64) for chain in _edge_chains(unique_edges[counts == 1])]
    if len(loops) < 2:
        return None
    nodes = np.unique(unique_edges)
    local = {int(node): index for index, node in enumerate(nodes)}
    first = np.asarray([local[int(a)] for a in unique_edges[:, 0]])
    second = np.asarray([local[int(b)] for b in unique_edges[:, 1]])
    lengths = np.linalg.norm(
        mesh.vertices[unique_edges[:, 0]] - mesh.vertices[unique_edges[:, 1]], axis=1,
    )
    graph = coo_matrix((lengths, (first, second)), shape=(len(nodes), len(nodes))).tocsr()
    loops.sort(key=len, reverse=True)
    outer = [local[int(node)] for node in loops[0]]
    _, predecessors, _ = dijkstra(
        graph, directed=False, indices=outer, min_only=True, return_predecessors=True,
    )
    cut: set[tuple[int, int]] = set()
    for loop in loops[1:]:
        picks = loop[np.linspace(0, len(loop), DISK_CHART_CUTS, endpoint=False, dtype=int)]
        for node in picks:
            current = local[int(node)]
            while predecessors[current] >= 0:
                previous = int(predecessors[current])
                a, b = int(nodes[current]), int(nodes[previous])
                cut.add((min(a, b), max(a, b)))
                current = previous
    if not cut:
        return None
    position = np.full(len(mesh.faces), -1, dtype=np.int64)
    position[faces] = np.arange(len(faces))
    adjacency = np.asarray(mesh.face_adjacency, dtype=np.int64)
    shared = np.sort(np.asarray(mesh.face_adjacency_edges, dtype=np.int64), axis=1)
    inside = (position[adjacency[:, 0]] >= 0) & (position[adjacency[:, 1]] >= 0)
    keep = inside & np.asarray([(int(a), int(b)) not in cut for a, b in shared])
    links = position[adjacency[keep]]
    component_graph = coo_matrix(
        (np.ones(len(links)), (links[:, 0], links[:, 1])), shape=(len(faces), len(faces)),
    )
    count, labels = connected_components(component_graph, directed=False)
    if count < 2:
        return None
    charts = [faces[labels == label] for label in range(count)]
    if any(len(_boundary_loops(mesh, chart)) != 1 for chart in charts):
        return None
    return charts


def _merge_smooth_freeforms(
    mesh: object,
    freeforms: list[FreeformPatch],
    face_patch_ids: np.ndarray,
) -> list[FreeformPatch]:
    """Join freeform fragments that meet across smooth edges into one region.

    Carving analytic surfaces and declining to promote lone triangles can
    leave one smooth freeform surface as many fragments. Fragments that share
    an edge with a dihedral angle under the smooth-region threshold join.
    """

    if len(freeforms) < 2:
        return freeforms
    owner = np.full(len(mesh.faces), -1, dtype=np.int64)
    for index, patch in enumerate(freeforms):
        owner[np.asarray(patch.face_indices, dtype=np.int64)] = index
    adjacency = np.asarray(mesh.face_adjacency, dtype=np.int64)
    angles = np.degrees(np.asarray(mesh.face_adjacency_angles, dtype=float))
    first, second = owner[adjacency[:, 0]], owner[adjacency[:, 1]]
    joins = (first >= 0) & (second >= 0) & (first != second) & (angles < SMOOTH_JOIN_DEGREES)
    if not np.any(joins):
        return freeforms
    graph = coo_matrix(
        (np.ones(int(np.count_nonzero(joins))), (first[joins], second[joins])),
        shape=(len(freeforms), len(freeforms)),
    )
    count, labels = connected_components(graph, directed=False)
    merged: list[FreeformPatch] = []
    for label in range(count):
        members = [freeforms[index] for index in np.flatnonzero(labels == label)]
        if len(members) == 1:
            merged.append(members[0])
            continue
        faces = np.unique(np.concatenate([patch.face_indices for patch in members]))
        merged.append(FreeformPatch(
            patch_id="pending", face_indices=faces,
            vertex_indices=np.unique(mesh.faces[faces]),
            area=float(np.sum(mesh.area_faces[faces])),
            boundary_loops=_boundary_loops(mesh, faces),
        ))
    for index, patch in enumerate(merged, start=1):
        patch.patch_id = f"freeform-{index:03d}"
        face_patch_ids[patch.face_indices] = patch.patch_id
    return merged


def _smoothly_embedded_triangle(mesh: object, face: int) -> bool:
    """Whether a lone triangle meets a neighbour at less than a sharp crease.

    Any single triangle is exactly planar, so on its own that says nothing.
    A one-triangle CAD face, such as the corner of a chamfered box, meets its
    neighbours at sharp creases; a triangle of a smoothly tessellated surface,
    even near a loft's corner seam, meets at least one at under 30 degrees.
    Shallow faceted corners, as on chamfered polygon prisms, are recovered by
    the faceted-region split instead.
    """

    adjacency = np.asarray(mesh.face_adjacency, dtype=np.int64)
    touching = np.any(adjacency == face, axis=1)
    angles = np.degrees(np.asarray(mesh.face_adjacency_angles, dtype=float)[touching])
    return bool(len(angles)) and float(np.min(angles)) < SMOOTH_JOIN_DEGREES


def _split_faceted_regions(
    mesh: object,
    regions: list[object],
    planar_patches: list[PlanarPatch],
    face_patch_ids: np.ndarray,
    tolerance: float,
) -> list[object]:
    """Split smooth regions that are really several planes into those planes.

    A polygonal prism with chamfered edges has shallow creases between its
    walls and chamfer strips, so the walls and strips join one smooth region
    and are fitted as an extrusion or left freeform. A coarsely tessellated
    curve looks similar, so the split needs all of: every coplanar chart passes
    the plane promotion gate, every crease between charts is at least 8
    degrees, and every crease separates charts whose areas differ at least
    twofold. Tessellation strips of one curve have nearly equal areas.
    """

    normals = np.asarray(mesh.face_normals, dtype=float)
    areas = np.asarray(mesh.area_faces, dtype=float)
    adjacency = np.asarray(mesh.face_adjacency, dtype=np.int64)
    angles = np.degrees(np.asarray(mesh.face_adjacency_angles, dtype=float))
    kept: list[object] = []
    for patch in regions:
        indices = np.asarray(patch.face_indices, dtype=np.int64)
        if len(indices) < 4:
            kept.append(patch)
            continue
        position = np.full(len(mesh.faces), -1, dtype=np.int64)
        position[indices] = np.arange(len(indices))
        inside = (position[adjacency[:, 0]] >= 0) & (position[adjacency[:, 1]] >= 0)
        pairs, pair_angles = position[adjacency[inside]], angles[inside]
        joined = pairs[pair_angles <= PLANE_PROMOTION_NORMAL_DEGREES]
        graph = coo_matrix(
            (np.ones(len(joined)), (joined[:, 0], joined[:, 1])),
            shape=(len(indices), len(indices)),
        )
        _, labels = connected_components(graph, directed=False)
        charts = {label: indices[labels == label] for label in np.unique(labels)}
        if len(charts) < 2:
            kept.append(patch)
            continue
        chart_area = {label: float(np.sum(areas[faces])) for label, faces in charts.items()}
        acceptable = all(
            _passes_plane_promotion_gate(mesh, faces, tolerance) for faces in charts.values()
        )
        if acceptable:
            for (first, second), angle in zip(pairs.tolist(), pair_angles.tolist(), strict=True):
                a, b = labels[first], labels[second]
                if a == b:
                    continue
                small, large = sorted((chart_area[a], chart_area[b]))
                if angle < FACETED_CREASE_DEGREES or large < FACETED_AREA_RATIO * small:
                    acceptable = False
                    break
        if not acceptable:
            kept.append(patch)
            continue
        for faces in charts.values():
            weights = areas[faces]
            normal = np.average(normals[faces], axis=0, weights=weights)
            normal /= max(float(np.linalg.norm(normal)), 1e-12)
            origin = np.average(
                np.asarray(mesh.triangles_center, dtype=float)[faces], axis=0, weights=weights,
            )
            nodes = np.asarray(mesh.vertices[np.unique(mesh.faces[faces])], dtype=float)
            rms_error, max_error = _fit_statistics((nodes - origin) @ normal)
            plane = _promoted_plane(
                mesh, faces, origin, normal, rms_error, max_error,
                f"plane-{len(planar_patches) + 1:03d}",
            )
            planar_patches.append(plane)
            face_patch_ids[faces] = plane.patch_id
    return kept


def _absorb_freeform_slivers(
    mesh: object,
    freeforms: list[FreeformPatch],
    cylinders: list[CylindricalPatch],
    planes: list[PlanarPatch],
    face_patch_ids: np.ndarray,
    tolerance: float,
    normal_tolerance_degrees: float,
) -> list[FreeformPatch]:
    """Absorb small freeform slivers that adjacent cylinders and planes explain.

    Where a fillet meets a plane tangentially, its last strips can survive as
    a small freeform patch. Each triangle may join a cylinder or plane it
    reaches (by a shared node, directly or through triangles already joined)
    when all three nodes lie on that surface within tolerance; for a plane its
    normal must also agree. A sliver is absorbed only if every triangle joins.
    """

    normals = np.asarray(mesh.face_normals, dtype=float)
    cos_limit = math.cos(math.radians(normal_tolerance_degrees))
    kept: list[FreeformPatch] = []
    touched: set[int] = set()
    for patch in freeforms:
        faces = np.asarray(patch.face_indices, dtype=np.int64).tolist()
        if not faces or len(faces) > FREEFORM_SLIVER_FACES:
            kept.append(patch)
            continue
        surfaces = [*cylinders, *planes]
        reach = {id(other): set(other.vertex_indices.tolist()) for other in surfaces}
        destinations: dict[int, object] = {}
        pending = list(faces)
        progress = True
        while pending and progress:
            progress = False
            for face in list(pending):
                nodes = mesh.faces[face]
                points = np.asarray(mesh.vertices[nodes], dtype=float)
                for other in surfaces:
                    if reach[id(other)].isdisjoint(nodes.tolist()):
                        continue
                    if isinstance(other, CylindricalPatch):
                        relative = points - other.origin
                        radial = relative - np.outer(relative @ other.axis, other.axis)
                        errors = np.abs(np.linalg.norm(radial, axis=1) - other.radius)
                        fits = bool(np.all(errors <= tolerance))
                    else:
                        errors = np.abs((points - other.origin) @ other.normal)
                        fits = bool(
                            np.all(errors <= tolerance)
                            and abs(float(normals[face] @ other.normal)) >= cos_limit
                        )
                    if fits:
                        destinations[face] = other
                        reach[id(other)].update(nodes.tolist())
                        pending.remove(face)
                        progress = True
                        break
        if pending:
            kept.append(patch)
            continue
        for face, other in destinations.items():
            other.face_indices = np.union1d(other.face_indices, [face])
            face_patch_ids[face] = other.patch_id
            touched.add(id(other))
    if not touched:
        return freeforms
    for patch in cylinders:
        if id(patch) in touched:
            _refresh_cylinder(mesh, patch)
    for index, plane in enumerate(planes):
        if id(plane) in touched:
            indices = np.asarray(plane.face_indices, dtype=np.int64)
            nodes = np.asarray(mesh.vertices[np.unique(mesh.faces[indices])], dtype=float)
            rms_error, max_error = _fit_statistics((nodes - plane.origin) @ plane.normal)
            planes[index] = _promoted_plane(
                mesh, indices, plane.origin, plane.normal, rms_error, max_error, plane.patch_id,
            )
    for index, patch in enumerate(kept, start=1):
        patch.patch_id = f"freeform-{index:03d}"
        face_patch_ids[patch.face_indices] = patch.patch_id
    return kept


def _release_flat_extrusions(
    mesh: object,
    extrusions: list[LinearExtrusionPatch],
    cylinders: list[CylindricalPatch],
    planar_patches: list[PlanarPatch],
    face_patch_ids: np.ndarray,
    tolerance: float,
) -> list[LinearExtrusionPatch]:
    """Return fillet strips grown into extrusions to their cylinders.

    A wall and the fillet that rounds its edge are tangent, so they can be
    grown as one extrusion whose profile is a line and an arc, and a short run
    of fillet strips can be left as an extrusion of its own. An extrusion all
    of whose faces fit adjacent cylinders joins them. Otherwise, when the
    faces coplanar with its largest face pass the plane promotion gate and
    hold most of its area, and every other face fits an adjacent cylinder,
    those faces move and the wall becomes a plane. Passes repeat, because one
    release can connect the next extrusion to its cylinder.
    """

    normals = np.asarray(mesh.face_normals, dtype=float)
    areas = np.asarray(mesh.area_faces, dtype=float)
    remaining = list(extrusions)
    received: set[int] = set()
    changed = True
    while changed:
        changed = False
        for patch in list(remaining):
            indices = np.asarray(patch.face_indices, dtype=np.int64)
            if len(indices) == 0:
                continue
            whole = _faces_onto_cylinders(mesh, indices.tolist(), cylinders, tolerance)
            flat = np.empty(0, dtype=np.int64)
            if whole is None:
                largest = indices[int(np.argmax(areas[indices]))]
                alignment = np.clip(normals[indices] @ normals[largest], -1.0, 1.0)
                coplanar = np.degrees(np.arccos(alignment)) <= PLANE_PROMOTION_NORMAL_DEGREES
                flat, rest = indices[coplanar], indices[~coplanar]
                if (
                    not len(rest)
                    or float(np.sum(areas[flat])) < 0.5 * patch.area
                    or not _passes_plane_promotion_gate(mesh, flat, tolerance)
                ):
                    continue
                whole = _faces_onto_cylinders(mesh, rest.tolist(), cylinders, tolerance)
                if whole is None:
                    continue
            for face, other in whole.items():
                other.face_indices = np.union1d(other.face_indices, [face])
                other.vertex_indices = np.unique(mesh.faces[other.face_indices])
                face_patch_ids[face] = other.patch_id
                received.add(id(other))
            if len(flat):
                weights = areas[flat]
                normal = np.average(normals[flat], axis=0, weights=weights)
                normal /= max(float(np.linalg.norm(normal)), 1e-12)
                origin = np.average(
                    np.asarray(mesh.triangles_center, dtype=float)[flat], axis=0,
                    weights=weights,
                )
                nodes = np.asarray(mesh.vertices[np.unique(mesh.faces[flat])], dtype=float)
                rms_error, max_error = _fit_statistics((nodes - origin) @ normal)
                plane = _promoted_plane(
                    mesh, flat, origin, normal, rms_error, max_error,
                    f"plane-{len(planar_patches) + 1:03d}",
                )
                planar_patches.append(plane)
                face_patch_ids[flat] = plane.patch_id
            remaining.remove(patch)
            changed = True
    for patch in cylinders:
        if id(patch) in received:
            if isinstance(patch, CylindricalPatch):
                _refresh_cylinder(mesh, patch)
            else:
                patch.vertex_indices = np.unique(mesh.faces[patch.face_indices])
                patch.area = float(np.sum(mesh.area_faces[patch.face_indices]))
                patch.boundary_loops = _boundary_loops(mesh, patch.face_indices)
                nodes = np.asarray(mesh.vertices[patch.vertex_indices], dtype=float)
                axial = (nodes - patch.apex) @ patch.axis
                patch.start, patch.end = float(np.min(axial)), float(np.max(axial))
    return remaining


MERGE_NODE_FACTOR = 0.25


def _merge_coaxial_cylinders(
    data: MeshData,
    cylinders: list[CylindricalPatch],
    planes: list[PlanarPatch],
    face_patch_ids: np.ndarray,
    tolerance: float,
    normal_tolerance_degrees: float,
) -> list[CylindricalPatch]:
    """Merge a cylinder piece into an adjacent piece of the same cylinder.

    The smaller piece joins the larger when they share a node, their radii and
    axis lines agree within tolerance, and every node of the smaller piece lies
    on the larger piece's cylinder within a quarter of the tolerance. The
    larger piece's cylinder is kept exactly: trims tangent to adjacent planes
    are ill-conditioned, and refitting the union, even with the axis snapped
    into those planes, measurably broke them. Identifiers stay dense.
    """

    mesh = data.mesh
    cylinders = list(cylinders)
    changed = False
    merged = True
    while merged:
        merged = False
        nodes = [set(patch.vertex_indices.tolist()) for patch in cylinders]
        for first in range(len(cylinders)):
            for second in range(first + 1, len(cylinders)):
                a, b = cylinders[first], cylinders[second]
                if nodes[first].isdisjoint(nodes[second]):
                    continue
                if abs(a.radius - b.radius) > tolerance or abs(float(a.axis @ b.axis)) < 0.9998:
                    continue
                keep, other = (a, b) if a.area >= b.area else (b, a)
                offset = other.origin - keep.origin
                if np.linalg.norm(offset - (offset @ keep.axis) * keep.axis) > tolerance:
                    continue
                points = np.asarray(mesh.vertices[other.vertex_indices], dtype=float)
                if np.any(_node_errors(keep, points) > tolerance * MERGE_NODE_FACTOR):
                    continue
                keep.face_indices = np.union1d(keep.face_indices, other.face_indices)
                _refresh_cylinder(mesh, keep)
                face_patch_ids[keep.face_indices] = keep.patch_id
                cylinders.remove(other)
                merged = changed = True
                break
            if merged:
                break
    if changed:
        for index, patch in enumerate(cylinders, start=1):
            patch.patch_id = f"cylinder-{index:03d}"
            face_patch_ids[patch.face_indices] = patch.patch_id
    return cylinders

def _release_flat_cylinders(
    mesh: object,
    cylinders: list[CylindricalPatch],
    planar_patches: list[PlanarPatch],
    face_patch_ids: np.ndarray,
    tolerance: float,
) -> list[CylindricalPatch]:
    """Turn cylinders that are really a flat wall plus fillet slivers into planes.

    The flat part, every face coplanar with the cylinder's largest face, must
    pass the plane promotion gate and hold nearly all of the area. Every other
    face must fit, by all three nodes, a different cylinder that shares a node
    with it; those faces move there. Otherwise the cylinder is kept unchanged.
    Released walls are appended to ``planar_patches``.
    """

    normals = np.asarray(mesh.face_normals, dtype=float)
    areas = np.asarray(mesh.area_faces, dtype=float)
    released_ids: set[int] = set()
    received: set[int] = set()
    for patch in cylinders:
        indices = np.asarray(patch.face_indices, dtype=np.int64)
        if len(indices) == 0 or patch.radius < 20 * max(math.sqrt(patch.area), tolerance):
            continue
        largest = indices[int(np.argmax(areas[indices]))]
        alignment = np.clip(normals[indices] @ normals[largest], -1.0, 1.0)
        coplanar = np.degrees(np.arccos(alignment)) <= PLANE_PROMOTION_NORMAL_DEGREES
        flat, rest = indices[coplanar], indices[~coplanar]
        if (
            float(np.sum(areas[flat])) < 0.95 * patch.area
            or not _passes_plane_promotion_gate(mesh, flat, tolerance)
        ):
            continue
        destinations: dict[int, CylindricalPatch] = {}
        for face in rest.tolist():
            nodes = mesh.faces[face]
            points = np.asarray(mesh.vertices[nodes], dtype=float)
            for other in cylinders:
                if other is patch or id(other) in released_ids:
                    continue
                if not np.isin(nodes, other.vertex_indices).any():
                    continue
                relative = points - other.origin
                radial = relative - np.outer(relative @ other.axis, other.axis)
                if np.all(np.abs(np.linalg.norm(radial, axis=1) - other.radius) <= tolerance):
                    destinations[face] = other
                    break
            else:
                break
        if len(destinations) != len(rest):
            continue
        for face, other in destinations.items():
            other.face_indices = np.union1d(other.face_indices, [face])
            face_patch_ids[face] = other.patch_id
            received.add(id(other))
        released_ids.add(id(patch))
        weights = areas[flat]
        normal = np.average(normals[flat], axis=0, weights=weights)
        normal /= max(float(np.linalg.norm(normal)), 1e-12)
        origin = np.average(
            np.asarray(mesh.triangles_center, dtype=float)[flat], axis=0, weights=weights,
        )
        nodes = np.asarray(mesh.vertices[np.unique(mesh.faces[flat])], dtype=float)
        rms_error, max_error = _fit_statistics((nodes - origin) @ normal)
        plane = _promoted_plane(
            mesh, flat, origin, normal, rms_error, max_error,
            f"plane-{len(planar_patches) + 1:03d}",
        )
        planar_patches.append(plane)
        face_patch_ids[flat] = plane.patch_id
    if not released_ids:
        return cylinders
    kept = [patch for patch in cylinders if id(patch) not in released_ids]
    for patch in kept:
        if id(patch) in received:
            patch.vertex_indices = np.unique(mesh.faces[patch.face_indices])
            patch.area = float(np.sum(areas[patch.face_indices]))
            patch.boundary_loops = _boundary_loops(mesh, patch.face_indices)
            nodes = np.asarray(mesh.vertices[patch.vertex_indices], dtype=float)
            axial = (nodes - patch.origin) @ patch.axis
            patch.start, patch.end = float(np.min(axial)), float(np.max(axial))
    # Later stages name new cylinders by count, so keep the numbering dense.
    for index, patch in enumerate(kept, start=1):
        patch.patch_id = f"cylinder-{index:03d}"
        face_patch_ids[patch.face_indices] = patch.patch_id
    return kept


def _is_exactly_planar(mesh: object, face_indices: np.ndarray, tolerance: float) -> bool:
    """Every node of the faces lies within ``tolerance`` of one plane."""

    if len(face_indices) == 0:
        return False
    points = np.asarray(mesh.vertices[np.unique(mesh.faces[face_indices])], dtype=float)
    if len(points) < 3:
        return False
    centered = points - points.mean(axis=0)
    normal = np.linalg.svd(centered, full_matrices=False)[2][-1]
    return bool(np.max(np.abs(centered @ normal)) <= tolerance)



def _settle_tangent_sphere_cylinder_ownership(
    mesh: object,
    spheres: list[SphericalPatch],
    cylinders: list[CylindricalPatch],
    face_patch_ids: np.ndarray,
    tolerance: float,
) -> None:
    """Move triangles across tangent sphere/cylinder junctions to the right support.

    A fillet cylinder and a corner sphere of the same radius, with the axis
    through the sphere's centre, are tangent along the circle in the plane
    through the centre normal to the axis. Near that circle each surface also
    fits the other's triangles within tolerance, so region growing can leave
    the mesh boundary meandering past it. Triangles on the wrong side of that
    plane, whose nodes all lie on the other support, change owner, so the mesh
    boundary matches the exact shared circle.
    """

    centers = np.asarray(mesh.triangles_center, dtype=float)
    changed: set[int] = set()
    for sphere in spheres:
        for cylinder in cylinders:
            if abs(sphere.radius - cylinder.radius) > tolerance:
                continue
            offset = sphere.center - cylinder.origin
            if np.linalg.norm(offset - (offset @ cylinder.axis) * cylinder.axis) > tolerance:
                continue
            axial = (centers[cylinder.face_indices] - sphere.center) @ cylinder.axis
            if not len(axial):
                continue
            # Unit normal of the junction plane, pointing into the sphere side.
            # Weight by area: misowned junction triangles are small and can be
            # most of the count, which would put a plain median on the wrong side.
            weights = np.asarray(mesh.area_faces[cylinder.face_indices], dtype=float)
            toward = -cylinder.axis if float(axial @ weights) > 0 else cylinder.axis
            margin = tolerance * 0.01
            moves = []
            for source, target, beyond in ((cylinder, sphere, 1.0), (sphere, cylinder, -1.0)):
                faces = np.asarray(source.face_indices, dtype=np.int64)
                side = beyond * ((centers[faces] - sphere.center) @ toward) > margin
                candidates = faces[side]
                if not len(candidates):
                    moves.append(np.empty(0, dtype=np.int64))
                    continue
                points = np.asarray(mesh.vertices[mesh.faces[candidates]], dtype=float)
                if target is sphere:
                    error = np.abs(np.linalg.norm(points - sphere.center, axis=2) - sphere.radius)
                else:
                    relative = points - cylinder.origin
                    radial = relative - (relative @ cylinder.axis)[..., None] * cylinder.axis
                    error = np.abs(np.linalg.norm(radial, axis=2) - cylinder.radius)
                moves.append(candidates[np.all(error <= tolerance, axis=1)])
            to_sphere, to_cylinder = moves
            if not len(to_sphere) and not len(to_cylinder):
                continue
            cylinder.face_indices = np.union1d(
                np.setdiff1d(cylinder.face_indices, to_sphere), to_cylinder,
            )
            sphere.face_indices = np.union1d(
                np.setdiff1d(sphere.face_indices, to_cylinder), to_sphere,
            )
            face_patch_ids[to_sphere] = sphere.patch_id
            face_patch_ids[to_cylinder] = cylinder.patch_id
            changed.update((id(sphere), id(cylinder)))
    for patch in (*spheres, *cylinders):
        if id(patch) not in changed:
            continue
        patch.vertex_indices = np.unique(mesh.faces[patch.face_indices])
        patch.area = float(np.sum(mesh.area_faces[patch.face_indices]))
        patch.boundary_loops = _boundary_loops(mesh, patch.face_indices)
        if isinstance(patch, CylindricalPatch):
            axial = (
                np.asarray(mesh.vertices[patch.vertex_indices], dtype=float) - patch.origin
            ) @ patch.axis
            patch.start, patch.end = float(np.min(axial)), float(np.max(axial))


def _next_patch_index(face_patch_ids: np.ndarray, kind: str) -> int:
    """One more than the largest ``kind-NNN`` identifier already assigned."""

    prefix = f"{kind}-"
    used = [
        int(identifier[len(prefix):])
        for identifier in set(face_patch_ids.tolist())
        if isinstance(identifier, str) and identifier.startswith(prefix)
        and identifier[len(prefix):].isdigit()
    ]
    return max(used, default=0) + 1


def _make_analytic_patch(
    mesh: object,
    fit: _AnalyticFit,
    face_indices: np.ndarray,
    index: int,
) -> CylindricalPatch | ConicalPatch | SphericalPatch | ToroidalPatch:
    common = {
        "face_indices": face_indices,
        "vertex_indices": np.unique(mesh.faces[face_indices]),
        "area": float(np.sum(mesh.area_faces[face_indices])),
        "boundary_loops": _boundary_loops(mesh, face_indices),
        "rms_error": fit.rms_error,
        "max_error": fit.max_error,
        "normal_error_degrees": fit.normal_error_degrees,
    }
    parameters = fit.parameters
    if fit.kind == "cylinder":
        return CylindricalPatch(
            patch_id=f"cylinder-{index:03d}",
            origin=np.asarray(parameters["origin"], dtype=float),
            axis=np.asarray(parameters["axis"], dtype=float),
            radius=float(parameters["radius"]),
            start=float(parameters["start"]),
            end=float(parameters["end"]),
            **common,
        )
    if fit.kind == "cone":
        return ConicalPatch(
            patch_id=f"cone-{index:03d}",
            apex=np.asarray(parameters["apex"], dtype=float),
            axis=np.asarray(parameters["axis"], dtype=float),
            semi_angle=float(parameters["semi_angle"]),
            start=float(parameters["start"]),
            end=float(parameters["end"]),
            **common,
        )
    if fit.kind == "sphere":
        return SphericalPatch(
            patch_id=f"sphere-{index:03d}",
            center=np.asarray(parameters["center"], dtype=float),
            radius=float(parameters["radius"]),
            **common,
        )
    return ToroidalPatch(
        patch_id=f"torus-{index:03d}",
        center=np.asarray(parameters["center"], dtype=float),
        axis=np.asarray(parameters["axis"], dtype=float),
        major_radius=float(parameters["major_radius"]),
        minor_radius=float(parameters["minor_radius"]),
        **common,
    )


def _merge_adjacent_torus_patches(
    data: MeshData,
    patches: list[ToroidalPatch],
    distance_tolerance: float,
    normal_tolerance_degrees: float,
) -> tuple[list[ToroidalPatch], list[np.ndarray]]:
    """Refit split pieces of one torus and return rejected boundary faces."""

    mesh = data.mesh
    working = list(patches)
    rejected: list[np.ndarray] = []
    while len(working) >= 2:
        owner = np.full(len(mesh.faces), -1, dtype=np.int32)
        for index, patch in enumerate(working):
            owner[patch.face_indices] = index
        rows = np.asarray(mesh.face_adjacency, dtype=np.int64).reshape((-1, 2))
        first_owners, second_owners = owner[rows[:, 0]], owner[rows[:, 1]]
        touching = (first_owners >= 0) & (second_owners >= 0) & (first_owners != second_owners)
        adjacent_pairs: set[tuple[int, int]] = set(zip(
            np.minimum(first_owners, second_owners)[touching].tolist(),
            np.maximum(first_owners, second_owners)[touching].tolist(),
            strict=True,
        ))
        merged = False
        for first_index, second_index in sorted(adjacent_pairs):
            first = working[first_index]
            second = working[second_index]
            if abs(first.minor_radius - second.minor_radius) > distance_tolerance * 2:
                continue
            union = np.unique(
                np.r_[first.face_indices, second.face_indices]
            ).astype(np.int64)
            fit = _fit_component(
                data,
                union,
                distance_tolerance,
                normal_tolerance_degrees,
                torus_max_nfev=180,
                allowed_kinds=("torus",),
            )
            if fit is None:
                continue
            confirmed = _analytic_inlier_faces(
                fit,
                mesh,
                union,
                distance_tolerance,
                normal_tolerance_degrees,
            )
            confirmed_set = set(int(value) for value in confirmed)
            fractions = [
                sum(int(value) in confirmed_set for value in patch.face_indices)
                / len(patch.face_indices)
                for patch in (first, second)
            ]
            if min(fractions) < 0.95:
                continue
            available = np.zeros(len(mesh.faces), dtype=bool)
            available[confirmed] = True
            components = _smooth_components(mesh, available, 30.0)
            if not components:
                continue
            component = max(components, key=len)
            if len(component) < len(union) * 0.95:
                continue
            leftover = np.setdiff1d(union, component, assume_unique=False)
            if len(leftover):
                leftover_mask = np.zeros(len(mesh.faces), dtype=bool)
                leftover_mask[leftover] = True
                rejected.extend(_smooth_components(mesh, leftover_mask, 30.0))
            merged_patch = _make_analytic_patch(mesh, fit, component, 1)
            working = [
                patch
                for index, patch in enumerate(working)
                if index not in {first_index, second_index}
            ]
            working.append(merged_patch)
            merged = True
            break
        if not merged:
            break
    working.sort(key=lambda patch: -patch.area)
    for index, patch in enumerate(working, start=1):
        patch.patch_id = f"torus-{index:03d}"
    return working, rejected


def _cyclic_true_runs(mask: np.ndarray) -> list[np.ndarray]:
    """Return every maximal true run in a cyclic point mask."""

    mask = np.asarray(mask, dtype=bool)
    selected = np.flatnonzero(mask)
    if len(selected) == 0:
        return []
    if len(selected) == len(mask):
        return [np.arange(len(mask), dtype=np.int64)]
    runs = [
        np.asarray(run, dtype=np.int64)
        for run in np.split(selected, np.flatnonzero(np.diff(selected) > 1) + 1)
        if len(run) > 0
    ]
    if len(runs) > 1 and mask[0] and mask[-1]:
        joined = np.r_[runs[-1], runs[0]]
        runs = [joined, *runs[1:-1]]
    return runs


def _regularize_analytic_labels(
    mesh: object,
    face_patch_ids: np.ndarray,
    patches: list[SurfacePatch],
    distance_tolerance: float,
    normal_tolerance_degrees: float,
) -> np.ndarray:
    """Remove fit-threshold checkerboards along tangent analytic boundaries."""

    supported = {
        patch.patch_id: patch
        for patch in patches
        if isinstance(patch, (PlanarPatch, CylindricalPatch, ToroidalPatch))
    }
    if not supported:
        return face_patch_ids
    adjacency = np.asarray(mesh.face_adjacency, dtype=np.int64)
    neighbors: list[list[int]] = [[] for _ in range(len(mesh.faces))]
    for raw_first, raw_second in adjacency:
        first, second = int(raw_first), int(raw_second)
        neighbors[first].append(second)
        neighbors[second].append(first)
    labels = np.asarray(face_patch_ids, dtype=object).copy()

    def fit_energy(face_index: int, patch: SurfacePatch) -> float:
        points = np.asarray(mesh.vertices[mesh.faces[face_index]], dtype=float)
        center = np.asarray(mesh.triangles_center[face_index], dtype=float)
        normal = np.asarray(mesh.face_normals[face_index], dtype=float)
        if isinstance(patch, PlanarPatch):
            errors = np.abs((points - patch.origin) @ patch.normal)
            expected = patch.normal
        elif isinstance(patch, CylindricalPatch):
            relative = points - patch.origin
            axial = relative @ patch.axis
            radial = relative - np.outer(axial, patch.axis)
            errors = np.abs(np.linalg.norm(radial, axis=1) - patch.radius)
            center_relative = center - patch.origin
            center_radial = center_relative - patch.axis * float(
                center_relative @ patch.axis
            )
            expected = center_radial / max(float(np.linalg.norm(center_radial)), 1e-15)
        else:
            relative = points - patch.center
            axial = relative @ patch.axis
            radial_vectors = relative - np.outer(axial, patch.axis)
            radial = np.linalg.norm(radial_vectors, axis=1)
            errors = np.abs(
                np.hypot(radial - patch.major_radius, axial) - patch.minor_radius
            )
            center_relative = center - patch.center
            center_axial = float(center_relative @ patch.axis)
            center_planar = center_relative - center_axial * patch.axis
            center_planar /= max(float(np.linalg.norm(center_planar)), 1e-15)
            ring = patch.center + patch.major_radius * center_planar
            expected = center - ring
            expected /= max(float(np.linalg.norm(expected)), 1e-15)
        maximum_error = float(np.max(errors))
        alignment = abs(float(normal @ expected))
        angle = math.degrees(math.acos(float(np.clip(alignment, -1.0, 1.0))))
        if maximum_error > distance_tolerance * 3 or angle > normal_tolerance_degrees * 2:
            return math.inf
        return maximum_error / distance_tolerance + 0.25 * angle / max(
            normal_tolerance_degrees,
            1e-9,
        )

    for _ in range(3):
        changed = 0
        updated = labels.copy()
        differing = labels[adjacency[:, 0]] != labels[adjacency[:, 1]]
        boundary_faces = np.unique(adjacency[differing])
        for raw_face_index in boundary_faces:
            face_index = int(raw_face_index)
            adjacent = neighbors[face_index]
            candidate_ids = {
                str(labels[face_index]),
                *(str(labels[value]) for value in adjacent),
            }
            candidate_ids.intersection_update(supported)
            if len(candidate_ids) < 2:
                continue
            energies: list[tuple[float, str]] = []
            for patch_id in candidate_ids:
                unary = fit_energy(face_index, supported[patch_id])
                if not math.isfinite(unary):
                    continue
                disagreement = sum(labels[value] != patch_id for value in adjacent)
                energies.append((unary + 0.45 * disagreement, patch_id))
            if not energies:
                continue
            current_id = str(labels[face_index])
            current = next(
                (energy for energy, patch_id in energies if patch_id == current_id),
                math.inf,
            )
            best_energy, best_id = min(energies)
            if best_id != current_id and best_energy + 0.15 < current:
                updated[face_index] = best_id
                changed += 1
        labels = updated
        if changed == 0:
            break
    return labels


def _refresh_planar_patch_geometry(mesh: object, patch: PlanarPatch) -> None:
    patch.x_direction, patch.y_direction = _plane_basis(patch.normal)
    patch.boundary_loops_3d = _boundary_loops(mesh, patch.face_indices)
    patch.boundary_loops = [
        np.column_stack(
            (
                (loop - patch.origin) @ patch.x_direction,
                (loop - patch.origin) @ patch.y_direction,
            )
        )
        for loop in patch.boundary_loops_3d
    ]
    polygons = [
        Polygon(loop).buffer(0)
        for loop in patch.boundary_loops
        if len(loop) >= 4 and Polygon(loop).area > 0
    ]
    patch.polygon = max(polygons, key=lambda polygon: polygon.area) if polygons else None


def _regularize_plane_relations(
    mesh: object,
    patches: list[PlanarPatch],
    distance_tolerance: float,
    normal_tolerance_degrees: float,
) -> int:
    """Perfect high-confidence plane relations without decimal rounding.

    Parallel and perpendicular normals are made exact only if every supporting
    mesh node remains inside the reconstruction tolerance.  Repeated offsets
    are snapped with bounded rational ratios (for example, exactly 1/3), never
    by rounding their decimal coefficients.
    """

    if len(patches) < 2:
        return 0
    relation_angle = math.radians(
        min(0.75, max(0.1, normal_tolerance_degrees * 0.1))
    )
    relation_fit_tolerance = max(distance_tolerance * 0.1, 1e-8)
    parent = list(range(len(patches)))

    def root(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    def join(first: int, second: int) -> None:
        first_root, second_root = root(first), root(second)
        if first_root != second_root:
            parent[second_root] = first_root

    for first in range(len(patches)):
        for second in range(first + 1, len(patches)):
            alignment = abs(float(patches[first].normal @ patches[second].normal))
            if math.acos(float(np.clip(alignment, -1.0, 1.0))) <= relation_angle:
                join(first, second)
    groups: list[list[int]] = []
    for group_root in sorted({root(index) for index in range(len(patches))}):
        groups.append(
            [index for index in range(len(patches)) if root(index) == group_root]
        )

    relation_count = 0

    def apply_direction(indices: list[int], direction: np.ndarray) -> bool:
        proposals: list[tuple[PlanarPatch, np.ndarray, np.ndarray, float, float]] = []
        direction = _canonical_direction(direction)
        for index in indices:
            patch = patches[index]
            normal = direction if float(direction @ patch.normal) >= 0 else -direction
            points = np.asarray(mesh.vertices[patch.vertex_indices], dtype=float)
            offset = float(np.median(points @ normal))
            errors = np.abs(points @ normal - offset)
            maximum = float(np.max(errors))
            if maximum > relation_fit_tolerance:
                return False
            origin = patch.origin + normal * (offset - float(patch.origin @ normal))
            proposals.append(
                (
                    patch,
                    normal,
                    origin,
                    float(np.sqrt(np.mean(errors**2))),
                    maximum,
                )
            )
        for patch, normal, origin, rms_error, max_error in proposals:
            patch.normal = normal
            patch.origin = origin
            patch.rms_error = rms_error
            patch.max_error = max_error
            _refresh_planar_patch_geometry(mesh, patch)
        return True

    # Area weighting prevents a tiny chamfer from rotating a primary datum.
    for indices in groups:
        if len(indices) < 2:
            continue
        covariance = sum(
            patch.area * np.outer(patch.normal, patch.normal)
            for patch in (patches[index] for index in indices)
        )
        _, vectors = np.linalg.eigh(covariance)
        if apply_direction(indices, vectors[:, -1]):
            relation_count += len(indices) - 1

    # Orthogonalize the less-supported direction against the stronger datum.
    group_areas = [sum(patches[index].area for index in indices) for indices in groups]
    for first in range(len(groups)):
        first_normal = patches[groups[first][0]].normal
        for second in range(first + 1, len(groups)):
            second_normal = patches[groups[second][0]].normal
            dot = float(first_normal @ second_normal)
            if abs(dot) > math.sin(relation_angle):
                continue
            fixed, moving = (
                (first, second)
                if group_areas[first] >= group_areas[second]
                else (second, first)
            )
            fixed_normal = patches[groups[fixed][0]].normal
            moving_normal = patches[groups[moving][0]].normal
            candidate = moving_normal - fixed_normal * float(
                moving_normal @ fixed_normal
            )
            if np.linalg.norm(candidate) <= 1e-12:
                continue
            if apply_direction(groups[moving], candidate):
                relation_count += 1

    # Preserve ratios such as one third exactly, but only when the inferred
    # move is tiny relative to both the fitting tolerance and total span.
    for indices in groups:
        if len(indices) < 3:
            continue
        normal = patches[indices[0]].normal
        ordered = sorted(indices, key=lambda index: float(patches[index].origin @ normal))
        low = float(patches[ordered[0]].origin @ normal)
        high = float(patches[ordered[-1]].origin @ normal)
        span = high - low
        if span <= distance_tolerance * 10:
            continue
        movement_limit = min(distance_tolerance * 0.05, span * 1e-4)
        for index in ordered[1:-1]:
            patch = patches[index]
            current = float(patch.origin @ normal)
            ratio = (current - low) / span
            rational = Fraction(ratio).limit_denominator(12)
            target = low + span * (rational.numerator / rational.denominator)
            movement = target - current
            if abs(movement) > movement_limit:
                continue
            points = np.asarray(mesh.vertices[patch.vertex_indices], dtype=float)
            errors = np.abs(points @ normal - target)
            if float(np.max(errors)) > relation_fit_tolerance:
                continue
            patch.origin = patch.origin + normal * movement
            patch.rms_error = float(np.sqrt(np.mean(errors**2)))
            patch.max_error = float(np.max(errors))
            _refresh_planar_patch_geometry(mesh, patch)
            relation_count += 1
    return relation_count


def _regularize_axis_relations(
    mesh: object,
    planes: list[PlanarPatch],
    patches: list[CylindricalPatch | ConicalPatch | ToroidalPatch],
    distance_tolerance: float,
    normal_tolerance_degrees: float,
) -> int:
    """Snap near-parallel primitive axes to validated datum directions.

    Independent least-squares fits can leave nominally coaxial holes and
    chamfers a few millionths of a radian apart. Those tiny discrepancies are
    geometrically harmless but create different p-curves at their shared
    circles. A direction is made exact only when every supporting node remains
    well inside the fitting tolerance after the change.
    """

    if not planes or not patches:
        return 0
    relation_angle = math.radians(
        min(0.25, max(0.05, normal_tolerance_degrees * 0.05))
    )
    fit_limit = max(distance_tolerance * 0.1, 1e-8)
    datum_directions = [
        _canonical_direction(np.asarray(plane.normal, dtype=float))
        for plane in planes
    ]
    changed = 0
    for patch in patches:
        current = _canonical_direction(np.asarray(patch.axis, dtype=float))
        candidate = max(
            datum_directions,
            key=lambda direction: abs(float(direction @ current)),
        )
        alignment = abs(float(candidate @ current))
        angular_difference = math.acos(float(np.clip(alignment, -1.0, 1.0)))
        candidate = candidate if float(candidate @ patch.axis) >= 0 else -candidate
        points = np.asarray(mesh.vertices[patch.vertex_indices], dtype=float)
        if isinstance(patch, ConicalPatch) and angular_difference <= math.radians(2.0):
            # A narrow cone sector is poorly conditioned for an unconstrained
            # axis fit. Refit it against a nearby planar datum, then prefer a
            # simple rational semi-angle only when the complete node field
            # independently validates that relation.
            first, second = _plane_basis(candidate)
            u, v, z = points @ first, points @ second, points @ candidate
            initial = np.asarray(
                [
                    float(patch.apex @ first),
                    float(patch.apex @ second),
                    float(patch.apex @ candidate),
                    math.log(max(math.tan(patch.semi_angle), 0.005)),
                ]
            )

            def cone_residual(
                parameters: np.ndarray,
                local_u: np.ndarray = u,
                local_v: np.ndarray = v,
                local_z: np.ndarray = z,
            ) -> np.ndarray:
                center_u, center_v, apex_z, log_tangent = parameters
                tangent = math.exp(float(log_tangent))
                return np.hypot(local_u - center_u, local_v - center_v) - np.abs(
                    local_z - apex_z
                ) * tangent

            relation = least_squares(
                cone_residual,
                initial,
                loss="soft_l1",
                f_scale=distance_tolerance,
                max_nfev=120,
            )
            if relation.success:
                center_u, center_v, apex_z, log_tangent = relation.x
                tangent = math.exp(float(log_tangent))
                fitted_angle = math.atan(tangent)
                rational = Fraction(fitted_angle / math.pi).limit_denominator(24)
                rational_angle = math.pi * rational.numerator / rational.denominator
                if (
                    math.radians(0.5) <= rational_angle <= math.radians(87.0)
                    and abs(rational_angle - fitted_angle) <= math.radians(0.05)
                ):
                    fixed_tangent = math.tan(rational_angle)

                    def fixed_angle_residual(
                        parameters: np.ndarray,
                        local_u: np.ndarray = u,
                        local_v: np.ndarray = v,
                        local_z: np.ndarray = z,
                        local_tangent: float = fixed_tangent,
                    ) -> np.ndarray:
                        fixed_u, fixed_v, fixed_apex_z = parameters
                        return np.hypot(local_u - fixed_u, local_v - fixed_v) - np.abs(
                            local_z - fixed_apex_z
                        ) * local_tangent

                    fixed = least_squares(
                        fixed_angle_residual,
                        np.asarray([center_u, center_v, apex_z]),
                        loss="soft_l1",
                        # Once a datum axis and rational angle are selected,
                        # estimate their location from the high-consensus node
                        # field instead of letting a handful of chart-boundary
                        # outliers move a nominally tangent surface.
                        f_scale=max(distance_tolerance * 1e-5, 1e-9),
                        max_nfev=80,
                    )
                    if fixed.success:
                        center_u, center_v, apex_z = fixed.x
                        tangent = fixed_tangent
                        fitted_angle = rational_angle
                signed_errors = np.hypot(u - center_u, v - center_v) - np.abs(
                    z - apex_z
                ) * tangent
                rms_error, max_error = _fit_statistics(signed_errors)
                centers = np.asarray(mesh.triangles_center[patch.face_indices], dtype=float)
                normals = np.asarray(mesh.face_normals[patch.face_indices], dtype=float)
                center_line = center_u * first + center_v * second
                center_radial = (
                    centers
                    - np.outer(centers @ candidate, candidate)
                    - center_line
                )
                radial_lengths = np.linalg.norm(center_radial, axis=1)
                radial_unit = center_radial / np.maximum(
                    radial_lengths[:, None],
                    1e-15,
                )
                side = np.sign(centers @ candidate - apex_z)
                expected = radial_unit - side[:, None] * tangent * candidate
                expected /= np.maximum(np.linalg.norm(expected, axis=1)[:, None], 1e-15)
                normal_error = _normal_error_degrees(normals, expected)
                if (
                    max_error <= fit_limit
                    and rms_error <= fit_limit * 0.5
                    and normal_error <= normal_tolerance_degrees
                ):
                    patch.apex = center_line + candidate * apex_z
                    patch.axis = candidate
                    patch.semi_angle = fitted_angle
                    axial = (points - patch.apex) @ candidate
                    patch.start, patch.end = float(np.min(axial)), float(np.max(axial))
                    patch.rms_error = rms_error
                    patch.max_error = max_error
                    patch.normal_error_degrees = normal_error
                    changed += 1
                    continue
        if angular_difference > relation_angle:
            continue
        if isinstance(patch, CylindricalPatch):
            relative = points - patch.origin
            axial = relative @ candidate
            radial = relative - np.outer(axial, candidate)
            errors = np.abs(np.linalg.norm(radial, axis=1) - patch.radius)
        elif isinstance(patch, ConicalPatch):
            relative = points - patch.apex
            axial = relative @ candidate
            radial = relative - np.outer(axial, candidate)
            errors = np.abs(
                np.linalg.norm(radial, axis=1)
                - np.abs(axial) * math.tan(patch.semi_angle)
            )
        else:
            errors = np.abs(
                _torus_errors(
                    points,
                    patch.center,
                    candidate,
                    patch.major_radius,
                    patch.minor_radius,
                )
            )
        rms_error, max_error = _fit_statistics(errors)
        if max_error > fit_limit or rms_error > fit_limit * 0.5:
            continue
        patch.axis = candidate
        patch.rms_error = rms_error
        patch.max_error = max_error
        if isinstance(patch, CylindricalPatch):
            axial = (points - patch.origin) @ candidate
            patch.start, patch.end = float(np.min(axial)), float(np.max(axial))
        changed += 1
    return changed


def _same_cylinder_support(first: CylindricalPatch, second: CylindricalPatch) -> bool:
    """Compare infinite supports at floating-point precision, not fit tolerance."""
    values = np.r_[first.origin, first.axis, first.radius,
                   second.origin, second.axis, second.radius]
    if not np.all(np.isfinite(values)):
        return False
    first_length, second_length = np.linalg.norm(first.axis), np.linalg.norm(second.axis)
    if min(first_length, second_length) <= 0:
        return False
    first_axis, second_axis = first.axis / first_length, second.axis / second_length
    angular_precision = np.finfo(float).eps * 64
    position_scale = max(1.0, np.linalg.norm(first.origin), np.linalg.norm(second.origin))
    position_precision = np.finfo(float).eps * position_scale * 64
    radius_precision = np.finfo(float).eps * max(1.0, first.radius, second.radius) * 64
    delta = second.origin - first.origin
    offset = delta - np.dot(delta, first_axis) * first_axis
    return bool(
        np.linalg.norm(np.cross(first_axis, second_axis)) <= angular_precision
        and np.linalg.norm(offset) <= position_precision
        and abs(first.radius - second.radius) <= radius_precision
    )


def _joint_chord_cylinder_fit(
    mesh: object,
    cylinders: list[CylindricalPatch],
    union: np.ndarray,
    distance_tolerance: float,
    normal_tolerance_degrees: float,
    coordinate_scale: float,
) -> _AnalyticFit | None:
    """Explain independent cylinder fits by one equation at input precision.

    This does not widen numerical support identity or the reconstruction gates.
    Both the existing owner fits and the joint fit must agree with their nodes
    at measured float32 storage precision (double roundoff for other nodes).
    All source normals and triangle chords still pass the original validator.
    """
    if len(cylinders) < 2 or not math.isfinite(coordinate_scale) or coordinate_scale <= 0:
        return None
    points = np.asarray(mesh.vertices[np.unique(mesh.faces[union])], dtype=float)
    if not len(points) or not np.all(np.isfinite(points)):
        return None
    numerical_floor = np.finfo(float).eps * max(1.0, float(np.max(np.abs(points)))) * 128
    raw = points / coordinate_scale
    with np.errstate(over="ignore", invalid="ignore"):
        stored = raw.astype(np.float32)
    float32_nodes = bool(
        np.all(np.isfinite(stored))
        and np.all(np.abs(raw - stored.astype(float))
                   <= np.finfo(float).eps * np.maximum(np.abs(raw), 1) * 8)
    )
    uncertainty = np.zeros(len(points))
    if float32_nodes:
        # A node has at most half an ulp of uncertainty per stored coordinate.
        # Allow that measurement error plus one equal model-estimation error.
        uncertainty = np.linalg.norm(
            np.spacing(np.abs(stored)).astype(float) * .5, axis=1,
        ) * coordinate_scale
    max_limit = max(float(np.max(uncertainty)) * 2, numerical_floor)
    rms_limit = max(float(np.sqrt(np.mean(uncertainty**2))) * 2, numerical_floor)

    def radial_errors(nodes: np.ndarray, axis: np.ndarray,
                      origin: np.ndarray, radius: float) -> np.ndarray:
        relative = nodes - origin
        return np.linalg.norm(relative - (relative @ axis)[:, None] * axis, axis=1) - radius

    previous = []
    for cylinder in cylinders:
        nodes = np.asarray(mesh.vertices[cylinder.vertex_indices])
        errors = radial_errors(nodes, cylinder.axis, cylinder.origin, cylinder.radius)
        rms, maximum = _fit_statistics(errors)
        if rms > rms_limit or maximum > max_limit:
            return None
        previous.append((nodes, rms, maximum))

    seed = cylinders[0]
    axis = seed.axis.copy()
    first, second = _plane_basis(axis)
    anchor = np.mean(points, axis=0)
    initial = seed.origin + float((anchor - seed.origin) @ axis) * axis

    def model(parameters: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
        direction = _canonical_direction(axis + parameters[3] * first + parameters[4] * second)
        origin = anchor + parameters[0] * first + parameters[1] * second
        return direction, origin, float(parameters[2])

    try:
        fitted = least_squares(
            lambda parameters: radial_errors(points, *model(parameters)),
            [(initial - anchor) @ first, (initial - anchor) @ second, seed.radius, 0, 0],
            bounds=([-np.inf, -np.inf, 0, -np.inf, -np.inf], [np.inf] * 5),
            x_scale="jac", max_nfev=100, xtol=1e-13, ftol=1e-13, gtol=1e-13,
        )
    except (ValueError, np.linalg.LinAlgError):
        return None
    if not fitted.success or not np.all(np.isfinite(fitted.x)):
        return None
    joint_axis, joint_origin, radius = model(fitted.x)
    rms, maximum = _fit_statistics(radial_errors(points, joint_axis, joint_origin, radius))
    if rms > rms_limit or maximum > max_limit:
        return None
    for nodes, previous_rms, previous_max in previous:
        rms, maximum = _fit_statistics(radial_errors(nodes, joint_axis, joint_origin, radius))
        if rms > previous_rms + rms_limit or maximum > previous_max + max_limit:
            return None
    return _validated_seeded_cylinder_fit(
        mesh, union, joint_axis, joint_origin, radius,
        distance_tolerance, normal_tolerance_degrees,
    )


def _absorb_cylindrical_chord_fragments(
    mesh: object,
    planar_patches: list[PlanarPatch],
    cylindrical_patches: list[CylindricalPatch],
    face_patch_ids: np.ndarray,
    distance_tolerance: float,
    normal_tolerance_degrees: float,
    *,
    coordinate_scale: float = 1.0,
) -> None:
    """Return tiny tangent chords to an adjacent analytic cylinder.

    A coarse circular tessellation can leave one or two triangles as an exact
    plane even though all their nodes and normals continue the neighboring
    cylinder.  Treating that chord as a CAD plane creates artificial trim
    edges and prevents sewing. Several adjacent owners may describe the exact
    same cylinder, separated only by this chord. The node, normal, tangent,
    size, and adjacency gates still exclude planar end caps and real walls;
    the complete combined ownership must also pass the original seed validator.
    """

    if not planar_patches or not cylindrical_patches:
        return
    cylinders_by_id = {patch.patch_id: patch for patch in cylindrical_patches}
    neighbors: dict[str, set[str]] = {}
    for first_face, second_face in np.asarray(mesh.face_adjacency, dtype=np.int64):
        first_id = str(face_patch_ids[int(first_face)])
        second_id = str(face_patch_ids[int(second_face)])
        if first_id == second_id:
            continue
        neighbors.setdefault(first_id, set()).add(second_id)
        neighbors.setdefault(second_id, set()).add(first_id)

    aliases: dict[str, str] = {}

    def current_owner(identifier: str) -> str:
        while identifier in aliases:
            identifier = aliases[identifier]
        return identifier

    def eligible(plane: PlanarPatch, cylinder: CylindricalPatch) -> bool:
        # End fillets may touch a chord's short borders without supporting its
        # surface. Apply the original geometric checks independently before
        # comparing the supports that genuinely explain the planar region.
        if abs(float(plane.normal @ cylinder.axis)) > math.sin(math.radians(1.0)):
            return False

        points = np.asarray(mesh.vertices[plane.vertex_indices], dtype=float)
        relative = points - cylinder.origin
        axial = relative @ cylinder.axis
        radial = relative - np.outer(axial, cylinder.axis)
        node_errors = np.abs(np.linalg.norm(radial, axis=1) - cylinder.radius)
        strict_distance = max(distance_tolerance * 0.1, 1e-8)
        if len(node_errors) == 0 or float(np.max(node_errors)) > strict_distance:
            return False

        centers = np.asarray(mesh.triangles_center[plane.face_indices], dtype=float)
        center_relative = centers - cylinder.origin
        center_axial = center_relative @ cylinder.axis
        expected = center_relative - np.outer(center_axial, cylinder.axis)
        expected_norms = np.linalg.norm(expected, axis=1)
        if np.any(expected_norms <= 1e-12):
            return False
        expected /= expected_norms[:, None]
        actual = np.asarray(mesh.face_normals[plane.face_indices], dtype=float)
        alignments = np.abs(np.sum(expected * actual, axis=1))
        normal_errors = np.degrees(np.arccos(np.clip(alignments, -1.0, 1.0)))
        return bool(float(np.max(normal_errors)) <= min(normal_tolerance_degrees, 1.0))

    retained: list[PlanarPatch] = []
    for plane in planar_patches:
        if len(plane.face_indices) > 4:
            retained.append(plane)
            continue
        adjacent_ids = {current_owner(identifier)
                        for identifier in neighbors.get(plane.patch_id, set())}
        adjacent = [
            cylinders_by_id[identifier]
            for identifier in sorted(adjacent_ids)
            if identifier in cylinders_by_id and eligible(plane, cylinders_by_id[identifier])
        ]
        if not adjacent:
            retained.append(plane)
            continue
        cylinder = adjacent[0]
        owners = [*adjacent, plane]
        combined = np.concatenate([patch.face_indices for patch in owners])
        union = np.unique(combined).astype(np.int64)
        if (len(union) != len(combined)
                or any(not np.all(face_patch_ids[patch.face_indices] == patch.patch_id)
                       for patch in owners)):
            retained.append(plane)
            continue
        identical = all(_same_cylinder_support(cylinder, other) for other in adjacent[1:])
        fit = (
            _validated_seeded_cylinder_fit(
                mesh, union, cylinder.axis.copy(), cylinder.origin.copy(), cylinder.radius,
                distance_tolerance, normal_tolerance_degrees,
            ) if identical else _joint_chord_cylinder_fit(
                mesh, adjacent, union, distance_tolerance, normal_tolerance_degrees,
                coordinate_scale,
            )
        )
        if fit is None:
            retained.append(plane)
            continue
        # Compute the complete new region before changing any owner. Exact
        # supports keep their frame; a precision-supported joint fit may refine
        # that frame to one equation shared by all participating regions.
        vertex_indices = np.unique(mesh.faces[union])
        loops = _boundary_loops(mesh, union)
        area = float(np.sum(mesh.area_faces[union]))
        origin = cylinder.origin if identical else np.asarray(fit.parameters["origin"])
        axis = cylinder.axis if identical else np.asarray(fit.parameters["axis"])
        radius = cylinder.radius if identical else float(fit.parameters["radius"])
        cylinder_axial = (mesh.vertices[vertex_indices] - origin) @ axis
        cylinder.origin, cylinder.axis, cylinder.radius = origin, axis, radius
        cylinder.face_indices, cylinder.vertex_indices = union, vertex_indices
        cylinder.area, cylinder.boundary_loops = area, loops
        cylinder.start = float(np.min(cylinder_axial))
        cylinder.end = float(np.max(cylinder_axial))
        cylinder.rms_error, cylinder.max_error = fit.rms_error, fit.max_error
        cylinder.normal_error_degrees = fit.normal_error_degrees
        face_patch_ids[union] = cylinder.patch_id
        for other in adjacent[1:]:
            aliases[other.patch_id] = cylinder.patch_id
            del cylinders_by_id[other.patch_id]
        # Original adjacency is unchanged geometrically. Resolve these removed
        # owners for later chords rather than using stale cylinder/plane IDs.
        aliases[plane.patch_id] = cylinder.patch_id

    planar_patches[:] = retained
    cylindrical_patches[:] = [patch for patch in cylindrical_patches
                             if patch.patch_id in cylinders_by_id]


def _merge_coincident_connected_cylinders(
    mesh: object,
    cylindrical_patches: list[CylindricalPatch],
    face_patch_ids: np.ndarray,
    distance_tolerance: float,
    normal_tolerance_degrees: float,
) -> None:
    """Unify connected owners of one numerically identical cylinder support.

    Seeded residual recognition can split a single cylinder into several owners.
    Their artificial internal borders should not become overlapping CAD trims.
    This joins existing owners only: no residual faces or different supports are
    grown, and the unchanged seed validator must accept the complete union.
    """
    by_id = {patch.patch_id: patch for patch in cylindrical_patches}
    if len(by_id) < 2 or len(by_id) != len(cylindrical_patches):
        return
    neighbors: dict[str, set[str]] = {identifier: set() for identifier in by_id}
    for first_face, second_face in np.asarray(mesh.face_adjacency, dtype=np.int64):
        first, second = face_patch_ids[first_face], face_patch_ids[second_face]
        if first != second and first in by_id and second in by_id:
            neighbors[first].add(second)
            neighbors[second].add(first)

    for seed in tuple(cylindrical_patches):
        if seed.patch_id not in by_id:
            continue
        while True:
            merged = False
            for identifier in sorted(neighbors[seed.patch_id]):
                other = by_id.get(identifier)
                if other is None or not _same_cylinder_support(seed, other):
                    continue
                if (not np.all(face_patch_ids[seed.face_indices] == seed.patch_id)
                        or not np.all(face_patch_ids[other.face_indices] == identifier)
                        or len(np.intersect1d(seed.face_indices, other.face_indices))):
                    continue
                union = np.unique(np.r_[seed.face_indices, other.face_indices])
                fit = _validated_seeded_cylinder_fit(
                    mesh, union, seed.axis.copy(), seed.origin.copy(), seed.radius,
                    distance_tolerance, normal_tolerance_degrees,
                )
                if fit is None:
                    continue
                seed.face_indices = union
                seed.vertex_indices = np.unique(mesh.faces[union])
                seed.area = float(np.sum(mesh.area_faces[union]))
                seed.boundary_loops = _boundary_loops(mesh, union)
                axial = (mesh.vertices[seed.vertex_indices] - seed.origin) @ seed.axis
                seed.start, seed.end = float(np.min(axial)), float(np.max(axial))
                seed.rms_error, seed.max_error = fit.rms_error, fit.max_error
                seed.normal_error_degrees = fit.normal_error_degrees
                face_patch_ids[union] = seed.patch_id
                neighbors[seed.patch_id].update(neighbors[identifier])
                neighbors[seed.patch_id].discard(seed.patch_id)
                neighbors[seed.patch_id].discard(identifier)
                for adjacent in neighbors.pop(identifier):
                    if adjacent == seed.patch_id:
                        continue
                    neighbors[adjacent].discard(identifier)
                    neighbors[adjacent].add(seed.patch_id)
                del by_id[identifier]
                merged = True
                break
            if not merged:
                break
    cylindrical_patches[:] = [patch for patch in cylindrical_patches if patch.patch_id in by_id]


def _recover_supported_residual_primitives(
    data: MeshData,
    planar_patches: list[PlanarPatch],
    cylindrical_patches: list[CylindricalPatch],
    freeform_patches: list[FreeformPatch],
    face_patch_ids: np.ndarray,
    distance_tolerance: float,
    normal_tolerance_degrees: float,
) -> None:
    """Split mixed residuals using independently validated analytic supports.

    Existing owners and cylinder parameters stay intact. Four coplanar nodes
    alone do not justify promoting a tessellation cell to a CAD plane: require
    two adjacent, independent cylinder axes and consistent tangent offsets.
    """
    if not freeform_patches or not cylindrical_patches:
        return
    mesh = data.mesh
    residual = np.zeros(len(mesh.faces), dtype=bool)
    for patch in freeform_patches:
        residual[patch.face_indices] = True
    used_ids = set(str(value) for value in face_patch_ids)
    next_cylinder, next_plane = 1, 1
    supports = []
    changed = False
    for seed in tuple(cylindrical_patches):
        fit = _validated_seeded_cylinder_fit(
            mesh, seed.face_indices, seed.axis.copy(), seed.origin.copy(), seed.radius,
            distance_tolerance, normal_tolerance_degrees,
        )
        if fit is None:
            continue
        supports.append(seed)
        indices = np.flatnonzero(residual)
        if not len(indices):
            continue
        eligible = _analytic_inlier_faces(
            fit, mesh, indices, max(distance_tolerance * 0.2, 2e-8),
            normal_tolerance_degrees / 1.5,
        )
        if not len(eligible):
            continue
        available = np.zeros(len(mesh.faces), dtype=bool)
        available[eligible] = True
        for group in _smooth_components(mesh, available, 30.0):
            validated = _validated_seeded_cylinder_fit(
                mesh, group, seed.axis.copy(), seed.origin.copy(), seed.radius,
                distance_tolerance, normal_tolerance_degrees,
            )
            small = len(group) < 6 or len(np.unique(mesh.faces[group])) < 8
            if validated is None and small:
                # A tiny region cannot establish a circle independently. An
                # adjacent accepted cylinder can supply that missing support,
                # but the unchanged validator must accept the complete union.
                selected = np.zeros(len(mesh.faces), dtype=bool)
                selected[group] = True
                adjacency = np.asarray(mesh.face_adjacency, dtype=np.int64)
                touching = selected[adjacency[:, 0]] ^ selected[adjacency[:, 1]]
                pairs = adjacency[touching]
                outside = np.where(selected[pairs[:, 0]], pairs[:, 1], pairs[:, 0])
                if not np.any(face_patch_ids[outside] == seed.patch_id):
                    continue
                validated = _validated_seeded_cylinder_fit(
                    mesh, np.unique(np.r_[seed.face_indices, group]),
                    seed.axis.copy(), seed.origin.copy(), seed.radius,
                    distance_tolerance, normal_tolerance_degrees,
                )
            if validated is None:
                continue
            while f'cylinder-{next_cylinder:03d}' in used_ids:
                next_cylinder += 1
            cylinder = _make_analytic_patch(mesh, validated, group, next_cylinder)
            if small:
                # Bounds and diagnostics describe this region, not its seed.
                points = np.asarray(mesh.vertices[cylinder.vertex_indices])
                relative = points - cylinder.origin
                axial = relative @ cylinder.axis
                if float(np.ptp(axial)) <= distance_tolerance * 2:
                    continue
                cylinder.start, cylinder.end = float(np.min(axial)), float(np.max(axial))
                radial = relative - axial[:, None] * cylinder.axis
                errors = np.abs(np.linalg.norm(radial, axis=1) - cylinder.radius)
                cylinder.rms_error, cylinder.max_error = _fit_statistics(errors)
                centers = np.asarray(mesh.triangles_center[group]) - cylinder.origin
                expected = centers - (centers @ cylinder.axis)[:, None] * cylinder.axis
                expected /= np.maximum(np.linalg.norm(expected, axis=1)[:, None], 1e-15)
                cylinder.normal_error_degrees = _normal_error_degrees(
                    mesh.face_normals[group], expected,
                )
            cylindrical_patches.append(cylinder)
            supports.append(cylinder)
            used_ids.add(cylinder.patch_id)
            residual[group] = False
            face_patch_ids[group] = cylinder.patch_id
            changed = True
    by_id = {patch.patch_id: patch for patch in supports}
    adjacency = np.asarray(mesh.face_adjacency, dtype=np.int64)
    strict_distance = max(distance_tolerance * 0.1, 1e-8)
    axis_limit = math.sin(math.radians(min(normal_tolerance_degrees, 1.0)))
    independent_limit = math.sin(math.radians(normal_tolerance_degrees))
    for group in _smooth_components(mesh, residual, 0.25):
        vertex_ids = np.unique(mesh.faces[group])
        if len(group) < 2 or len(vertex_ids) < 4:
            continue
        weights = np.asarray(mesh.area_faces[group])
        normal = np.average(mesh.face_normals[group], axis=0, weights=weights)
        length = float(np.linalg.norm(normal))
        if length <= 1e-12:
            continue
        normal /= length
        origin = np.average(mesh.triangles_center[group], axis=0, weights=weights)
        errors = np.abs((mesh.vertices[vertex_ids] - origin) @ normal)
        normal_error = _normal_error_degrees(
            mesh.face_normals[group], np.tile(normal, (len(group), 1)),
        )
        if float(np.max(errors)) > 1e-7 or normal_error > 0.25:
            continue
        available = np.zeros(len(mesh.faces), dtype=bool)
        available[group] = True
        touching = available[adjacency[:, 0]] ^ available[adjacency[:, 1]]
        pairs = adjacency[touching]
        outside = np.where(available[pairs[:, 0]], pairs[:, 1], pairs[:, 0])
        tangent = []
        for identifier in sorted(set(face_patch_ids[outside])):
            cylinder = by_id.get(identifier)
            if cylinder is None or abs(float(normal @ cylinder.axis)) > axis_limit:
                continue
            offset = abs(float((cylinder.origin - origin) @ normal))
            if abs(offset - cylinder.radius) <= strict_distance:
                tangent.append(cylinder)
        if not any(
            np.linalg.norm(np.cross(first.axis, second.axis)) > independent_limit
            for index, first in enumerate(tangent) for second in tangent[index + 1:]
        ):
            continue
        x_direction, y_direction = _plane_basis(normal)
        loops_3d = _boundary_loops(mesh, group)
        loops_2d = [np.column_stack(((loop - origin) @ x_direction,
                                    (loop - origin) @ y_direction)) for loop in loops_3d]
        polygons = [Polygon(loop) for loop in loops_2d if len(loop) >= 4]
        if not polygons or any(not polygon.is_valid for polygon in polygons):
            continue
        outer = max(polygons, key=lambda item: item.area)
        polygon = outer
        for hole in polygons:
            if hole is outer:
                continue
            if not polygon.contains(hole):
                polygon = None
                break
            polygon = polygon.difference(hole)
        area = float(np.sum(weights))
        if (not isinstance(polygon, Polygon)
                or not np.isclose(polygon.area, area, rtol=1e-6, atol=1e-12)):
            continue
        while f'plane-{next_plane:03d}' in used_ids:
            next_plane += 1
        plane = PlanarPatch(
            patch_id=f'plane-{next_plane:03d}', face_indices=group, vertex_indices=vertex_ids,
            origin=origin, normal=normal, x_direction=x_direction, y_direction=y_direction,
            area=area, boundary_loops=loops_2d, polygon=polygon, boundary_loops_3d=loops_3d,
            rms_error=float(np.sqrt(np.mean(errors**2))), max_error=float(np.max(errors)),
            normal_error_degrees=normal_error,
        )
        planar_patches.append(plane)
        used_ids.add(plane.patch_id)
        residual[group] = False
        face_patch_ids[group] = plane.patch_id
        changed = True
    if not changed:
        return
    retained = []
    for patch in freeform_patches:
        remaining = patch.face_indices[residual[patch.face_indices]]
        if len(remaining) == len(patch.face_indices):
            retained.append(patch)
            continue
        available = np.zeros(len(mesh.faces), dtype=bool)
        available[remaining] = True
        for index, group in enumerate(_smooth_components(mesh, available, 180.0)):
            identifier = patch.patch_id if not index else f'{patch.patch_id}-part-{index}'
            while index and identifier in used_ids:
                index += 1
                identifier = f'{patch.patch_id}-part-{index}'
            used_ids.add(identifier)
            retained.append(FreeformPatch(
                patch_id=identifier, face_indices=group,
                vertex_indices=np.unique(mesh.faces[group]),
                area=float(np.sum(mesh.area_faces[group])),
                boundary_loops=_boundary_loops(mesh, group),
            ))
            face_patch_ids[group] = identifier
    freeform_patches[:] = retained


def _absorb_tangent_planar_slivers(
    mesh: object,
    planar_patches: list[PlanarPatch],
    freeform_patches: list[FreeformPatch],
    face_patch_ids: np.ndarray,
    distance_tolerance: float,
    normal_tolerance_degrees: float,
) -> None:
    """Return microscopic tangent triangles to a smooth residual chart.

    A triangle is mathematically planar in isolation, so the primitive pass
    can peel a single tessellation cell out of an otherwise smooth transition.
    Absorb only source-scale slivers whose shared-edge normals are tangent and
    whose union remains a single-valued graph. Real chamfers, caps, folds, and
    small planar features therefore keep their own support.
    """

    if not planar_patches or not freeform_patches:
        return
    freeforms_by_id = {patch.patch_id: patch for patch in freeform_patches}
    adjacency: dict[str, dict[str, list[float]]] = {}
    normals = np.asarray(mesh.face_normals, dtype=float)
    for raw_first, raw_second in np.asarray(mesh.face_adjacency, dtype=np.int64):
        first, second = int(raw_first), int(raw_second)
        first_id = str(face_patch_ids[first])
        second_id = str(face_patch_ids[second])
        if first_id == second_id:
            continue
        angle = math.degrees(
            math.acos(
                float(
                    np.clip(
                        abs(float(normals[first] @ normals[second])),
                        -1.0,
                        1.0,
                    )
                )
            )
        )
        adjacency.setdefault(first_id, {}).setdefault(second_id, []).append(angle)
        adjacency.setdefault(second_id, {}).setdefault(first_id, []).append(angle)

    area_limit = max((distance_tolerance * 10) ** 2, 1e-14)
    angle_limit = min(normal_tolerance_degrees, 5.0)
    retained: list[PlanarPatch] = []
    for plane in planar_patches:
        if len(plane.face_indices) > 2 or plane.area > area_limit:
            retained.append(plane)
            continue
        candidates = [
            (max(angles), freeforms_by_id[patch_id])
            for patch_id, angles in adjacency.get(plane.patch_id, {}).items()
            if patch_id in freeforms_by_id and angles and max(angles) <= angle_limit
        ]
        if not candidates:
            retained.append(plane)
            continue
        # When both sides are smooth enough, perturb the larger chart. This
        # keeps a microscopic connector from materially changing the PCA frame
        # and parameter boundary of a small transition sheet.
        _, target = min(candidates, key=lambda item: (-item[1].area, item[0]))
        combined = np.unique(
            np.r_[target.face_indices, plane.face_indices]
        ).astype(np.int64)
        vertices = np.unique(mesh.faces[combined])
        points = np.asarray(mesh.vertices[vertices], dtype=float)
        try:
            _, _, basis = np.linalg.svd(
                points - np.mean(points, axis=0),
                full_matrices=False,
            )
        except np.linalg.LinAlgError:
            retained.append(plane)
            continue
        coordinates = (points - np.mean(points, axis=0)) @ basis[:2].T
        local = np.full(len(mesh.vertices), -1, dtype=np.int64)
        local[vertices] = np.arange(len(vertices), dtype=np.int64)
        triangles = coordinates[local[np.asarray(mesh.faces[combined], dtype=np.int64)]]
        signed_area = (
            (triangles[:, 1, 0] - triangles[:, 0, 0])
            * (triangles[:, 2, 1] - triangles[:, 0, 1])
            - (triangles[:, 1, 1] - triangles[:, 0, 1])
            * (triangles[:, 2, 0] - triangles[:, 0, 0])
        )
        area_floor = max(float(np.prod(np.ptp(coordinates, axis=0))) * 1e-14, 1e-14)
        if not (
            np.all(signed_area > area_floor)
            or np.all(signed_area < -area_floor)
        ):
            retained.append(plane)
            continue
        target.face_indices = combined
        target.vertex_indices = vertices
        target.area = float(np.sum(mesh.area_faces[combined]))
        target.boundary_loops = _boundary_loops(mesh, combined)
        face_patch_ids[plane.face_indices] = target.patch_id
    planar_patches[:] = retained


def _recover_cylinders_from_planar_strips(
    data: MeshData,
    planar_patches: list[PlanarPatch],
    face_patch_ids: np.ndarray,
    distance_tolerance: float,
    normal_tolerance_degrees: float,
    first_index: int,
) -> list[CylindricalPatch]:
    """Recover short circular arcs split into narrow planar STL strips.

    Planarity is evaluated before sweep semantics, so a coarsely tessellated
    extrusion can arrive here as a chain of exact quadrilateral planes. Group
    only adjacent tiny planes, infer their common translation, then recover
    circular profile runs. Straight and arbitrary polygonal runs remain planes;
    a cylinder is emitted only after exact node and normal validation.
    """

    tiny = {
        patch.patch_id: patch
        for patch in planar_patches
        if len(patch.face_indices) <= 4
    }
    if len(tiny) < 3:
        return []
    parent = {patch_id: patch_id for patch_id in tiny}

    def root(patch_id: str) -> str:
        while parent[patch_id] != patch_id:
            parent[patch_id] = parent[parent[patch_id]]
            patch_id = parent[patch_id]
        return patch_id

    def join(first: str, second: str) -> None:
        first_root, second_root = root(first), root(second)
        if first_root != second_root:
            parent[second_root] = first_root

    mesh = data.mesh
    for first_face, second_face in np.asarray(mesh.face_adjacency, dtype=np.int64):
        first_id = str(face_patch_ids[int(first_face)])
        second_id = str(face_patch_ids[int(second_face)])
        if first_id in tiny and second_id in tiny:
            join(first_id, second_id)

    groups: dict[str, list[PlanarPatch]] = {}
    for patch_id, patch in tiny.items():
        groups.setdefault(root(patch_id), []).append(patch)

    detected: list[tuple[_AnalyticFit, np.ndarray]] = []
    for group in groups.values():
        if len(group) < 3:
            continue
        faces = np.unique(
            np.concatenate([patch.face_indices for patch in group])
        ).astype(np.int64)
        extrusion = _fit_linear_extrusion_patch(
            mesh,
            faces,
            distance_tolerance,
            normal_tolerance_degrees,
            0,
        )
        if extrusion is None:
            continue
        detected.extend(
            _extrusion_profile_cylinder_regions(
                data,
                extrusion,
                distance_tolerance,
                normal_tolerance_degrees,
            )
        )
    if not detected:
        return []

    claimed: set[int] = set()
    cylinders: list[CylindricalPatch] = []
    for fit, component in sorted(
        detected,
        key=lambda item: -float(np.sum(mesh.area_faces[item[1]])),
    ):
        if any(int(face) in claimed for face in component):
            continue
        cylinder = _make_analytic_patch(
            mesh,
            fit,
            component,
            first_index + len(cylinders),
        )
        if not isinstance(cylinder, CylindricalPatch):
            continue
        cylinders.append(cylinder)
        claimed.update(int(face) for face in component)
        face_patch_ids[component] = cylinder.patch_id

    if not claimed:
        return []
    retained: list[PlanarPatch] = []
    for plane in planar_patches:
        remaining = np.asarray(
            [face for face in plane.face_indices if int(face) not in claimed],
            dtype=np.int64,
        )
        if len(remaining) == 0:
            continue
        if len(remaining) != len(plane.face_indices):
            plane.face_indices = remaining
            plane.vertex_indices = np.unique(mesh.faces[remaining])
            plane.area = float(np.sum(mesh.area_faces[remaining]))
            _refresh_planar_patch_geometry(mesh, plane)
        retained.append(plane)
    planar_patches[:] = retained
    return cylinders


def _rebalance_tangent_cylinder_torus_boundaries(
    mesh: object,
    cylindrical_patches: list[CylindricalPatch],
    toroidal_patches: list[ToroidalPatch],
    face_patch_ids: np.ndarray,
    distance_tolerance: float,
    normal_tolerance_degrees: float,
) -> None:
    """Give ambiguous tangent rows to the analytic support they fit best."""

    if not cylindrical_patches or not toroidal_patches:
        return
    adjacency = np.asarray(mesh.face_adjacency, dtype=np.int64)
    neighbors: list[list[int]] = [[] for _ in range(len(mesh.faces))]
    adjacent_ids: set[tuple[str, str]] = set()
    for raw_first, raw_second in adjacency:
        first, second = int(raw_first), int(raw_second)
        neighbors[first].append(second)
        neighbors[second].append(first)
        first_id, second_id = str(face_patch_ids[first]), str(face_patch_ids[second])
        if first_id != second_id:
            adjacent_ids.add((first_id, second_id))
            adjacent_ids.add((second_id, first_id))

    strict_error = max(distance_tolerance * 0.1, 1e-8)
    for cylinder in cylindrical_patches:
        for torus in toroidal_patches:
            if (cylinder.patch_id, torus.patch_id) not in adjacent_ids:
                continue
            if abs(float(cylinder.axis @ torus.axis)) < math.cos(math.radians(0.5)):
                continue
            center_relative = torus.center - cylinder.origin
            center_radial = center_relative - cylinder.axis * float(
                center_relative @ cylinder.axis
            )
            tangent_radii = (
                torus.major_radius - torus.minor_radius,
                torus.major_radius + torus.minor_radius,
            )
            if (
                float(np.linalg.norm(center_radial)) > distance_tolerance * 2
                or min(abs(cylinder.radius - value) for value in tangent_radii)
                > distance_tolerance * 2
            ):
                continue

            faces = np.asarray(cylinder.face_indices, dtype=np.int64)
            points = np.asarray(mesh.vertices[mesh.faces[faces]], dtype=float)
            cylinder_relative = points - cylinder.origin
            cylinder_axial = np.einsum(
                "fvi,i->fv",
                cylinder_relative,
                cylinder.axis,
            )
            cylinder_radial = (
                cylinder_relative
                - cylinder_axial[:, :, None] * cylinder.axis
            )
            cylinder_error = np.max(
                np.abs(np.linalg.norm(cylinder_radial, axis=2) - cylinder.radius),
                axis=1,
            )
            torus_relative = points - torus.center
            torus_axial = np.einsum("fvi,i->fv", torus_relative, torus.axis)
            torus_radial = (
                torus_relative - torus_axial[:, :, None] * torus.axis
            )
            torus_error = np.max(
                np.abs(
                    np.hypot(
                        np.linalg.norm(torus_radial, axis=2) - torus.major_radius,
                        torus_axial,
                    )
                    - torus.minor_radius
                ),
                axis=1,
            )
            candidate_faces = set(
                int(face)
                for face, cylinder_value, torus_value in zip(
                    faces,
                    cylinder_error,
                    torus_error,
                    strict=True,
                )
                if torus_value <= strict_error
                and torus_value * 4 < max(cylinder_value, 1e-12)
            )
            if not candidate_faces:
                continue

            torus_faces = set(int(face) for face in torus.face_indices)
            frontier = [
                face
                for face in candidate_faces
                if any(neighbor in torus_faces for neighbor in neighbors[face])
            ]
            moved: set[int] = set(frontier)
            while frontier:
                face = frontier.pop()
                for neighbor in neighbors[face]:
                    if neighbor in candidate_faces and neighbor not in moved:
                        moved.add(neighbor)
                        frontier.append(neighbor)
            if not moved:
                continue
            moved_indices = np.asarray(sorted(moved), dtype=np.int64)
            # The residual gate uses nodes; independently require the face
            # normals to agree with the torus before changing ownership.
            torus_fit = _AnalyticFit(
                kind="torus",
                parameters={
                    "center": torus.center,
                    "axis": torus.axis,
                    "major_radius": torus.major_radius,
                    "minor_radius": torus.minor_radius,
                },
                rms_error=torus.rms_error,
                max_error=torus.max_error,
                normal_error_degrees=torus.normal_error_degrees,
                score=0.0,
            )
            confirmed = set(
                int(face)
                for face in _analytic_inlier_faces(
                    torus_fit,
                    mesh,
                    moved_indices,
                    distance_tolerance,
                    normal_tolerance_degrees,
                )
            )
            moved = {face for face in moved if face in confirmed}
            if not moved:
                continue
            moved_indices = np.asarray(sorted(moved), dtype=np.int64)
            cylinder.face_indices = np.asarray(
                [face for face in cylinder.face_indices if int(face) not in moved],
                dtype=np.int64,
            )
            cylinder.vertex_indices = np.unique(mesh.faces[cylinder.face_indices])
            cylinder.area = float(np.sum(mesh.area_faces[cylinder.face_indices]))
            cylinder.boundary_loops = _boundary_loops(mesh, cylinder.face_indices)
            cylinder_points = np.asarray(
                mesh.vertices[cylinder.vertex_indices],
                dtype=float,
            )
            axial = (cylinder_points - cylinder.origin) @ cylinder.axis
            cylinder.start, cylinder.end = float(np.min(axial)), float(np.max(axial))
            torus.face_indices = np.unique(
                np.r_[torus.face_indices, moved_indices]
            ).astype(np.int64)
            torus.vertex_indices = np.unique(mesh.faces[torus.face_indices])
            torus.area = float(np.sum(mesh.area_faces[torus.face_indices]))
            torus.boundary_loops = _boundary_loops(mesh, torus.face_indices)
            face_patch_ids[moved_indices] = torus.patch_id


def _fit_tangent_cone_fillet(
    mesh: object, plane: PlanarPatch, rim: np.ndarray, torus: ToroidalPatch,
    flanks: list[CylindricalPatch | SurfaceOfRevolutionPatch],
    contact: np.ndarray, tolerance: float,
    normal_tolerance: float, index: int, datum: CylindricalPatch,
) -> tuple[ConicalPatch, ToroidalPatch] | None:
    """Solve a circular fillet tangent to a plane and a straight conical meridian."""
    limit = tolerance * 0.1
    # A cylinder at the opposite end of the flank provides the complete axis
    # line. Its circular intersection with the cone can then be trimmed exactly.
    if (len(rim) < 6 or datum.max_error > limit
            or np.linalg.norm(np.cross(datum.axis, plane.normal)) > 1e-10):
        return None
    axis = datum.axis
    origin = datum.origin + axis * ((plane.origin - datum.origin) @ axis)
    if (torus.center - origin) @ axis < 0:
        axis = -axis
    if np.max(np.abs((rim - origin) @ axis)) > limit:
        return None

    def meridian(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        relative = points - origin
        h = relative @ axis
        return h, np.linalg.norm(relative - h[:, None] * axis, axis=1)

    _, rim_radii = meridian(rim)
    major = float(rim_radii.mean())
    if np.max(np.abs(rim_radii - major)) > limit:
        return None
    faces = np.concatenate([patch.face_indices for patch in flanks])
    heights, radii = meridian(mesh.vertices[np.unique(mesh.faces[faces])])
    if 1 + np.count_nonzero(np.diff(np.sort(heights)) > limit) < 3:
        return None
    slope, intercept = np.polyfit(heights, radii, 1)
    angle = math.atan(abs(slope))
    if not math.radians(0.5) <= angle <= math.radians(87):
        return None
    rms, maximum = _fit_statistics(radii - (slope * heights + intercept))
    if maximum > limit or any(maximum >= patch.max_error for patch in flanks):
        return None
    if np.min(slope * heights + intercept) <= tolerance:
        return None
    # In (height, radius) the circle center is (minor, major).
    # Its signed distance to the cone line must also equal the minor radius.
    signed_length = math.copysign(math.hypot(1, slope), major - intercept)
    minor = (major - intercept) / (slope + signed_length)
    if not tolerance < minor < major:
        return None
    contact_h = minor + minor * slope / signed_length
    contact_r = major - minor / signed_length
    h, r = meridian(contact)
    if np.max(np.hypot(h - contact_h, r - contact_r)) > limit:
        return None

    center = origin + minor * axis
    torus_rms, torus_max = _fit_statistics(_torus_errors(
        mesh.vertices[torus.vertex_indices], center, axis, major, minor,
    ))
    if torus_max > limit:
        return None
    h, r = meridian(mesh.triangles_center[faces])
    radial = mesh.triangles_center[faces] - origin - h[:, None] * axis
    cone_normals = (radial / np.maximum(r[:, None], 1e-15) - slope * axis) / math.hypot(1, slope)
    cone_error = _normal_error_degrees(mesh.face_normals[faces], cone_normals)
    h, r = meridian(mesh.triangles_center[torus.face_indices])
    radial = mesh.triangles_center[torus.face_indices] - origin - h[:, None] * axis
    tube = radial * (1 - major / np.maximum(r[:, None], 1e-15)) + (h - minor)[:, None] * axis
    tube /= np.maximum(np.linalg.norm(tube, axis=1)[:, None], 1e-15)
    torus_error = _normal_error_degrees(mesh.face_normals[torus.face_indices], tube)
    if max(cone_error, torus_error) > normal_tolerance:
        return None
    apex_h = -intercept / slope
    fit = _AnalyticFit("cone", {
        "axis": axis, "apex": origin + apex_h * axis, "semi_angle": angle,
        "start": heights.min() - apex_h, "end": heights.max() - apex_h,
    }, rms, maximum, cone_error, 0.0)
    cone = _make_analytic_patch(mesh, fit, faces, index)
    cone.shared_fillet_trim = True
    return cone, replace(torus, center=center, axis=axis, major_radius=major,
                         minor_radius=minor, rms_error=torus_rms, max_error=torus_max,
                         normal_error_degrees=torus_error)


def _recover_tangent_cone_fillets(
    mesh: object, graph: SurfaceGraph, tolerance: float, normal_tolerance: float,
) -> None:
    if not graph.toroidal_patches or not graph.cylindrical_patches:
        return
    # Only actual shared mesh edges can establish tangency. Proximity matches
    # used later in B-rep sewing need not describe the same trimmed boundary.
    borders = {patch.patch_id: {} for patch in graph.toroidal_patches}
    cylinder_ids = {patch.patch_id for patch in graph.cylindrical_patches}
    flank_ids = cylinder_ids | {patch.patch_id for patch in graph.revolution_patches}
    cylinder_neighbors: dict[str, set[str]] = {}
    owners = graph.face_patch_ids[mesh.face_adjacency]
    boundary = owners[:, 0] != owners[:, 1]
    for (a, b), edge in zip(owners[boundary], mesh.face_adjacency_edges[boundary], strict=True):
        if a in flank_ids and b in cylinder_ids:
            cylinder_neighbors.setdefault(a, set()).add(b)
        if b in flank_ids and a in cylinder_ids:
            cylinder_neighbors.setdefault(b, set()).add(a)
        if a in borders:
            borders[a].setdefault(b, []).append(edge)
        if b in borders:
            borders[b].setdefault(a, []).append(edge)

    by_id = {patch.patch_id: patch for patch in graph.patches}
    next_cone = max((int(p.patch_id.split("-")[-1]) for p in graph.conical_patches), default=0) + 1
    replaced_ids: set[str] = set()
    for i, torus in enumerate(graph.toroidal_patches):
        planes, flanks, contact = [], [], []
        for patch_id, edges in borders[torus.patch_id].items():
            other = by_id.get(patch_id)
            if isinstance(other, PlanarPatch):
                planes.append((other, edges))
            elif isinstance(other, (CylindricalPatch, SurfaceOfRevolutionPatch)):
                flanks.append(other)
                contact.append(mesh.vertices[np.unique(edges)])
        if not planes or not flanks or any(c.patch_id in replaced_ids for c in flanks):
            continue
        # A short toroidal sector can fit its nodes with a tilted axis. Use the
        # opposite cylinder to select the plane for the joint constrained fit.
        common = set.intersection(*(cylinder_neighbors.get(p.patch_id, set()) for p in flanks))
        pairs = [
            (plane, edges, by_id[k])
            for plane, edges in planes
            for k in common - replaced_ids
            if np.linalg.norm(np.cross(by_id[k].axis, plane.normal)) <= 1e-10
        ]
        if len(pairs) > 1:
            pairs = [
                pair for pair in pairs
                if abs(pair[0].normal @ torus.axis) > math.cos(math.radians(0.5))
            ]
        if len(pairs) != 1:
            continue
        plane, edges, datum = pairs[0]
        rim = mesh.vertices[np.unique(edges)]
        proposal = _fit_tangent_cone_fillet(
            mesh, plane, rim, torus, flanks, np.vstack(contact),
            tolerance, normal_tolerance, next_cone, datum,
        )
        if proposal is None:
            continue
        cone, refined = proposal
        # A complete revolved flank has two end rims. The original cylindrical
        # strip case describes an angular sector with one perimeter.
        if any(isinstance(flank, SurfaceOfRevolutionPatch) for flank in flanks):
            if len(flanks) != 1 or len(cone.boundary_loops) != 2:
                continue
        elif len(cone.boundary_loops) != 1:
            continue
        graph.toroidal_patches[i] = refined
        graph.conical_patches.append(cone)
        graph.face_patch_ids[cone.face_indices] = cone.patch_id
        replaced_ids.update(c.patch_id for c in flanks)
        next_cone += 1
    if replaced_ids:
        graph.revolution_patches = [
            p for p in graph.revolution_patches if p.patch_id not in replaced_ids
        ]
        graph.cylindrical_patches = [
            p for p in graph.cylindrical_patches if p.patch_id not in replaced_ids
        ]


def _build_adjacency(
    mesh: object,
    face_patch_ids: np.ndarray,
    patches: list[SurfacePatch],
    tolerance: float,
) -> list[SurfaceAdjacency]:
    grouped_edges: dict[tuple[str, str], list[np.ndarray]] = {}
    for faces, edge in zip(
        np.asarray(mesh.face_adjacency, dtype=np.int64),
        np.asarray(mesh.face_adjacency_edges, dtype=np.int64),
        strict=True,
    ):
        first_id = face_patch_ids[int(faces[0])]
        second_id = face_patch_ids[int(faces[1])]
        if not first_id or not second_id or first_id == second_id:
            continue
        pair = tuple(sorted((str(first_id), str(second_id))))
        grouped_edges.setdefault(pair, []).append(edge)
    curves_by_pair: dict[tuple[str, str], list[np.ndarray]] = {}
    for pair, edges in grouped_edges.items():
        curves_by_pair[pair] = [
            np.asarray(mesh.vertices[chain], dtype=float)
            for chain in _edge_chains(np.asarray(edges, dtype=np.int64))
        ]

    # Independently tessellated STEP faces often reach the same geometric seam
    # with different vertex counts, so no triangle edge exists across it. Match
    # boundary polylines by point-to-segment distance and prefer the more
    # complete geometric record over the partial topological one.
    patch_loops = {
        patch.patch_id: [
            np.asarray(loop, dtype=float)
            for loop in getattr(patch, "boundary_loops_3d", patch.boundary_loops)
            if len(loop) >= 2
        ]
        for patch in patches
    }
    patch_bounds = {
        patch_id: (
            np.min(np.vstack(loops), axis=0),
            np.max(np.vstack(loops), axis=0),
        )
        for patch_id, loops in patch_loops.items()
        if loops
    }
    # Bounding boxes of every patch that has loops, in patch order, so each
    # patch tests all later ones at once with the same comparison as before.
    bounded = [
        (index, patch) for index, patch in enumerate(patches)
        if patch_loops.get(patch.patch_id) and patch.patch_id in patch_bounds
    ]
    bounded_order = np.asarray([index for index, _ in bounded], dtype=np.int64)
    lows = np.asarray(
        [patch_bounds[patch.patch_id][0] for _, patch in bounded], dtype=float,
    ).reshape((-1, 3))
    highs = np.asarray(
        [patch_bounds[patch.patch_id][1] for _, patch in bounded], dtype=float,
    ).reshape((-1, 3))
    for first_index, first in enumerate(patches):
        first_bounds = patch_bounds.get(first.patch_id)
        if first_bounds is None:
            continue
        later = np.flatnonzero(bounded_order > first_index)
        apart = np.any(first_bounds[1] + tolerance * 1.5 < lows[later], axis=1) | np.any(
            highs[later] + tolerance * 1.5 < first_bounds[0], axis=1
        )
        for position in later[~apart]:
            second = bounded[int(position)][1]
            geometric: list[np.ndarray] = []
            second_loops = patch_loops[second.patch_id]
            pair = tuple(sorted((first.patch_id, second.patch_id)))
            # A shared triangle-edge chain is exact topology. Proximity-based
            # matching exists for independently tessellated, nonconformal
            # seams and must not replace an already known watertight chain.
            if pair in curves_by_pair:
                continue
            for loop in patch_loops[first.patch_id]:
                near = np.zeros(len(loop), dtype=bool)
                for other in second_loops:
                    near |= _points_near_polyline(loop, other, tolerance * 1.5)
                for run in _cyclic_true_runs(near):
                    if len(run) >= 2:
                        geometric.append(loop[run])
            if not geometric:
                continue
            curves_by_pair[pair] = geometric

    result: list[SurfaceAdjacency] = []
    for (first_id, second_id), curves in sorted(curves_by_pair.items()):
        result.append(
            SurfaceAdjacency(
                first_patch_id=first_id,
                second_patch_id=second_id,
                boundary_curves=curves,
            )
        )
    return result


class _GraphMeshView:
    """Retain mesh properties for one read-only recognition pass."""

    def __init__(self, mesh: object):
        self._mesh = mesh

    def __getattr__(self, name: str):
        value = getattr(self._mesh, name)
        setattr(self, name, value)
        return value


def detect_surface_graph(
    data: MeshData,
    *,
    distance_tolerance: float | None = None,
    normal_tolerance_degrees: float = 5.0,
    smooth_angle_degrees: float = 30.0,
    minimum_area_ratio: float = 0.0002,
    abort_fragmented: bool = False,
) -> SurfaceGraph:
    """Recognize elementary analytic surfaces and retain all residual patches.

    With ``abort_fragmented``, raise ``DenseFacetingAbort`` as soon as plane
    detection or the smooth-component split shows fragmented recognition (see
    ``_is_fragmented``); each later stage only adds surfaces. Completed
    results are unaffected.

    Surface equations are solved against unique mesh nodes. Triangle topology is
    used only to establish connected neighborhoods and estimate orientation; a
    triangle is never itself considered a candidate CAD surface. Locally planar
    facets that continue through a smooth node field remain grouped so their
    combined nodes compete as cylinders, cones, spheres and tori. Everything
    else becomes one node-constrained freeform region, and every input face is
    assigned to exactly one fitted surface.
    """

    mesh = data.mesh
    if not hasattr(mesh, "face_adjacency") or len(mesh.faces) == 0:
        return SurfaceGraph()
    tolerance = (
        float(distance_tolerance)
        if distance_tolerance is not None
        else max(data.diagonal * 0.0003, 1e-7)
    )
    cache = getattr(data, "section_cache", None)
    cache_key = (
        "surface-graph-v62:"
        f"{tolerance:.12g}:"
        f"{normal_tolerance_degrees:.8g}:"
        f"{smooth_angle_degrees:.8g}:"
        f"{minimum_area_ratio:.8g}",
        0.0,
    )
    if isinstance(cache, dict) and cache_key in cache:
        return cache[cache_key]
    mesh = _GraphMeshView(mesh)
    data = copy(data)
    data.mesh = mesh
    minimum_area = max(
        float(mesh.area) * minimum_area_ratio,
        data.diagonal**2 * 1e-7,
    )
    if len(mesh.faces) >= 60_000:
        coplanar_components = _coplanar_components(mesh, tolerance)
        planar_patches = _detect_planar_patches(
            data,
            coplanar_components,
            tolerance,
            minimum_area,
            smooth_angle_degrees,
        )
    else:
        local_components = _locally_coplanar_components(mesh, tolerance)
        local_planes = _detect_planar_patches(
            data,
            local_components,
            tolerance,
            minimum_area,
            smooth_angle_degrees,
        )
        strict_components = _coplanar_components(mesh, tolerance)
        strict_planes = _detect_planar_patches(
            data,
            strict_components,
            tolerance,
            minimum_area,
            smooth_angle_degrees,
        )
        count_limit = max(len(local_planes) * 2, len(local_planes) + 2)
        bounded_strict_gain = len(local_planes) < len(strict_planes) <= count_limit
        if bounded_strict_gain or (
            len(strict_planes) > count_limit and _recovers_dominant_planes(
                mesh, local_components, local_planes, strict_planes, tolerance,
            )
        ):
            coplanar_components, planar_patches = strict_components, strict_planes
        else:
            coplanar_components, planar_patches = local_components, local_planes
    if abort_fragmented and _is_fragmented(len(mesh.faces), len(planar_patches)):
        raise DenseFacetingAbort(
            f"plane detection split the model into {len(planar_patches):,} surfaces of "
            f"{len(mesh.faces) / len(planar_patches):.1f} triangles on average"
        )
    face_patch_ids = np.full(len(mesh.faces), "", dtype=object)
    for patch in planar_patches:
        face_patch_ids[patch.face_indices] = patch.patch_id

    available = face_patch_ids == ""
    all_components = _smooth_components(
        mesh,
        available,
        smooth_angle_degrees,
    )
    components = [
        face_indices
        for face_indices in all_components
        if np.any(available[face_indices])
    ]
    if abort_fragmented and _is_fragmented(
        int(np.count_nonzero(available)), len(components) + len(planar_patches),
    ):
        # Each smooth component becomes at least one fitted surface.
        raise DenseFacetingAbort(
            f"recognition split the model into at least {len(components) + len(planar_patches):,} "
            "surfaces of a few triangles each"
        )
    recognized: dict[
        str,
        list[CylindricalPatch | ConicalPatch | SphericalPatch | ToroidalPatch],
    ] = {"cylinder": [], "cone": [], "sphere": [], "torus": []}
    extrusion_patches: list[LinearExtrusionPatch] = []
    freeform_patches: list[FreeformPatch] = []
    counters = {"cylinder": 0, "cone": 0, "sphere": 0, "torus": 0}
    for face_indices in sorted(
        components,
        key=lambda indices: -float(np.sum(mesh.area_faces[indices])),
    ):
        face_indices = face_indices[available[face_indices]]
        if len(face_indices) == 0:
            continue
        area = float(np.sum(mesh.area_faces[face_indices]))
        fit = (
            _fit_component(
                data,
                face_indices,
                tolerance,
                normal_tolerance_degrees,
            )
            if len(face_indices) >= 8 and area >= minimum_area
            else None
        )
        if fit is None:
            extrusion = (
                _fit_linear_extrusion_patch(
                    mesh,
                    face_indices,
                    tolerance,
                    normal_tolerance_degrees,
                    len(extrusion_patches) + 1,
                )
                if area >= minimum_area
                else None
            )
            if extrusion is not None:
                extrusion_patches.append(extrusion)
                face_patch_ids[face_indices] = extrusion.patch_id
                continue
            # Do not parameterize residuals into bounded-normal charts before
            # primitive extraction.  A tangent CAD chain may contain a crease
            # elsewhere, and charting the entire component here hides complete
            # cylinders and tori from the later point-consensus passes.
            for chart in [face_indices]:
                index = len(freeform_patches) + 1
                patch = FreeformPatch(
                    patch_id=f"freeform-{index:03d}",
                    face_indices=chart,
                    vertex_indices=np.unique(mesh.faces[chart]),
                    area=float(np.sum(mesh.area_faces[chart])),
                    boundary_loops=_boundary_loops(mesh, chart),
                )
                freeform_patches.append(patch)
                face_patch_ids[chart] = patch.patch_id
            continue
        else:
            counters[fit.kind] += 1
            patch = _make_analytic_patch(
                mesh,
                fit,
                face_indices,
                counters[fit.kind],
            )
            recognized[fit.kind].append(patch)
        face_patch_ids[face_indices] = patch.patch_id

    # A tangent cone and toroidal round can be one smooth component. Its
    # original circular rims and tessellation rows survive until local peeling.
    unresolved = []
    for patch in freeform_patches:
        pieces = _blended_cone_regions(
            data, patch.face_indices, patch.boundary_loops, tolerance,
            normal_tolerance_degrees, minimum_area,
        )
        if not pieces:
            unresolved.append(patch)
            continue
        for fit, region in pieces:
            counters[fit.kind] += 1
            primitive = _make_analytic_patch(mesh, fit, region, counters[fit.kind])
            recognized[fit.kind].append(primitive)
            face_patch_ids[region] = primitive.patch_id
    freeform_patches = unresolved

    base_cylinders = [
        patch
        for patch in recognized["cylinder"]
        if isinstance(patch, CylindricalPatch)
    ]
    if freeform_patches:
        original_freeforms = freeform_patches
        for patch in original_freeforms:
            face_patch_ids[patch.face_indices] = ""
        freeform_patches, tangent_cylinders, revolution_patches = (
            _split_tangent_swept_surfaces(
                data,
                original_freeforms,
                extrusion_patches,
                base_cylinders,
                tolerance,
                normal_tolerance_degrees,
                minimum_area,
            )
        )
        base_cylinders.extend(tangent_cylinders)
        # A general revolution is a useful hypothesis, but it is less specific
        # than an elementary torus.  Keep its support unresolved until local
        # cylinder/torus consensus has had a chance to claim exact subsets.
        for revolution in revolution_patches:
            freeform_patches.append(
                FreeformPatch(
                    patch_id="",
                    face_indices=revolution.face_indices,
                    vertex_indices=revolution.vertex_indices,
                    area=revolution.area,
                    boundary_loops=revolution.boundary_loops,
                )
            )
        revolution_patches = []
        for patch in [
            *freeform_patches,
            *tangent_cylinders,
            *extrusion_patches,
        ]:
            face_patch_ids[patch.face_indices] = patch.patch_id
    else:
        revolution_patches = []

    # Whole meridian runs are stronger evidence than local approximating
    # cylinders on a fine cone. Use an independently supported coaxial axis
    # before local consensus can fragment that source profile. The atomic
    # partition retains every original primitive/node/normal/level check.
    profile_axis = (
        _coaxial_cylinder_axis(base_cylinders, data.diagonal, tolerance)
        if freeform_patches else None
    )
    if freeform_patches and profile_axis is not None:
        retained_profiles: list[FreeformPatch] = []
        counters["cylinder"] = len(base_cylinders)
        counters["cone"] = len(recognized["cone"])
        for original in freeform_patches:
            pieces = _coaxial_profile_regions(
                data, original.face_indices, profile_axis, tolerance,
                normal_tolerance_degrees, minimum_area,
            )
            if not pieces:
                retained_profiles.append(original)
                continue
            for fit, component in pieces:
                counters[fit.kind] += 1
                primitive = _make_analytic_patch(mesh, fit, component, counters[fit.kind])
                if fit.kind == "cylinder":
                    base_cylinders.append(primitive)
                else:
                    recognized[fit.kind].append(primitive)
                face_patch_ids[component] = primitive.patch_id
        freeform_patches = retained_profiles

    # A provisional general extrusion can itself be a tangent chain of
    # elementary cylinders. Primitive supports are more editable and much
    # cheaper to trim than one dense swept B-spline, so peel exact local
    # cylinders before accepting the less-specific extrusion hypothesis.
    if extrusion_patches:
        original_extrusions = extrusion_patches
        for patch in original_extrusions:
            face_patch_ids[patch.face_indices] = ""
        retained_extrusions: list[LinearExtrusionPatch] = []
        next_extrusion_index = (
            max(
                (
                    int(patch.patch_id.rsplit("-", 1)[-1])
                    for patch in original_extrusions
                    if patch.patch_id.rsplit("-", 1)[-1].isdigit()
                ),
                default=0,
            )
            + 1
        )
        counters["cylinder"] = len(base_cylinders)
        for original in original_extrusions:
            detected = _extrusion_profile_cylinder_regions(
                data,
                original,
                tolerance,
                normal_tolerance_degrees,
            )
            if detected:
                claimed = {
                    int(face)
                    for _, component in detected
                    for face in component
                }
                available_residuals = np.zeros(len(mesh.faces), dtype=bool)
                available_residuals[
                    np.asarray(
                        [
                            face
                            for face in original.face_indices
                            if int(face) not in claimed
                        ],
                        dtype=np.int64,
                    )
                ] = True
                residual_components = _smooth_components(
                    mesh,
                    available_residuals,
                    30.0,
                )
            elif len(original.face_indices) >= 20:
                detected, residual_components = _extract_local_analytic_regions(
                    data,
                    original.face_indices,
                    tolerance,
                    normal_tolerance_degrees,
                    max(minimum_area * 0.25, original.area * 0.01),
                )
            else:
                detected, residual_components = [], [original.face_indices]
            if not detected:
                retained_extrusions.append(original)
                face_patch_ids[original.face_indices] = original.patch_id
                continue
            for fit, component in detected:
                counters[fit.kind] += 1
                analytic_patch = _make_analytic_patch(
                    mesh,
                    fit,
                    component,
                    counters[fit.kind],
                )
                if fit.kind == "cylinder":
                    base_cylinders.append(analytic_patch)
                else:
                    recognized[fit.kind].append(analytic_patch)
                face_patch_ids[component] = analytic_patch.patch_id
            for component in residual_components:
                if len(component) == 0:
                    continue
                residual_area = float(np.sum(mesh.area_faces[component]))
                refitted = _fit_linear_extrusion_patch(
                    mesh,
                    component,
                    tolerance,
                    normal_tolerance_degrees,
                    next_extrusion_index,
                )
                if refitted is not None:
                    next_extrusion_index += 1
                    retained_extrusions.append(refitted)
                    face_patch_ids[component] = refitted.patch_id
                    continue
                residual_patch = FreeformPatch(
                    patch_id=f"freeform-{len(freeform_patches) + 1:03d}",
                    face_indices=component,
                    vertex_indices=np.unique(mesh.faces[component]),
                    area=residual_area,
                    boundary_loops=_boundary_loops(mesh, component),
                )
                freeform_patches.append(residual_patch)
                face_patch_ids[component] = residual_patch.patch_id
        extrusion_patches = retained_extrusions

    # A smooth connected STL region can cross several tangent CAD faces.  A
    # single global primitive fit then fails even though sizeable subsets are
    # exact cylinders, cones, spheres, or tori.  Recover those subsets with
    # deterministic local-sample consensus and validate them against the full
    # node/normal field. Multi-scale samples keep the pass useful for both
    # small transition surfaces and large tangent chains.
    aggressive_local_consensus = bool(planar_patches or len(mesh.faces) >= 60_000)
    if aggressive_local_consensus and any(
        len(patch.face_indices) >= 20 for patch in freeform_patches
    ):
        original_freeforms = freeform_patches
        for patch in original_freeforms:
            face_patch_ids[patch.face_indices] = ""
        freeform_patches = []
        counters["cylinder"] = len(base_cylinders)
        for kind in ("cone", "sphere", "torus"):
            counters[kind] = len(recognized[kind])
        for original in sorted(original_freeforms, key=lambda patch: -patch.area):
            if len(original.face_indices) < 20:
                detected: list[tuple[_AnalyticFit, np.ndarray]] = []
                residual_components = [original.face_indices]
            else:
                detected, residual_components = _extract_local_analytic_regions(
                    data,
                    original.face_indices,
                    tolerance,
                    normal_tolerance_degrees,
                    max(minimum_area * 0.25, original.area * 0.01),
                )
            for fit, component in detected:
                counters[fit.kind] += 1
                analytic_patch = _make_analytic_patch(
                    mesh,
                    fit,
                    component,
                    counters[fit.kind],
                )
                if fit.kind == "cylinder":
                    base_cylinders.append(analytic_patch)
                else:
                    recognized[fit.kind].append(analytic_patch)
                face_patch_ids[component] = analytic_patch.patch_id
            for component in residual_components:
                if len(component) == 0:
                    continue
                index = len(freeform_patches) + 1
                residual_patch = FreeformPatch(
                    patch_id=f"freeform-{index:03d}",
                    face_indices=component,
                    vertex_indices=np.unique(mesh.faces[component]),
                    area=float(np.sum(mesh.area_faces[component])),
                    boundary_loops=_boundary_loops(mesh, component),
                )
                freeform_patches.append(residual_patch)
                face_patch_ids[component] = residual_patch.patch_id

    if aggressive_local_consensus and any(
        len(patch.face_indices) >= 40 for patch in freeform_patches
    ):
        original_freeforms = freeform_patches
        for patch in original_freeforms:
            face_patch_ids[patch.face_indices] = ""
        freeform_patches = []
        counters["torus"] = len(recognized["torus"])
        for original in sorted(original_freeforms, key=lambda patch: -patch.area):
            if len(original.face_indices) < 40:
                detected_tori: list[tuple[_AnalyticFit, np.ndarray]] = []
                residual_components = [original.face_indices]
            else:
                detected_tori, residual_components = _extract_local_torus_regions(
                    data,
                    original.face_indices,
                    tolerance,
                    normal_tolerance_degrees,
                    max(minimum_area * 0.25, original.area * 0.002),
                )
            for fit, component in detected_tori:
                counters["torus"] += 1
                torus_patch = _make_analytic_patch(
                    mesh,
                    fit,
                    component,
                    counters["torus"],
                )
                recognized["torus"].append(torus_patch)
                face_patch_ids[component] = torus_patch.patch_id
            for component in residual_components:
                if len(component) == 0:
                    continue
                index = len(freeform_patches) + 1
                residual_patch = FreeformPatch(
                    patch_id=f"freeform-{index:03d}",
                    face_indices=component,
                    vertex_indices=np.unique(mesh.faces[component]),
                    area=float(np.sum(mesh.area_faces[component])),
                    boundary_loops=_boundary_loops(mesh, component),
                )
                freeform_patches.append(residual_patch)
                face_patch_ids[component] = residual_patch.patch_id

    # Toroidal fillets can dominate every local neighborhood around a tangent
    # cylinder.  Once those tori have been peeled, retry cylinder consensus on
    # the exposed residual rather than permanently accepting an order-dependent
    # miss from the first analytic pass.
    if aggressive_local_consensus and freeform_patches:
        original_freeforms = freeform_patches
        for patch in original_freeforms:
            face_patch_ids[patch.face_indices] = ""
        freeform_patches = []
        counters["cylinder"] = len(base_cylinders)
        for original in sorted(original_freeforms, key=lambda patch: -patch.area):
            direct = (
                _fit_component(
                    data,
                    original.face_indices,
                    tolerance,
                    normal_tolerance_degrees,
                    allowed_kinds=("cylinder",),
                )
                if len(original.face_indices) >= 8 and original.area >= minimum_area
                else None
            )
            if direct is not None:
                detected_cylinders = [(direct, original.face_indices)]
                residual_components: list[np.ndarray] = []
            elif len(original.face_indices) >= 20:
                detected_cylinders, residual_components = (
                    _extract_local_analytic_regions(
                        data,
                        original.face_indices,
                        tolerance,
                        normal_tolerance_degrees,
                        max(minimum_area * 0.25, original.area * 0.01),
                    )
                )
            else:
                detected_cylinders = []
                residual_components = [original.face_indices]
            for fit, component in detected_cylinders:
                counters["cylinder"] += 1
                cylinder_patch = _make_analytic_patch(
                    mesh,
                    fit,
                    component,
                    counters["cylinder"],
                )
                base_cylinders.append(cylinder_patch)
                face_patch_ids[component] = cylinder_patch.patch_id
            for component in residual_components:
                if len(component) == 0:
                    continue
                index = len(freeform_patches) + 1
                residual_patch = FreeformPatch(
                    patch_id=f"freeform-{index:03d}",
                    face_indices=component,
                    vertex_indices=np.unique(mesh.faces[component]),
                    area=float(np.sum(mesh.area_faces[component])),
                    boundary_loops=_boundary_loops(mesh, component),
                )
                freeform_patches.append(residual_patch)
                face_patch_ids[component] = residual_patch.patch_id

    torus_candidates = [
        patch
        for patch in recognized["torus"]
        if isinstance(patch, ToroidalPatch)
    ]
    if len(torus_candidates) >= 2:
        for patch in torus_candidates:
            face_patch_ids[patch.face_indices] = ""
        merged_tori, rejected_torus_faces = _merge_adjacent_torus_patches(
            data,
            torus_candidates,
            tolerance,
            normal_tolerance_degrees,
        )
        recognized["torus"] = merged_tori
        for patch in merged_tori:
            face_patch_ids[patch.face_indices] = patch.patch_id
        for component in rejected_torus_faces:
            index = len(freeform_patches) + 1
            residual_patch = FreeformPatch(
                patch_id=f"freeform-{index:03d}",
                face_indices=component,
                vertex_indices=np.unique(mesh.faces[component]),
                area=float(np.sum(mesh.area_faces[component])),
                boundary_loops=_boundary_loops(mesh, component),
            )
            freeform_patches.append(residual_patch)
            face_patch_ids[component] = residual_patch.patch_id

    # Grow accepted analytic equations across any provisional revolution or
    # freeform faces that satisfy the same all-node equation.  This repairs
    # small order-dependent boundary fragments without relaxing the fit.
    residual_groups = [
        patch.face_indices
        for patch in [*revolution_patches, *freeform_patches]
        if len(patch.face_indices)
    ]
    if residual_groups:
        residual_faces = set(
            int(value) for value in np.unique(np.concatenate(residual_groups))
        )
        for patch in [*revolution_patches, *freeform_patches]:
            face_patch_ids[patch.face_indices] = ""
        revolution_patches = []
        freeform_patches = []

        def connected_growth(
            base_faces: np.ndarray,
            accepted_faces: np.ndarray,
        ) -> np.ndarray:
            mask = np.zeros(len(mesh.faces), dtype=bool)
            mask[base_faces] = True
            mask[accepted_faces] = True
            base_set = set(int(value) for value in base_faces)
            components = _smooth_components(mesh, mask, 30.0)
            return max(
                components,
                key=lambda component: sum(
                    int(value) in base_set for value in component
                ),
                default=np.asarray(base_faces, dtype=np.int64),
            )

        for patch in planar_patches:
            if not residual_faces:
                break
            candidates = np.asarray(sorted(residual_faces), dtype=np.int64)
            face_points = np.asarray(mesh.vertices[mesh.faces[candidates]], dtype=float)
            distances = np.max(
                np.abs(np.einsum("fvi,i->fv", face_points - patch.origin, patch.normal)),
                axis=1,
            )
            alignment = np.abs(
                np.asarray(mesh.face_normals[candidates], dtype=float) @ patch.normal
            )
            accepted = candidates[
                (distances <= max(tolerance * 0.1, 1e-8))
                & (alignment >= math.cos(math.radians(0.25)))
            ]
            if len(accepted) == 0:
                continue
            grown = connected_growth(patch.face_indices, accepted)
            additions = np.asarray(
                [value for value in grown if int(value) in residual_faces],
                dtype=np.int64,
            )
            if len(additions) == 0:
                continue
            patch.face_indices = np.unique(np.r_[patch.face_indices, additions])
            patch.vertex_indices = np.unique(mesh.faces[patch.face_indices])
            patch.area = float(np.sum(mesh.area_faces[patch.face_indices]))
            patch.boundary_loops_3d = _boundary_loops(mesh, patch.face_indices)
            patch.boundary_loops = [
                np.column_stack(
                    (
                        (loop - patch.origin) @ patch.x_direction,
                        (loop - patch.origin) @ patch.y_direction,
                    )
                )
                for loop in patch.boundary_loops_3d
            ]
            polygons = [
                Polygon(loop).buffer(0)
                for loop in patch.boundary_loops
                if len(loop) >= 4 and Polygon(loop).area > 0
            ]
            patch.polygon = (
                max(polygons, key=lambda polygon: polygon.area)
                if polygons
                else None
            )
            for value in additions:
                residual_faces.discard(int(value))
            face_patch_ids[additions] = patch.patch_id

        analytic_growth: list[tuple[_AnalyticFit, CylindricalPatch | ToroidalPatch]] = []
        for patch in base_cylinders:
            analytic_growth.append(
                (
                    _AnalyticFit(
                        kind="cylinder",
                        parameters={
                            "origin": patch.origin,
                            "axis": patch.axis,
                            "radius": patch.radius,
                            "start": patch.start,
                            "end": patch.end,
                        },
                        rms_error=patch.rms_error,
                        max_error=patch.max_error,
                        normal_error_degrees=patch.normal_error_degrees,
                        score=0.0,
                    ),
                    patch,
                )
            )
        for patch in recognized["torus"]:
            if not isinstance(patch, ToroidalPatch):
                continue
            analytic_growth.append(
                (
                    _AnalyticFit(
                        kind="torus",
                        parameters={
                            "center": patch.center,
                            "axis": patch.axis,
                            "major_radius": patch.major_radius,
                            "minor_radius": patch.minor_radius,
                        },
                        rms_error=patch.rms_error,
                        max_error=patch.max_error,
                        normal_error_degrees=patch.normal_error_degrees,
                        score=0.0,
                    ),
                    patch,
                )
            )
        for fit, patch in analytic_growth:
            if not residual_faces:
                break
            candidates = np.asarray(sorted(residual_faces), dtype=np.int64)
            proposal_tolerance = (
                tolerance * 4 if isinstance(patch, ToroidalPatch) else tolerance
            )
            accepted = _analytic_inlier_faces(
                fit,
                mesh,
                candidates,
                proposal_tolerance,
                normal_tolerance_degrees,
            )
            if len(accepted) == 0:
                continue
            grown = connected_growth(patch.face_indices, accepted)
            additions = np.asarray(
                [value for value in grown if int(value) in residual_faces],
                dtype=np.int64,
            )
            if len(additions) == 0:
                continue
            if isinstance(patch, ToroidalPatch) and proposal_tolerance > tolerance:
                proposed_union = np.unique(
                    np.r_[patch.face_indices, additions]
                ).astype(np.int64)
                refined = _fit_component(
                    data,
                    proposed_union,
                    tolerance,
                    normal_tolerance_degrees,
                    torus_max_nfev=180,
                    allowed_kinds=("torus",),
                )
                if refined is None:
                    accepted = _analytic_inlier_faces(
                        fit,
                        mesh,
                        additions,
                        tolerance,
                        normal_tolerance_degrees,
                    )
                    additions = accepted
                else:
                    confirmed = _analytic_inlier_faces(
                        refined,
                        mesh,
                        proposed_union,
                        tolerance,
                        normal_tolerance_degrees,
                    )
                    confirmed_set = set(int(value) for value in confirmed)
                    base_fraction = sum(
                        int(value) in confirmed_set for value in patch.face_indices
                    ) / len(patch.face_indices)
                    if base_fraction < 0.95:
                        continue
                    additions = np.asarray(
                        [value for value in additions if int(value) in confirmed_set],
                        dtype=np.int64,
                    )
                    if len(additions):
                        patch.center = np.asarray(refined.parameters["center"], dtype=float)
                        patch.axis = np.asarray(refined.parameters["axis"], dtype=float)
                        patch.major_radius = float(refined.parameters["major_radius"])
                        patch.minor_radius = float(refined.parameters["minor_radius"])
                        patch.rms_error = refined.rms_error
                        patch.max_error = refined.max_error
                        patch.normal_error_degrees = refined.normal_error_degrees
            if len(additions) == 0:
                continue
            patch.face_indices = np.unique(np.r_[patch.face_indices, additions])
            patch.vertex_indices = np.unique(mesh.faces[patch.face_indices])
            patch.area = float(np.sum(mesh.area_faces[patch.face_indices]))
            patch.boundary_loops = _boundary_loops(mesh, patch.face_indices)
            if isinstance(patch, CylindricalPatch):
                points = np.asarray(mesh.vertices[patch.vertex_indices], dtype=float)
                axial = (points - patch.origin) @ patch.axis
                patch.start, patch.end = float(np.min(axial)), float(np.max(axial))
            for value in additions:
                residual_faces.discard(int(value))
            face_patch_ids[additions] = patch.patch_id

        residual_mask = np.zeros(len(mesh.faces), dtype=bool)
        if residual_faces:
            residual_mask[np.asarray(sorted(residual_faces), dtype=np.int64)] = True
        for component in _smooth_components(mesh, residual_mask, 30.0):
            index = len(freeform_patches) + 1
            residual_patch = FreeformPatch(
                patch_id=f"freeform-{index:03d}",
                face_indices=component,
                vertex_indices=np.unique(mesh.faces[component]),
                area=float(np.sum(mesh.area_faces[component])),
                boundary_loops=_boundary_loops(mesh, component),
            )
            freeform_patches.append(residual_patch)
            face_patch_ids[component] = residual_patch.patch_id

    # Removing robustly validated cylinders exposes formerly tangent fillet
    # bands as complete regions. Refit those whole regions now, preferring an
    # elementary torus and then a general node-profile revolution. This stage
    # never subdivides a residual, so a failed proposal cannot fragment it.
    if freeform_patches:
        original_freeforms = freeform_patches
        for patch in original_freeforms:
            face_patch_ids[patch.face_indices] = ""
        freeform_patches = []
        counters["torus"] = len(recognized["torus"])
        for original in sorted(original_freeforms, key=lambda patch: -patch.area):
            torus_fit = (
                _fit_component(
                    data,
                    original.face_indices,
                    tolerance,
                    normal_tolerance_degrees,
                    torus_max_nfev=120,
                    allowed_kinds=("torus",),
                )
                if len(original.face_indices) >= 8 and original.area >= minimum_area
                else None
            )
            if torus_fit is not None:
                counters["torus"] += 1
                torus_patch = _make_analytic_patch(
                    mesh,
                    torus_fit,
                    original.face_indices,
                    counters["torus"],
                )
                recognized["torus"].append(torus_patch)
                face_patch_ids[torus_patch.face_indices] = torus_patch.patch_id
                continue
            revolution = (
                _fit_surface_of_revolution_patch(
                    mesh,
                    original.face_indices,
                    tolerance,
                    normal_tolerance_degrees,
                    len(revolution_patches) + 1,
                )
                if original.area >= minimum_area
                else None
            )
            if revolution is not None:
                pieces = _piecewise_linear_revolution_regions(
                    data, revolution, tolerance, normal_tolerance_degrees, minimum_area,
                )
                if pieces:
                    for fit, component in pieces:
                        existing = base_cylinders if fit.kind == "cylinder" else recognized["cone"]
                        index = max(
                            (int(patch.patch_id.rsplit("-", 1)[-1]) for patch in existing),
                            default=0,
                        ) + 1
                        primitive = _make_analytic_patch(mesh, fit, component, index)
                        existing.append(primitive)
                        face_patch_ids[component] = primitive.patch_id
                else:
                    revolution_patches.append(revolution)
                    face_patch_ids[revolution.face_indices] = revolution.patch_id
                continue
            # Primitive extraction is complete, so it is now safe to split a
            # genuinely non-analytic residual at creases into fit-friendly
            # freeform charts.  Delaying this operation is what lets tangent
            # cylinders and tori be recognized as whole mathematical supports.
            for chart in _freeform_charts(
                mesh,
                original.face_indices,
                smooth_angle_degrees,
            ):
                index = len(freeform_patches) + 1
                residual = FreeformPatch(
                    patch_id=f"freeform-{index:03d}",
                    face_indices=chart,
                    vertex_indices=np.unique(mesh.faces[chart]),
                    area=float(np.sum(mesh.area_faces[chart])),
                    boundary_loops=_boundary_loops(mesh, chart),
                )
                freeform_patches.append(residual)
                face_patch_ids[chart] = residual.patch_id

    # Sub-minimum-area remnants are often tessellation strips left between two
    # already accepted supports. Snap one only when an adjacent analytic
    # equation stays within three fitting tolerances over every node.
    if freeform_patches:
        analytic_by_id: dict[str, PlanarPatch | CylindricalPatch | ToroidalPatch] = {
            patch.patch_id: patch
            for patch in [*planar_patches, *base_cylinders, *recognized["torus"]]
            if isinstance(patch, (PlanarPatch, CylindricalPatch, ToroidalPatch))
        }
        retained_freeforms: list[FreeformPatch] = []
        for residual in freeform_patches:
            if residual.area > minimum_area:
                retained_freeforms.append(residual)
                continue
            residual_set = set(int(value) for value in residual.face_indices)
            neighbor_ids: set[str] = set()
            adjacency = np.asarray(mesh.face_adjacency, dtype=np.int64)
            residual_membership = np.zeros(len(mesh.faces), dtype=bool)
            residual_membership[residual.face_indices] = True
            crossing_adjacency = adjacency[
                residual_membership[adjacency[:, 0]] != residual_membership[adjacency[:, 1]]
            ]
            for raw_first, raw_second in crossing_adjacency:
                first, second = int(raw_first), int(raw_second)
                if first in residual_set and second not in residual_set:
                    neighbor_ids.add(str(face_patch_ids[second]))
                elif second in residual_set and first not in residual_set:
                    neighbor_ids.add(str(face_patch_ids[first]))
            points = np.asarray(mesh.vertices[residual.vertex_indices], dtype=float)
            candidates: list[
                tuple[float, float, PlanarPatch | CylindricalPatch | ToroidalPatch]
            ] = []
            for patch_id in neighbor_ids:
                patch = analytic_by_id.get(patch_id)
                if isinstance(patch, PlanarPatch):
                    errors = np.abs((points - patch.origin) @ patch.normal)
                    # A tiny region is not planar merely because flattening it
                    # moves little material. Preserve the original plane-fit
                    # node and normal limits when changing its owner.
                    normal_error = _normal_error_degrees(
                        np.asarray(mesh.face_normals[residual.face_indices]),
                        np.tile(patch.normal, (len(residual.face_indices), 1)),
                    )
                    if (float(np.max(errors)) > max(tolerance * 0.1, 1e-8)
                            or normal_error > 0.25):
                        continue
                elif isinstance(patch, CylindricalPatch):
                    relative = points - patch.origin
                    axial = relative @ patch.axis
                    radial = relative - np.outer(axial, patch.axis)
                    errors = np.abs(np.linalg.norm(radial, axis=1) - patch.radius)
                elif isinstance(patch, ToroidalPatch):
                    relative = points - patch.center
                    axial = relative @ patch.axis
                    radial = np.linalg.norm(
                        relative - np.outer(axial, patch.axis),
                        axis=1,
                    )
                    errors = np.abs(
                        np.hypot(radial - patch.major_radius, axial)
                        - patch.minor_radius
                    )
                else:
                    continue
                candidates.append(
                    (
                        float(np.max(errors)),
                        float(np.sqrt(np.mean(errors**2))),
                        patch,
                    )
                )
            best = min(candidates, key=lambda item: (item[0], item[1]), default=None)
            if best is None or best[0] > tolerance * 3 or best[1] > tolerance * 2:
                retained_freeforms.append(residual)
                continue
            target = best[2]
            target.face_indices = np.unique(
                np.r_[target.face_indices, residual.face_indices]
            ).astype(np.int64)
            target.vertex_indices = np.unique(mesh.faces[target.face_indices])
            target.area = float(np.sum(mesh.area_faces[target.face_indices]))
            loops_3d = _boundary_loops(mesh, target.face_indices)
            if isinstance(target, PlanarPatch):
                support = np.asarray(mesh.vertices[target.vertex_indices], dtype=float)
                target.rms_error, target.max_error = _fit_statistics(
                    np.abs((support - target.origin) @ target.normal),
                )
                target.normal_error_degrees = _normal_error_degrees(
                    np.asarray(mesh.face_normals[target.face_indices]),
                    np.tile(target.normal, (len(target.face_indices), 1)),
                )
                target.boundary_loops_3d = loops_3d
                target.boundary_loops = [
                    np.column_stack(
                        (
                            (loop - target.origin) @ target.x_direction,
                            (loop - target.origin) @ target.y_direction,
                        )
                    )
                    for loop in loops_3d
                ]
            else:
                target.boundary_loops = loops_3d
                if isinstance(target, CylindricalPatch):
                    target_points = np.asarray(
                        mesh.vertices[target.vertex_indices],
                        dtype=float,
                    )
                    axial = (target_points - target.origin) @ target.axis
                    target.start, target.end = float(np.min(axial)), float(np.max(axial))
            face_patch_ids[residual.face_indices] = target.patch_id
        freeform_patches = retained_freeforms
        for index, patch in enumerate(freeform_patches, start=1):
            patch.patch_id = f"freeform-{index:03d}"
            face_patch_ids[patch.face_indices] = patch.patch_id

    # A filleted part's edge rounds and corner blends meet tangentially, so the
    # whole blend network can survive as one smooth freeform residual. Peel it
    # into cylinders, cones, spheres and tori, but only adopt the result when those
    # primitives claim nearly the entire residual. A partial peel of a genuine
    # freeform would only replace one fitted surface with unrelated fragments.
    if freeform_patches:
        retained_freeforms = []
        for original in freeform_patches:
            indices = np.asarray(original.face_indices, dtype=np.int64)
            if len(indices) < BLEND_NETWORK_MINIMUM_FACES:
                retained_freeforms.append(original)
                continue
            if not _blend_network_probe(data, indices, tolerance, normal_tolerance_degrees):
                retained_freeforms.append(original)
                continue
            detected, residuals = _extract_local_analytic_regions(
                data, indices, tolerance, normal_tolerance_degrees,
                # Corner blends can be tiny next to the part. Each region still
                # needs 12 triangles, and the peel is adopted only at 95% coverage.
                max(minimum_area * 0.05, original.area * 0.0005),
                allowed_kinds=BLEND_NETWORK_KINDS,
                maximum_regions=BLEND_NETWORK_REGIONS,
                coverage_goal=(
                    original.area * BLEND_NETWORK_COVERAGE,
                    _coplanar_chart_area(mesh, indices),
                ),
            )
            detected, residuals = _absorb_peel_leftovers(
                data, detected, residuals, tolerance, normal_tolerance_degrees,
            )
            claimed = sum(float(np.sum(mesh.area_faces[component])) for _, component in detected)
            # Exactly planar leftovers are the flat faces between the blends;
            # the plane promotion below turns them into planes.
            claimed += sum(
                float(np.sum(mesh.area_faces[component]))
                for component in residuals
                if _is_exactly_planar(mesh, component, tolerance)
            )
            if not detected or claimed < original.area * BLEND_NETWORK_COVERAGE:
                retained_freeforms.append(original)
                continue
            for fit, component in detected:
                target = base_cylinders if fit.kind == "cylinder" else recognized[fit.kind]
                patch = _make_analytic_patch(
                    mesh, fit, component, _next_patch_index(face_patch_ids, fit.kind),
                )
                target.append(patch)
                face_patch_ids[component] = patch.patch_id
            for component in residuals:
                if len(component) == 0:
                    continue
                retained_freeforms.append(FreeformPatch(
                    patch_id="pending", face_indices=component,
                    vertex_indices=np.unique(mesh.faces[component]),
                    area=float(np.sum(mesh.area_faces[component])),
                    boundary_loops=_boundary_loops(mesh, component),
                ))
        freeform_patches = retained_freeforms
        for index, patch in enumerate(freeform_patches, start=1):
            patch.patch_id = f"freeform-{index:03d}"
            face_patch_ids[patch.face_indices] = patch.patch_id

    # Chamfered slots join two cones to tangent planes. Their combined normal
    # field has a constant axial component, but no single apex fits the whole
    # region. Seed smaller cone neighborhoods before promoting residual planes.
    if freeform_patches:
        retained_freeforms = []
        for original in freeform_patches:
            indices = original.face_indices
            if not 20 <= len(indices) <= 256:
                retained_freeforms.append(original)
                continue
            normals = np.asarray(mesh.face_normals[indices])
            mean_normal = np.mean(normals, axis=0)
            _, singular, directions = np.linalg.svd(normals - mean_normal, full_matrices=False)
            if (
                singular[0] <= 1e-12 or singular[1] / singular[0] < 0.04
                or singular[2] / max(singular[1], 1e-12) > 0.05
                or not 0.05 < abs(float(mean_normal @ directions[-1])) < 0.98
            ):
                retained_freeforms.append(original)
                continue
            detected, residuals = _extract_local_analytic_regions(
                data, indices, tolerance, normal_tolerance_degrees,
                max(minimum_area * 0.25, original.area * 0.01),
                allowed_kinds=("cone",),
            )
            if not detected:
                retained_freeforms.append(original)
                continue
            cones = [
                _make_analytic_patch(mesh, fit, component, len(recognized["cone"]) + offset)
                for offset, (fit, component) in enumerate(detected, 1)
            ]
            _regularize_axis_relations(
                mesh, planar_patches, cones, tolerance, normal_tolerance_degrees,
            )
            remaining = set(int(i) for group in residuals for i in group)
            for cone in cones:
                if remaining:
                    fit = _AnalyticFit(
                        kind="cone", parameters={
                            "axis": cone.axis, "apex": cone.apex,
                            "semi_angle": cone.semi_angle,
                        }, rms_error=cone.rms_error, max_error=cone.max_error,
                        normal_error_degrees=cone.normal_error_degrees, score=0,
                    )
                    inliers = _analytic_inlier_faces(
                        fit, mesh, np.asarray(sorted(remaining)),
                        tolerance, normal_tolerance_degrees,
                    )
                    mask = np.zeros(len(mesh.faces), dtype=bool)
                    mask[np.r_[cone.face_indices, inliers]] = True
                    grown = next(
                        group for group in _smooth_components(mesh, mask, 30.0)
                        if cone.face_indices[0] in group
                    )
                    cone.face_indices = grown
                    cone.vertex_indices = np.unique(mesh.faces[grown])
                    cone.area = float(np.sum(mesh.area_faces[grown]))
                    cone.boundary_loops = _boundary_loops(mesh, grown)
                    remaining.difference_update(int(i) for i in grown)
                recognized["cone"].append(cone)
                face_patch_ids[cone.face_indices] = cone.patch_id
            mask = np.zeros(len(mesh.faces), dtype=bool)
            if remaining:
                mask[np.asarray(sorted(remaining))] = True
            residuals = _smooth_components(mesh, mask, 30.0)
            for component in residuals:
                retained_freeforms.append(FreeformPatch(
                    patch_id="pending", face_indices=component,
                    vertex_indices=np.unique(mesh.faces[component]),
                    area=float(np.sum(mesh.area_faces[component])),
                    boundary_loops=_boundary_loops(mesh, component),
                ))
        freeform_patches = retained_freeforms
        for index, patch in enumerate(freeform_patches, start=1):
            patch.patch_id = f"freeform-{index:03d}"
            face_patch_ids[patch.face_indices] = patch.patch_id

    # The initial plane pass deliberately defers tiny facets embedded in a
    # smooth field so cylinders and fillets are not fragmented. Once those
    # curved supports have been peeled, promote any remaining exactly planar
    # chart, including a two-triangle CAD face that was below the global area
    # threshold. The all-node and normal gates prevent an organic mesh facet
    # pair from being mistaken for a plane merely because each triangle is flat.
    if freeform_patches:
        retained_freeforms = []
        normals = np.asarray(mesh.face_normals, dtype=float)
        centers = np.asarray(mesh.triangles_center, dtype=float)
        for residual in freeform_patches:
            indices = np.asarray(residual.face_indices, dtype=np.int64)
            weights = np.asarray(mesh.area_faces[indices], dtype=float)
            normal = np.average(normals[indices], axis=0, weights=weights)
            normal /= max(float(np.linalg.norm(normal)), 1e-12)
            origin = np.average(centers[indices], axis=0, weights=weights)
            vertices = np.unique(mesh.faces[indices])
            errors = np.abs((np.asarray(mesh.vertices[vertices]) - origin) @ normal)
            rms_error, max_error = _fit_statistics(errors)
            normal_error = _normal_error_degrees(
                normals[indices],
                np.tile(normal, (len(indices), 1)),
            )
            if (
                max_error > max(tolerance * PLANE_PROMOTION_NODE_FACTOR, 1e-8)
                or normal_error > PLANE_PROMOTION_NORMAL_DEGREES
                or (len(indices) == 1 and _smoothly_embedded_triangle(mesh, int(indices[0])))
            ):
                retained_freeforms.append(residual)
                continue
            plane = _promoted_plane(
                mesh, indices, origin, normal, rms_error, max_error,
                f"plane-{len(planar_patches) + 1:03d}",
            )
            planar_patches.append(plane)
            face_patch_ids[indices] = plane.patch_id
        freeform_patches = retained_freeforms
        for index, patch in enumerate(freeform_patches, start=1):
            patch.patch_id = f"freeform-{index:03d}"
            face_patch_ids[patch.face_indices] = patch.patch_id

    # Defensive coverage for non-manifold inputs whose faces did not enter a
    # connected component.  This invariant makes downstream stitching safe.
    for face_index in np.flatnonzero(face_patch_ids == ""):
        index = len(freeform_patches) + 1
        face_indices = np.asarray([face_index], dtype=np.int64)
        patch = FreeformPatch(
            patch_id=f"freeform-{index:03d}",
            face_indices=face_indices,
            vertex_indices=np.unique(mesh.faces[face_indices]),
            area=float(np.sum(mesh.area_faces[face_indices])),
            boundary_loops=_boundary_loops(mesh, face_indices),
        )
        freeform_patches.append(patch)
        face_patch_ids[face_indices] = patch.patch_id

    # Earlier primitive growth and tangent-chain splitting can leave a
    # residual that becomes a clean linear extrusion only after its final face
    # ownership is known. Refit those final connected regions before freezing
    # them as freeform; the fit itself verifies normal alignment and every
    # reduced node against the recovered profile.
    if freeform_patches:
        retained_freeforms: list[FreeformPatch] = []
        next_extrusion_index = (
            max(
                (
                    int(patch.patch_id.rsplit("-", 1)[-1])
                    for patch in extrusion_patches
                    if patch.patch_id.rsplit("-", 1)[-1].isdigit()
                ),
                default=0,
            )
            + 1
        )
        for residual in freeform_patches:
            extrusion = _fit_linear_extrusion_patch(
                mesh,
                residual.face_indices,
                tolerance,
                normal_tolerance_degrees,
                next_extrusion_index,
            )
            if extrusion is None:
                retained_freeforms.append(residual)
                continue
            extrusion_patches.append(extrusion)
            face_patch_ids[extrusion.face_indices] = extrusion.patch_id
            next_extrusion_index += 1
        freeform_patches = retained_freeforms
        for index, patch in enumerate(freeform_patches, start=1):
            patch.patch_id = f"freeform-{index:03d}"
            face_patch_ids[patch.face_indices] = patch.patch_id

    # A very small torus major radius is a common numerical degeneracy when a
    # short conical band is fit from local revolution samples. Prefer the
    # simpler cone only when a full independent cone refit validates the same
    # nodes and normals; genuine ring and spindle tori are otherwise retained.
    retained_tori: list[SurfacePatch] = []
    for patch in recognized["torus"]:
        if not isinstance(patch, ToroidalPatch) or (
            patch.major_radius >= patch.minor_radius * 0.1
        ):
            retained_tori.append(patch)
            continue
        cone_fit = _fit_component(
            data,
            patch.face_indices,
            tolerance,
            normal_tolerance_degrees,
            allowed_kinds=("cone",),
        )
        if cone_fit is None:
            retained_tori.append(patch)
            continue
        cone = _make_analytic_patch(
            mesh,
            cone_fit,
            patch.face_indices,
            len(recognized["cone"]) + 1,
        )
        recognized["cone"].append(cone)
        face_patch_ids[cone.face_indices] = cone.patch_id
    recognized["torus"] = retained_tori

    # Circular profiles are elementary cylinders, even when they were found
    # only by the late extrusion recovery above. Promote them before the final
    # chord pass so neighboring planar tessellation strips can join the same
    # analytic support.
    if extrusion_patches:
        retained_extrusions: list[LinearExtrusionPatch] = []
        for extrusion in extrusion_patches:
            cylinder = _circular_extrusion_cylinder(
                extrusion,
                mesh,
                tolerance,
                normal_tolerance_degrees,
                len(base_cylinders) + 1,
            )
            if cylinder is None:
                retained_extrusions.append(extrusion)
                continue
            base_cylinders.append(cylinder)
            face_patch_ids[cylinder.face_indices] = cylinder.patch_id
        extrusion_patches = retained_extrusions

    # Some short circular profile arcs are tessellated as only three planar
    # strips and never create an extrusion candidate on their own. Recover them
    # from connected strip networks with the same circular-profile validator.
    base_cylinders.extend(
        _recover_cylinders_from_planar_strips(
            data,
            planar_patches,
            face_patch_ids,
            tolerance,
            normal_tolerance_degrees,
            len(base_cylinders) + 1,
        )
    )

    # A partial cone can be split by local consensus into several oblique
    # cylinders and short general extrusions. Recombine a smooth connected
    # group when its union passes a stricter cone fit than the ordinary
    # primitive gate. Datum-aligned cylinders are excluded, preserving real
    # bores and bosses that touch the candidate at a circular edge.
    sweep_candidates: list[CylindricalPatch | LinearExtrusionPatch] = []
    datum_normals = [
        _canonical_direction(np.asarray(patch.normal, dtype=float))
        for patch in planar_patches
    ]
    for patch in [*base_cylinders, *extrusion_patches]:
        direction = patch.axis if isinstance(patch, CylindricalPatch) else patch.direction
        datum_alignment = max(
            (abs(float(direction @ normal)) for normal in datum_normals),
            default=0.0,
        )
        if datum_alignment < math.cos(math.radians(5.0)):
            sweep_candidates.append(patch)
    if len(sweep_candidates) >= 2:
        candidate_by_id = {patch.patch_id: patch for patch in sweep_candidates}
        parent = {patch.patch_id: patch.patch_id for patch in sweep_candidates}

        def sweep_root(patch_id: str) -> str:
            while parent[patch_id] != patch_id:
                parent[patch_id] = parent[parent[patch_id]]
                patch_id = parent[patch_id]
            return patch_id

        def sweep_join(first_id: str, second_id: str) -> None:
            first_root, second_root = sweep_root(first_id), sweep_root(second_id)
            if first_root != second_root:
                parent[second_root] = first_root

        smooth_limit = math.cos(math.radians(min(smooth_angle_degrees, 10.0)))
        for first_face, second_face in np.asarray(mesh.face_adjacency, dtype=np.int64):
            first_id = str(face_patch_ids[int(first_face)])
            second_id = str(face_patch_ids[int(second_face)])
            if (
                first_id == second_id
                or first_id not in candidate_by_id
                or second_id not in candidate_by_id
            ):
                continue
            alignment = float(
                np.asarray(mesh.face_normals[int(first_face)])
                @ np.asarray(mesh.face_normals[int(second_face)])
            )
            if alignment >= smooth_limit:
                sweep_join(first_id, second_id)

        groups: dict[str, list[CylindricalPatch | LinearExtrusionPatch]] = {}
        for patch in sweep_candidates:
            groups.setdefault(sweep_root(patch.patch_id), []).append(patch)
        replaced_ids: set[str] = set()
        counters["cone"] = len(recognized["cone"])
        for group in groups.values():
            if len(group) < 2:
                continue
            combined_faces = np.unique(
                np.concatenate([patch.face_indices for patch in group])
            ).astype(np.int64)
            fit = _fit_component(
                data,
                combined_faces,
                tolerance,
                normal_tolerance_degrees,
                allowed_kinds=("cone",),
            )
            if (
                fit is None
                or fit.rms_error > tolerance * 0.25
                or fit.max_error > tolerance * 0.5
            ):
                continue
            counters["cone"] += 1
            cone = _make_analytic_patch(
                mesh,
                fit,
                combined_faces,
                counters["cone"],
            )
            if not isinstance(cone, ConicalPatch):
                continue
            recognized["cone"].append(cone)
            face_patch_ids[combined_faces] = cone.patch_id
            replaced_ids.update(patch.patch_id for patch in group)
        if replaced_ids:
            base_cylinders = [
                patch for patch in base_cylinders if patch.patch_id not in replaced_ids
            ]
            extrusion_patches = [
                patch for patch in extrusion_patches if patch.patch_id not in replaced_ids
            ]

    # Planar slots can split one conical support into disconnected sectors, so
    # the smooth-adjacency pass above never sees their combined normal span.
    # Cluster only independently validated partial-cone alternatives, refit
    # each cluster as a whole, then keep one trimmed face per original sector.
    # The strict union fit prevents unrelated bores or bosses from merging.
    partial_cone_candidates: list[
        tuple[CylindricalPatch | ConicalPatch, _AnalyticFit]
    ] = []
    for patch in [*base_cylinders, *recognized["cone"]]:
        if not isinstance(patch, (CylindricalPatch, ConicalPatch)):
            continue
        indices = np.asarray(patch.face_indices, dtype=np.int64)
        if len(indices) < 8:
            continue
        normals = np.asarray(mesh.face_normals[indices], dtype=float)
        centered = normals - np.mean(normals, axis=0)
        _, singular_values, vectors = np.linalg.svd(
            centered,
            full_matrices=False,
        )
        if (
            singular_values[1] <= 1e-12
            or singular_values[2] / singular_values[1] <= 0.30
        ):
            continue
        vertex_indices = np.unique(mesh.faces[indices])
        alternative = _fit_partial_cone(
            np.asarray(mesh.vertices[vertex_indices], dtype=float),
            np.asarray(mesh.triangles_center[indices], dtype=float),
            normals,
            _canonical_direction(vectors[-1]),
            tolerance,
            normal_tolerance_degrees,
            data.diagonal,
        )
        if alternative is not None:
            partial_cone_candidates.append((patch, alternative))

    if len(partial_cone_candidates) >= 2:
        parent = list(range(len(partial_cone_candidates)))

        def partial_root(index: int) -> int:
            while parent[index] != index:
                parent[index] = parent[parent[index]]
                index = parent[index]
            return index

        def partial_join(first: int, second: int) -> None:
            first_root, second_root = partial_root(first), partial_root(second)
            if first_root != second_root:
                parent[second_root] = first_root

        axis_limit = math.cos(math.radians(12.0))
        apex_limit = data.diagonal * 0.22
        for first in range(len(partial_cone_candidates)):
            first_fit = partial_cone_candidates[first][1]
            first_axis = np.asarray(first_fit.parameters["axis"], dtype=float)
            first_apex = np.asarray(first_fit.parameters["apex"], dtype=float)
            first_angle = float(first_fit.parameters["semi_angle"])
            for second in range(first + 1, len(partial_cone_candidates)):
                second_fit = partial_cone_candidates[second][1]
                second_axis = np.asarray(second_fit.parameters["axis"], dtype=float)
                second_apex = np.asarray(second_fit.parameters["apex"], dtype=float)
                second_angle = float(second_fit.parameters["semi_angle"])
                if abs(float(first_axis @ second_axis)) < axis_limit:
                    continue
                if abs(first_angle - second_angle) > math.radians(10.0):
                    continue
                if float(np.linalg.norm(first_apex - second_apex)) > apex_limit:
                    continue
                partial_join(first, second)

        candidate_groups: dict[int, list[CylindricalPatch | ConicalPatch]] = {}
        for index, (patch, _) in enumerate(partial_cone_candidates):
            candidate_groups.setdefault(partial_root(index), []).append(patch)
        replaced_partial_ids: set[str] = set()
        replacement_cones: list[ConicalPatch] = []
        next_cone_index = len(recognized["cone"]) + 1
        for group in candidate_groups.values():
            if len(group) < 2:
                continue
            combined_faces = np.unique(
                np.concatenate([patch.face_indices for patch in group])
            ).astype(np.int64)
            fit = _fit_component(
                data,
                combined_faces,
                tolerance,
                normal_tolerance_degrees,
                allowed_kinds=("cone",),
            )
            if (
                fit is None
                or fit.rms_error > tolerance * 0.25
                or fit.max_error > tolerance * 0.5
            ):
                continue
            for original in group:
                cone = _make_analytic_patch(
                    mesh,
                    fit,
                    original.face_indices,
                    next_cone_index,
                )
                if not isinstance(cone, ConicalPatch):
                    continue
                replacement_cones.append(cone)
                face_patch_ids[cone.face_indices] = cone.patch_id
                replaced_partial_ids.add(original.patch_id)
                next_cone_index += 1
        if replaced_partial_ids:
            base_cylinders = [
                patch
                for patch in base_cylinders
                if patch.patch_id not in replaced_partial_ids
            ]
            recognized["cone"] = [
                patch
                for patch in recognized["cone"]
                if patch.patch_id not in replaced_partial_ids
            ]
            recognized["cone"].extend(replacement_cones)

    _rebalance_tangent_cylinder_torus_boundaries(
        mesh,
        base_cylinders,
        [
            patch
            for patch in recognized["torus"]
            if isinstance(patch, ToroidalPatch)
        ],
        face_patch_ids,
        tolerance,
        normal_tolerance_degrees,
    )
    _recover_supported_residual_primitives(
        data,
        planar_patches,
        base_cylinders,
        freeform_patches,
        face_patch_ids,
        tolerance,
        normal_tolerance_degrees,
    )
    _merge_coincident_connected_cylinders(
        mesh, base_cylinders, face_patch_ids, tolerance, normal_tolerance_degrees,
    )
    _absorb_cylindrical_chord_fragments(
        mesh,
        planar_patches,
        base_cylinders,
        face_patch_ids,
        tolerance,
        normal_tolerance_degrees,
        coordinate_scale=getattr(getattr(data, "report", None), "unit_scale", 1.0),
    )
    _absorb_tangent_planar_slivers(
        mesh,
        planar_patches,
        freeform_patches,
        face_patch_ids,
        tolerance,
        normal_tolerance_degrees,
    )
    # Late primitive promotion changes the ownership on both sides of every
    # new interface. Refresh residual boundaries after all such moves so an
    # embedded planar island becomes an explicit hole instead of disappearing
    # from the surrounding smooth chart's trim topology.
    for patch in freeform_patches:
        patch.boundary_loops = _boundary_loops(mesh, patch.face_indices)
    analytic_patches: list[SurfacePatch] = [
        *planar_patches,
        *base_cylinders,
        *[
            patch
            for patch in recognized["torus"]
            if isinstance(patch, ToroidalPatch)
        ],
    ]
    # Primitive patches already grow from node residuals and connected
    # topology. A later face-label ICM can steal faces from swept/freeform
    # patches without refitting those owners, creating overlaps and malformed
    # trim loops. Keep the fitted ownership invariant instead.
    regularized = face_patch_ids
    if np.any(regularized != face_patch_ids):
        face_patch_ids = regularized
        for patch in analytic_patches:
            indices = np.flatnonzero(face_patch_ids == patch.patch_id).astype(np.int64)
            if len(indices) == 0:
                continue
            patch.face_indices = indices
            patch.vertex_indices = np.unique(mesh.faces[indices])
            patch.area = float(np.sum(mesh.area_faces[indices]))
            loops_3d = _boundary_loops(mesh, indices)
            if isinstance(patch, PlanarPatch):
                patch.boundary_loops_3d = loops_3d
                patch.boundary_loops = [
                    np.column_stack(
                        (
                            (loop - patch.origin) @ patch.x_direction,
                            (loop - patch.origin) @ patch.y_direction,
                        )
                    )
                    for loop in loops_3d
                ]
                polygons = [
                    Polygon(loop).buffer(0)
                    for loop in patch.boundary_loops
                    if len(loop) >= 4 and Polygon(loop).area > 0
                ]
                patch.polygon = (
                    max(polygons, key=lambda polygon: polygon.area)
                    if polygons
                    else None
                )
            else:
                patch.boundary_loops = loops_3d
                if isinstance(patch, CylindricalPatch):
                    points = np.asarray(mesh.vertices[patch.vertex_indices], dtype=float)
                    axial = (points - patch.origin) @ patch.axis
                    patch.start, patch.end = float(np.min(axial)), float(np.max(axial))

    # Dense tangent-fillet networks amplify minute datum rotations into large
    # changes at remote periodic trims. They need a later joint surface/edge
    # solve, so do not apply the plane-only optimizer in isolation there.
    if len(mesh.faces) < 60_000:
        _regularize_plane_relations(
            mesh,
            planar_patches,
            tolerance,
            normal_tolerance_degrees,
        )
        _regularize_axis_relations(
            mesh,
            planar_patches,
            [
                *base_cylinders,
                *[
                    patch
                    for patch in recognized["cone"]
                    if isinstance(patch, ConicalPatch)
                ],
                *[
                    patch
                    for patch in recognized["torus"]
                    if isinstance(patch, ToroidalPatch)
                ],
            ],
            tolerance,
            normal_tolerance_degrees,
        )

    # One chamfer cone can end up split between a locally fitting cylinder and
    # cone pieces on either side. Merge adjacent pieces that one cone covers.
    if recognized["cone"]:
        recognized["cone"], base_cylinders = _merge_split_cones(
            data, recognized["cone"], base_cylinders, face_patch_ids,
            tolerance, normal_tolerance_degrees,
        )

    extrusion_patches = _split_faceted_regions(
        mesh, extrusion_patches, planar_patches, face_patch_ids, tolerance,
    )
    # Analytic fits can also cover a faceted ring: the chamfer vertices of a
    # regular polygon lie on two concentric circles, and so on one sphere.
    base_cylinders = _split_faceted_regions(
        mesh, base_cylinders, planar_patches, face_patch_ids, tolerance,
    )
    for kind in ("cone", "sphere", "torus"):
        recognized[kind] = _split_faceted_regions(
            mesh, recognized[kind], planar_patches, face_patch_ids, tolerance,
        )
    freeform_patches = _split_faceted_regions(
        mesh, freeform_patches, planar_patches, face_patch_ids, tolerance,
    )
    freeform_patches = _merge_smooth_freeforms(mesh, freeform_patches, face_patch_ids)
    planar_patches, freeform_patches = _absorb_planar_islands(
        mesh, planar_patches, freeform_patches, face_patch_ids,
    )
    charted: list[FreeformPatch] = []
    for patch in freeform_patches:
        charts = _disk_charts(mesh, patch.face_indices)
        if charts is None:
            charted.append(patch)
            continue
        charted.extend(
            FreeformPatch(
                patch_id="pending", face_indices=chart,
                vertex_indices=np.unique(mesh.faces[chart]),
                area=float(np.sum(mesh.area_faces[chart])),
                boundary_loops=_boundary_loops(mesh, chart),
            )
            for chart in charts
        )
    freeform_patches = charted
    for index, patch in enumerate(freeform_patches, start=1):
        patch.patch_id = f"freeform-{index:03d}"
        face_patch_ids[patch.face_indices] = patch.patch_id
    for index, patch in enumerate(freeform_patches, start=1):
        patch.patch_id = f"freeform-{index:03d}"
        face_patch_ids[patch.face_indices] = patch.patch_id

    # A flat wall tangent to a fillet can be grown as a cylinder of enormous
    # radius, because that cylinder also fits the wall, and the fillet's first
    # sliver triangles, within tolerance. The wall is a plane, and a nearly
    # flat cylinder tangent to the fillet makes their shared trim
    # ill-conditioned. Give the slivers back to the fillet and make the wall a
    # plane under the plane promotion's strict gates.
    base_cylinders = _release_flat_cylinders(
        mesh, base_cylinders, planar_patches, face_patch_ids, tolerance,
    )
    curved_supports = [
        *base_cylinders,
        *(patch for patch in recognized["cone"] if isinstance(patch, ConicalPatch)),
    ]
    if extrusion_patches and curved_supports:
        extrusion_patches = _release_flat_extrusions(
            mesh, extrusion_patches, curved_supports, planar_patches, face_patch_ids, tolerance,
        )
    if len(base_cylinders) > 1:
        base_cylinders = _merge_coaxial_cylinders(
            data, base_cylinders, planar_patches, face_patch_ids, tolerance,
            normal_tolerance_degrees,
        )
    if freeform_patches and (base_cylinders or planar_patches):
        freeform_patches = _absorb_freeform_slivers(
            mesh, freeform_patches, base_cylinders, planar_patches, face_patch_ids,
            tolerance, normal_tolerance_degrees,
        )
    spheres = [patch for patch in recognized["sphere"] if isinstance(patch, SphericalPatch)]
    if spheres and base_cylinders:
        # After every stage that grows or reassigns regions.
        _settle_tangent_sphere_cylinder_ownership(
            mesh, spheres, base_cylinders, face_patch_ids, tolerance,
        )
    graph = SurfaceGraph(
        planar_patches=planar_patches,
        cylindrical_patches=base_cylinders,
        conical_patches=[
            patch
            for patch in recognized["cone"]
            if isinstance(patch, ConicalPatch)
        ],
        spherical_patches=[
            patch
            for patch in recognized["sphere"]
            if isinstance(patch, SphericalPatch)
        ],
        toroidal_patches=[
            patch
            for patch in recognized["torus"]
            if isinstance(patch, ToroidalPatch)
        ],
        extrusion_patches=extrusion_patches,
        revolution_patches=revolution_patches,
        freeform_patches=freeform_patches,
        face_patch_ids=face_patch_ids,
    )
    _recover_tangent_cone_fillets(mesh, graph, tolerance, normal_tolerance_degrees)
    graph.adjacency = _build_adjacency(
        mesh,
        face_patch_ids,
        graph.patches,
        tolerance,
    )
    if isinstance(cache, dict):
        cache[cache_key] = graph
    return graph


def cylinder_support_patches(
    graph: SurfaceGraph,
    origin: np.ndarray,
    direction: np.ndarray,
    depth: float,
    tolerance: float,
    radius: float = 0.0,
) -> tuple[str | None, str | None]:
    """Find planar entry/termination references for an arbitrary cylinder."""

    direction = np.asarray(direction, dtype=float)
    direction /= max(float(np.linalg.norm(direction)), 1e-12)
    endpoint_margin = max(tolerance, radius * 1.5)
    matches: list[tuple[float, PlanarPatch, np.ndarray]] = []
    for patch in graph.planar_patches:
        denominator = float(patch.normal @ direction)
        if abs(denominator) <= 0.08:
            continue
        distance = float(patch.normal @ (patch.origin - origin) / denominator)
        point = origin + direction * distance
        projected = Point(patch.project(point))
        touches_patch = bool(
            patch.polygon is None
            or patch.polygon.buffer(tolerance).covers(projected)
            or patch.polygon.distance(projected) <= radius + tolerance
        )
        if -endpoint_margin <= distance <= depth + endpoint_margin and touches_patch:
            matches.append((distance, patch, point))
    if not matches:
        return None, None
    support = min(matches, key=lambda item: abs(item[0]))
    termination = min(matches, key=lambda item: abs(item[0] - depth))
    return support[1].patch_id, termination[1].patch_id
