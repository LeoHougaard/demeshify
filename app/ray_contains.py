"""Trimesh's ray-parity ``contains`` with a broad phase for parallel rays.

``Trimesh.contains`` casts one ray forwards and one backwards from every
point, all along the same direction, and counts the triangles each ray hits.
Its broad phase queries the triangle R-tree with each ray's 3D bounding box.
A ray that crosses the mesh has a box spanning most of the mesh, so every
query returns a large share of all triangles, and the exact hit test then
runs on all of them.

Here the broad phase also uses the shared direction: a ray can only hit a
triangle whose projection onto the plane normal to the direction covers the
ray's origin. Candidates must pass that padded 2D test *and* the original
inclusive 3D box overlap, so they are a subset of the R-tree's candidates and
a superset of every triangle the exact test can accept. Trimesh's own
``contains_points``, hit test, deduplication and randomized retry run
unchanged, so the result is the same as ``Trimesh.contains``.
"""

from __future__ import annotations

import numpy as np
import rtree
import trimesh
from trimesh.ray.ray_triangle import RayMeshIntersector
from trimesh.ray.ray_util import contains_points

# Projected boxes are padded by this fraction of the coordinate scale. Exact
# hits lie within ~1e-13 of their triangle plus floating-point error far below
# 1e-12 of the scale, so this padding never excludes a triangle that can hit.
_PROJECTION_PADDING = 1e-8


class _ParallelRayTree:
    """Duck-typed stand-in for the triangle R-tree during one ray query."""

    def __init__(self, mesh: trimesh.Trimesh) -> None:
        self._tree = mesh.triangles_tree
        self.bounds = self._tree.bounds
        triangles = np.asarray(mesh.triangles, dtype=np.float64)
        self._triangles = triangles
        # Exactly the per-triangle boxes trimesh stores in its R-tree.
        self._boxes = np.column_stack((triangles.min(axis=1), triangles.max(axis=1)))
        self._indexes: dict[bytes, tuple[rtree.index.Index, np.ndarray, np.ndarray]] = {}
        self._candidates: list[np.ndarray] | None = None
        self._position = 0

    def __getattr__(self, name: str):
        return getattr(self._tree, name)

    def _projected_index(self, direction: np.ndarray):
        key = direction.tobytes()
        if key not in self._indexes:
            helper = np.eye(3)[int(np.argmin(np.abs(direction)))]
            first = np.cross(direction, helper)
            first /= np.linalg.norm(first)
            second = np.cross(direction, first)
            second /= np.linalg.norm(second)
            basis = np.column_stack((first, second))
            projected = self._triangles @ basis
            scale = 1.0 + float(np.max(np.abs(self._triangles))) if len(self._triangles) else 1.0
            padding = _PROJECTION_PADDING * scale
            lower = projected.min(axis=1) - padding
            upper = projected.max(axis=1) + padding
            properties = rtree.index.Property(dimension=2)
            index = rtree.index.Index(
                zip(
                    np.arange(len(lower)), np.column_stack((lower, upper)), [None] * len(lower),
                    strict=True,
                ),
                properties=properties,
            )
            self._indexes[key] = (index, basis, scale)
        return self._indexes[key]

    def prepare(self, origins: np.ndarray, directions: np.ndarray) -> None:
        self._candidates = None
        self._position = 0
        origins = np.asarray(origins, dtype=np.float64)
        directions = np.asarray(directions, dtype=np.float64)
        if not len(directions) or not len(self._triangles):
            return
        direction = directions[0]
        length = float(np.linalg.norm(direction))
        if not np.isfinite(length) or length == 0 or not np.all(np.isfinite(origins)):
            return
        parallel = np.all(directions == direction, axis=1) | np.all(
            directions == -direction, axis=1
        )
        if not parallel.all():
            return
        index, basis, scale = self._projected_index(direction / length)
        if float(np.max(np.abs(origins))) + 1.0 > scale:
            # Keep the padding argument valid for origins outside the mesh scale.
            return
        flat = origins @ basis
        identifiers, counts = index.intersection_v(flat, flat)
        self._candidates = np.split(identifiers.astype(np.int64), np.cumsum(counts)[:-1])

    def intersection(self, box):
        if self._candidates is None:
            return self._tree.intersection(box)
        candidates = self._candidates[self._position]
        self._position += 1
        if not len(candidates):
            return []
        box = np.asarray(box, dtype=np.float64)
        stored = self._boxes[candidates]
        # libspatialindex's inclusive region overlap test.
        overlap = np.all(stored[:, :3] <= box[3:], axis=1) & np.all(
            stored[:, 3:] >= box[:3], axis=1
        )
        return candidates[overlap].tolist()


class _RayView:
    """The mesh attributes ``RayMeshIntersector`` reads, with the stand-in tree."""

    def __init__(self, mesh: trimesh.Trimesh) -> None:
        self._mesh = mesh
        self.triangles_tree = _ParallelRayTree(mesh)

    def __getattr__(self, name: str):
        return getattr(self._mesh, name)


class _ParallelRayIntersector(RayMeshIntersector):
    def intersects_id(self, ray_origins, ray_directions, *args, **kwargs):
        self.mesh.triangles_tree.prepare(ray_origins, ray_directions)
        return super().intersects_id(ray_origins, ray_directions, *args, **kwargs)


def point_containment(mesh: trimesh.Trimesh):
    """Return ``points -> bool array`` equal to ``mesh.contains(points)``."""

    if type(mesh.ray) is not RayMeshIntersector:
        # Another backend (for example Embree) has its own semantics.
        return mesh.contains
    intersector = _ParallelRayIntersector(_RayView(mesh))
    return lambda points: contains_points(intersector, points)
