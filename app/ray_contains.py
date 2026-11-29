"""Trimesh's ray-parity ``contains`` with a broad phase for parallel rays.

``Trimesh.contains`` casts one ray forwards and one backwards from every
point, all along the same direction, and counts the triangles each ray hits.
Its broad phase queries the triangle R-tree with each ray's 3D bounding box.
A ray that crosses the mesh has a box spanning most of the mesh, so every
query returns a large share of all triangles, and the exact hit test then
runs on all of them.

Here the broad phase also uses the shared direction: a ray can only hit a
triangle whose projection onto the plane normal to the direction covers the
ray's origin. Candidates must pass that padded 2D test *and* the R-tree's
inclusive 3D box overlap, so they are a subset of the R-tree's candidates and
a superset of every triangle the exact test can accept. Trimesh's own
``contains_points``, hit test, deduplication and randomized retry run
unchanged, so the result is the same as ``Trimesh.contains``.

The 2D test uses a uniform grid in NumPy rather than another spatial index,
so it also runs in the browser build, whose ``rtree`` is a small shim.
"""

from __future__ import annotations

import numpy as np
import trimesh
from trimesh.ray.ray_triangle import RayMeshIntersector, ray_bounds
from trimesh.ray.ray_util import contains_points

# Projected boxes are padded by this fraction of the coordinate scale. Exact
# hits lie within ~1e-13 of their triangle plus floating-point error far below
# 1e-12 of the scale, so this padding never excludes a triangle that can hit.
_PROJECTION_PADDING = 1e-8
# Upper bound on (triangle, grid cell) pairs held for one projection.
_MAXIMUM_CELL_PAIRS = 4_000_000


def _ranges(lengths: np.ndarray) -> np.ndarray:
    """Concatenate ``arange(n)`` for each ``n`` in ``lengths``."""

    return np.arange(int(lengths.sum())) - np.repeat(np.cumsum(lengths) - lengths, lengths)


class _ProjectedGrid:
    """Padded projected triangle boxes, bucketed in a uniform 2D grid."""

    def __init__(self, triangles: np.ndarray, direction: np.ndarray) -> None:
        helper = np.eye(3)[int(np.argmin(np.abs(direction)))]
        first = np.cross(direction, helper)
        first /= np.linalg.norm(first)
        second = np.cross(direction, first)
        second /= np.linalg.norm(second)
        self.basis = np.column_stack((first, second))
        self.scale = 1.0 + float(np.max(np.abs(triangles)))
        padding = _PROJECTION_PADDING * self.scale
        projected = triangles @ self.basis
        self.lower = projected.min(axis=1) - padding
        self.upper = projected.max(axis=1) + padding
        self.origin = self.lower.min(axis=0)
        span = self.upper.max(axis=0) - self.origin
        count = len(triangles)
        cells = max(1, min(1024, int(np.sqrt(count))))
        while True:
            self.cells = cells
            self.size = np.where(span > 0, span / cells, 1.0)
            first_cell = self._cell(self.lower)
            widths = self._cell(self.upper) - first_cell + 1
            per_triangle = widths[:, 0] * widths[:, 1]
            if int(per_triangle.sum()) <= _MAXIMUM_CELL_PAIRS or cells == 1:
                break
            cells = max(1, cells // 2)
        # Enumerate every (triangle, cell) pair the triangle's box overlaps.
        owner = np.repeat(np.arange(count), per_triangle)
        offset = _ranges(per_triangle)
        column = first_cell[owner, 0] + offset % widths[owner, 0]
        row = first_cell[owner, 1] + offset // widths[owner, 0]
        flat = column * cells + row
        order = np.argsort(flat, kind="stable")
        self.members = owner[order]
        self.starts = np.searchsorted(flat[order], np.arange(cells * cells + 1))

    def _cell(self, points: np.ndarray) -> np.ndarray:
        # Correctly rounded subtraction and division are monotone, so a point
        # inside a box always falls in a cell between the box's end cells.
        index = np.floor((points - self.origin) / self.size).astype(np.int64)
        return np.clip(index, 0, self.cells - 1)

    def candidates(self, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return (point, triangle) index pairs whose padded box covers the point."""

        cell = self._cell(points)
        cell = cell[:, 0] * self.cells + cell[:, 1]
        begin, lengths = self.starts[cell], self.starts[cell + 1] - self.starts[cell]
        point = np.repeat(np.arange(len(points)), lengths)
        triangle = self.members[np.repeat(begin, lengths) + _ranges(lengths)]
        query = points[point]
        inside = np.all((self.lower[triangle] <= query) & (self.upper[triangle] >= query), axis=1)
        return point[inside], triangle[inside]


class _ParallelRayTree:
    """Duck-typed stand-in for the triangle R-tree during one ray query."""

    def __init__(self, mesh: trimesh.Trimesh) -> None:
        self._tree = mesh.triangles_tree
        self.bounds = self._tree.bounds
        triangles = np.asarray(mesh.triangles, dtype=np.float64)
        self._triangles = triangles
        # Exactly the per-triangle boxes trimesh stores in its R-tree.
        self._boxes = np.column_stack((triangles.min(axis=1), triangles.max(axis=1)))
        self._grids: dict[bytes, _ProjectedGrid] = {}
        self._rays: np.ndarray | None = None
        self._candidates: list[np.ndarray] | None = None
        self._position = 0

    def __getattr__(self, name: str):
        return getattr(self._tree, name)

    def prepare(self, origins, directions) -> None:
        self._rays = self._candidates = None
        self._position = 0
        origins = np.asanyarray(origins, dtype=np.float64)
        directions = np.asanyarray(directions, dtype=np.float64)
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
        unit = direction / length
        key = unit.tobytes()
        if key not in self._grids:
            self._grids[key] = _ProjectedGrid(self._triangles, unit)
        grid = self._grids[key]
        if float(np.max(np.abs(origins))) + 1.0 > grid.scale:
            # Keep the padding argument valid for origins outside the mesh scale.
            return
        # The boxes trimesh will query with, computed by trimesh's own function.
        rays = np.asarray(ray_bounds(origins, directions, self.bounds), dtype=np.float64)
        ray, triangle = grid.candidates(origins @ grid.basis)
        stored, box = self._boxes[triangle], rays[ray]
        # libspatialindex's inclusive region overlap test.
        overlap = np.all(stored[:, :3] <= box[:, 3:], axis=1) & np.all(
            stored[:, 3:] >= box[:, :3], axis=1
        )
        ray, triangle = ray[overlap], triangle[overlap]
        order = np.argsort(ray, kind="stable")
        counts = np.bincount(ray, minlength=len(origins))
        self._candidates = np.split(triangle[order], np.cumsum(counts)[:-1])
        self._rays = rays

    def intersection(self, box):
        if self._candidates is None or self._position >= len(self._candidates):
            return self._tree.intersection(box)
        index = self._position
        self._position += 1
        if not np.array_equal(np.asarray(box, dtype=np.float64), self._rays[index]):
            # Not the query that was prepared for; answer it exactly instead.
            self._candidates = None
            return self._tree.intersection(box)
        return self._candidates[index].tolist()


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
