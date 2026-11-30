"""Feature-preserving mesh simplification for proposing models of dense inputs.

Vertices are clustered on a uniform grid, but only vertices that are joined by
mesh edges inside one cell are merged, so separate sheets passing through a
cell stay apart. Each cluster is placed where it best satisfies the planes of
its surrounding triangles (an area-weighted quadric, solved with a truncated
SVD around the cluster centroid). Flat faces stay flat and sharp edges and
corners stay sharp, which edge-collapse decimation rounds off. Everything is
vectorized, so millions of triangles take well under a second.

The result is only a proposal for recognition: callers verify any model built
from it against the full-resolution input.
"""

from __future__ import annotations

import numpy as np
import trimesh
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

# Singular values below this fraction of the largest are treated as zero, so a
# cluster only moves along directions its triangles actually constrain.
_RELATIVE_SINGULAR_VALUE = 1e-3


def _cluster_once(mesh: trimesh.Trimesh, cell: float) -> trimesh.Trimesh:
    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    low = vertices.min(axis=0)
    keys = np.floor((vertices - low) / cell).astype(np.int64)
    dims = keys.max(axis=0) + 1
    flat = (keys[:, 0] * dims[1] + keys[:, 1]) * dims[2] + keys[:, 2]

    edges = np.asarray(mesh.edges_unique, dtype=np.int64)
    local = edges[flat[edges[:, 0]] == flat[edges[:, 1]]]
    graph = coo_matrix(
        (np.ones(len(local), dtype=np.uint8), (local[:, 0], local[:, 1])),
        shape=(len(vertices), len(vertices)),
    )
    count, cluster = connected_components(graph, directed=False)
    cluster_cell = np.zeros(count, dtype=np.int64)
    cluster_cell[cluster] = flat

    normals = np.asarray(mesh.face_normals, dtype=np.float64)
    weights = np.asarray(mesh.area_faces, dtype=np.float64)
    offsets = -np.einsum("ij,ij->i", normals, vertices[faces[:, 0]])
    face_a = np.einsum("i,ij,ik->ijk", weights, normals, normals)
    face_b = (weights * offsets)[:, None] * normals
    quadric_a = np.zeros((count, 3, 3))
    quadric_b = np.zeros((count, 3))
    for corner in range(3):
        owner = cluster[faces[:, corner]]
        np.add.at(quadric_a, owner, face_a)
        np.add.at(quadric_b, owner, face_b)
    centroid = np.zeros((count, 3))
    np.add.at(centroid, cluster, vertices)
    centroid /= np.bincount(cluster, minlength=count)[:, None]

    left, singular, right = np.linalg.svd(quadric_a)
    keep = singular > _RELATIVE_SINGULAR_VALUE * np.maximum(singular[:, :1], 1e-300)
    gradient = -(quadric_b + np.einsum("ijk,ik->ij", quadric_a, centroid))
    projected = np.einsum("ikj,ik->ij", left, gradient)
    step = np.where(keep, projected / np.where(keep, singular, 1.0), 0.0)
    placed = centroid + np.einsum("ijk,ij->ik", right, step)
    # A poorly constrained cluster must not leave the neighbourhood of its cell.
    corner = low + np.stack(np.unravel_index(cluster_cell, dims), axis=1) * cell
    placed = np.clip(placed, corner - cell, corner + 2 * cell)

    mapped = cluster[faces]
    distinct = (
        (mapped[:, 0] != mapped[:, 1])
        & (mapped[:, 1] != mapped[:, 2])
        & (mapped[:, 0] != mapped[:, 2])
    )
    result = trimesh.Trimesh(placed, mapped[distinct], process=True)
    result.update_faces(result.unique_faces())
    result.update_faces(result.nondegenerate_faces())
    result.remove_unreferenced_vertices()
    return result


def cluster_simplify(mesh: trimesh.Trimesh, target_faces: int) -> trimesh.Trimesh | None:
    """Return a watertight simplification near ``target_faces`` triangles, or None.

    The cell size is derived from the surface area (about two triangles per
    occupied cell). A cell size that folds a small feature is retried at
    neighbouring resolutions; the result must keep the input's body count and
    its volume to within 2%.
    """

    if len(mesh.faces) == 0 or target_faces <= 0 or not mesh.is_watertight:
        return None
    base = float(np.sqrt(2.0 * float(mesh.area) / target_faces))
    if not np.isfinite(base) or base <= 0:
        return None
    volume = abs(float(mesh.volume))
    for factor in (1.0, 0.8, 1.25, 0.64):
        candidate = _cluster_once(mesh, base * factor)
        if (
            len(candidate.faces)
            and candidate.is_watertight
            and candidate.is_winding_consistent
            and candidate.body_count == mesh.body_count
            and abs(abs(float(candidate.volume)) - volume) <= volume * 0.02
        ):
            return candidate
    return None
