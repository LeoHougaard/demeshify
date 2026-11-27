"""NumPy/SciPy subset of point-cloud-utils for the Pyodide worker."""

import numpy as np
from scipy.spatial import cKDTree

_PAIR_BUDGET = 32768


def _xyz(values):
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != 3 or not np.isfinite(values).all():
        raise ValueError("Expected finite XYZ rows")
    return values


def _triangles(vertices, faces):
    vertices = _xyz(vertices)
    faces = np.asarray(faces)
    if (
        faces.ndim != 2
        or faces.shape[1] != 3
        or faces.dtype.kind not in "iu"
        or (faces.size and (faces.min() < 0 or faces.max() >= len(vertices)))
    ):
        raise ValueError("Invalid triangle indices")
    return vertices[faces]


def _dot(a, b):
    return np.einsum("...i,...i->...", a, b)


def _ratio(a, b):
    return np.divide(a, b, out=np.zeros_like(a), where=b != 0)


def _project(points, triangles):
    """Test plane interiors and all edge segments, including collapsed edges."""
    a, b, c = triangles.transpose(1, 0, 2)
    ab, ac, ap = b - a, c - a, points - a
    normal = np.cross(ab, ac)
    area2 = _dot(normal, normal)
    u = _ratio(_dot(np.cross(ap, ac), normal), area2)
    v = _ratio(_dot(np.cross(ab, ap), normal), area2)
    weights = np.column_stack((1 - u - v, u, v))
    delta = ap - u[:, None] * ab - v[:, None] * ac
    best = np.where((area2 > 0) & (weights.min(axis=1) >= 0), _dot(delta, delta), np.inf)
    for start, end in ((0, 1), (1, 2), (2, 0)):
        edge = triangles[:, end] - triangles[:, start]
        offset = points - triangles[:, start]
        t = np.clip(_ratio(_dot(offset, edge), _dot(edge, edge)), 0, 1)
        delta = offset - t[:, None] * edge
        distance = _dot(delta, delta)
        better = distance < best
        weights[better] = 0
        weights[better, start] = 1 - t[better]
        weights[better, end] = t[better]
        best[better] = distance[better]
    return np.sqrt(best), weights


def closest_points_on_mesh(p, v, f):
    points = _xyz(p)
    triangles = _triangles(v, f)
    if not len(triangles):
        raise ValueError("Closest point requires a nonempty mesh")
    centers = triangles.mean(axis=1)
    lower = triangles.min(axis=1)
    upper = triangles.max(axis=1)
    # Allow coordinate-scale roundoff when comparing a box bound to the
    # projected distance, including on meshes translated far from the origin.
    slack = 32 * np.finfo(float).eps * max(1., np.abs(triangles).max())
    # Seed each query with a real triangle. A face capable of improving
    # its distance has its center within best_distance + face_radius.
    tree = cKDTree(centers)
    faces = tree.query(points)[1]
    distances = np.empty(len(points))
    bary = np.empty_like(points)
    for start in range(0, len(points), _PAIR_BUDGET):
        rows = slice(start, start + _PAIR_BUDGET)
        distances[rows], bary[rows] = _project(points[rows], triangles[faces[rows]])

    # Adjacent leaves in the centroid tree are spatially clustered. Build
    # enclosing boxes bottom-up, including each triangle's full extent.
    order = tree.indices
    levels = [(lower[order], upper[order])]
    while len(levels[-1][0]) > 1:
        lo, hi = levels[-1]
        parent_lo, parent_hi = lo[::2].copy(), hi[::2].copy()
        pairs = len(lo) // 2
        np.minimum(parent_lo[:pairs], lo[1::2], out=parent_lo[:pairs])
        np.maximum(parent_hi[:pairs], hi[1::2], out=parent_hi[:pairs])
        levels.append((parent_lo, parent_hi))

    # Traverse a level for many probes at once. Split wide frontiers so
    # even overlapping or degenerate faces have bounded temporary storage.
    for start in range(0, len(points), min(1024, _PAIR_BUDGET)):
        rows = np.arange(start, min(start + min(1024, _PAIR_BUDGET), len(points)))
        stack = [(len(levels) - 1, rows, np.zeros_like(rows))]
        while stack:
            level, q, nodes = stack.pop()
            lo, hi = levels[level]
            offsets = np.maximum(lo[nodes] - points[q], points[q] - hi[nodes])
            np.maximum(offsets, 0, out=offsets)
            keep = _dot(offsets, offsets) <= (distances[q] + slack) ** 2
            q, nodes = q[keep], nodes[keep]
            if not len(q):
                continue
            if level:
                children = (2 * nodes[:, None] + np.arange(2)).ravel()
                child_rows = np.repeat(q, 2)
                valid = children < len(levels[level - 1][0])
                children, child_rows = children[valid], child_rows[valid]
                for k in range(0, len(children), _PAIR_BUDGET):
                    tile = slice(k, k + _PAIR_BUDGET)
                    stack.append((level - 1, child_rows[tile], children[tile]))
                continue
            cand = order[nodes]
            keep = cand != faces[q]
            cand, q = cand[keep], q[keep]
            if len(q):
                d, w = _project(points[q], triangles[cand])
                first = np.r_[0, np.flatnonzero(np.diff(q)) + 1]
                minimum = np.minimum.reduceat(d, first)
                winning = np.flatnonzero(d == np.repeat(minimum, np.diff(np.r_[first, len(q)])))
                winning = winning[np.r_[True, np.diff(q[winning]) != 0]]
                win = winning[d[winning] < distances[q[winning]]]
                distances[q[win]], faces[q[win]], bary[q[win]] = d[win], cand[win], w[win]
    return distances, faces, bary


def triangle_soup_fast_winding_number(v, f, p):
    """Signed solid-angle sum in bounded tiles (exact, quadratic worst case)."""
    triangles = _triangles(v, f)
    points = _xyz(p)
    result = np.zeros(len(points))
    for i in range(0, len(points), 32):
        probes = points[i : i + 32, None, :]
        width = _PAIR_BUDGET // len(probes)
        for j in range(0, len(triangles), width):
            tile = triangles[j : j + width]
            a, b, c = (tile[:, k] - probes for k in range(3))
            la, lb, lc = (np.linalg.norm(x, axis=2) for x in (a, b, c))
            numerator = _dot(a, np.cross(b, c))
            denominator = la * lb * lc + _dot(a, b) * lc + _dot(b, c) * la + _dot(c, a) * lb
            result[i : i + len(probes)] += np.arctan2(numerator, denominator).sum(axis=1)
    return result / (2 * np.pi)


def decimate_triangle_mesh(v, f, max_faces):
    raise NotImplementedError("Mesh decimation is unavailable in the browser")
