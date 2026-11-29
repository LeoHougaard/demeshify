"""Separate concentric spherical blends from their tangent planes and cylinders."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

from .mesh import MeshData
from .surface_graph import SurfaceGraph, _normal_error_degrees, _plane_basis, _smooth_components


@dataclass
class Chart:
    kind: str
    faces: np.ndarray
    origin: np.ndarray
    axis: np.ndarray | None = None
    radius: float = 0.0
    semi_angle: float = 0.0


def _parts(mesh, faces, selected):
    mask = np.zeros(len(mesh.faces), dtype=bool)
    mask[faces[selected]] = True
    return _smooth_components(mesh, mask, 180) if np.any(mask) else []


def _sphere_center(mesh, faces, tolerance):
    """Sample hypotheses, then refit using every vertex of the supporting triangles."""
    nodes, triangles = np.unique(mesh.faces[faces], return_inverse=True)
    triangles = triangles.reshape(-1, 3)
    points = mesh.vertices[nodes]
    origin = points.mean(axis=0)
    points = points - origin
    normals = mesh.face_normals[faces]
    rng = np.random.default_rng(42)
    best = np.empty(0, dtype=int)
    for _ in range(400):
        sample = points[rng.choice(len(points), 4, replace=False)]
        basis = sample[1:] - sample[0]
        if np.linalg.cond(basis) > 250:
            continue
        center = np.linalg.solve(2 * basis, (sample[1:] ** 2 - sample[0] ** 2).sum(axis=1))
        radii = np.linalg.norm(points - center, axis=1)
        error = abs(radii - np.linalg.norm(sample[0] - center))
        hits = np.flatnonzero(error[triangles].max(axis=1) <= tolerance)
        if len(hits) < 25 or len(hits) <= len(best):
            continue
        spread = np.linalg.svd(normals[hits], compute_uv=False)
        if spread[-1] < 0.045 * spread[0]:
            continue
        radial = mesh.triangles_center[faces[hits]] - (center + origin)
        radial /= np.linalg.norm(radial, axis=1)[:, None]
        if np.quantile(abs(np.einsum("ij,ij->i", radial, normals[hits])), 0.05) >= 0.96:
            best = hits
    if len(best):
        support = points[np.unique(triangles[best])]
        coefficients = np.linalg.lstsq(
            np.c_[2 * support, np.ones(len(support))],
            (support**2).sum(axis=1),
            rcond=None,
        )[0]
        return origin + coefficients[:3]
    return None


def _radial(points, origin, axis):
    return np.linalg.norm(np.cross(points - origin, axis), axis=-1)


def _radius_bands(radii, tolerance, minimum):
    bins, counts = np.unique(np.rint(radii / tolerance), return_counts=True)
    for index in bins[counts >= minimum]:
        near = abs(radii - index * tolerance) <= tolerance
        yield np.median(radii[near])


def _fit_component(mesh, faces, graph, axes, tolerance):
    points = mesh.vertices[np.unique(mesh.faces[faces])]
    origin = points.mean(axis=0)
    centered = points - origin
    normal = np.linalg.svd(centered, full_matrices=False)[2][-1]
    if np.max(abs(centered @ normal)) <= tolerance * 0.5:
        if normal @ np.mean(mesh.face_normals[faces], axis=0) < 0:
            normal = -normal
        return Chart("plane", faces, origin, normal)

    for cone in graph.conical_patches:
        height = (points - cone.apex) @ cone.axis
        error = abs(_radial(points, cone.apex, cone.axis) - abs(height) * np.tan(cone.semi_angle))
        if np.max(error) <= tolerance * 5 and min(height) * max(height) > 0:
            return Chart(
                "cone",
                faces,
                cone.apex,
                np.sign(height.mean()) * cone.axis,
                semi_angle=cone.semi_angle,
            )

    best = None
    limit = tolerance * 2
    for axis in axes:
        if np.median(abs(mesh.face_normals[faces] @ axis)) > 0.06:
            continue
        first, second = _plane_basis(axis)
        xy = np.column_stack((centered @ first, centered @ second))
        fit, _, rank, _ = np.linalg.lstsq(
            np.c_[2 * xy, np.ones(len(xy))],
            (xy**2).sum(axis=1),
            rcond=None,
        )
        if rank < 3:
            continue
        center = origin + fit[0] * first + fit[1] * second
        radii = np.linalg.norm(xy - fit[:2], axis=1)
        radius = np.sqrt(max(0.0, fit[2] + fit[:2] @ fit[:2]))
        error = max(abs(radii - radius))
        if radius <= tolerance or error >= limit or radius > 4 * np.linalg.norm(mesh.extents):
            continue
        # A completely duplicated profile gives an independent curvature
        # measurement along each generator. Keep a noncircular sweep as a
        # ruled sheet when those two profiles agree more closely than a circle.
        if len(xy) >= 16 and error > tolerance * 0.1:
            paired = cKDTree(xy).query(xy, k=2)[0][:, 1]
            if max(paired) < tolerance * 0.05:
                return Chart("freeform", faces, origin, axis)
        best = Chart("cylinder", faces, center, axis, radius)
        limit = error
    return best


def spherical_charts(data: MeshData, graph: SurfaceGraph) -> list[Chart]:
    mesh = data.mesh
    tolerance = max(data.diagonal * 0.000025, 1e-8)
    axes = []
    for patch in [*graph.planar_patches, *graph.cylindrical_patches]:
        axis = patch.normal if patch.kind == "plane" else patch.axis
        if all(abs(axis @ other) < 1 - 1e-7 for other in axes):
            axes.append(axis)
    components = _smooth_components(mesh, np.ones(len(mesh.faces), dtype=bool), 12)
    found = []
    mixed = []
    centers = []
    for faces in components:
        chart = _fit_component(mesh, faces, graph, axes, tolerance)
        if chart is not None:
            found.append(chart)
            continue
        mixed.append(faces)
        if 35 <= len(faces) <= 2000:
            center = _sphere_center(mesh, faces, tolerance * 0.004)
            if center is not None:
                centers.append(center)
    if not centers:
        return []

    for faces in mixed:
        owned = np.zeros(len(mesh.faces), dtype=bool)
        nodes = np.unique(mesh.faces[faces])
        for center in centers:
            radii = np.linalg.norm(mesh.vertices - center, axis=1)
            for radius in _radius_bands(radii[nodes], tolerance * 0.04, 12):
                near = abs(radii[mesh.faces[faces]] - radius).max(axis=1) < tolerance * 0.07
                for part in _parts(mesh, faces, near & ~owned[faces]):
                    # A planar rim can have arbitrarily many cospherical vertices.
                    # Its face normals must also follow the radial field.
                    if len(part) < 12:
                        continue
                    normals = mesh.face_normals[part]
                    radial = mesh.triangles_center[part] - center
                    radial /= np.linalg.norm(radial, axis=1)[:, None]
                    if (
                        _normal_error_degrees(normals, radial) <= 5
                        and np.linalg.matrix_rank(normals, tol=1e-3) == 3
                    ):
                        found.append(Chart("sphere", part, center, radius=radius))
                        owned[part] = True
        for part in _parts(mesh, faces, ~owned[faces]):
            chart = _fit_component(mesh, part, graph, axes, tolerance)
            if chart is not None:
                found.append(chart)
                owned[part] = True
        # A plane tangent to a clipped cylinder is still a separate chart.
        for plane in graph.planar_patches:
            part = np.intersect1d(faces, plane.face_indices)
            if len(part) < 4 or owned[part].any():
                continue
            points = mesh.vertices[np.unique(mesh.faces[part])]
            if max(abs((points - plane.origin) @ plane.normal)) < tolerance * 0.1:
                found.append(Chart("plane", part, plane.origin, plane.normal))
                owned[part] = True
        for part in _parts(mesh, faces, ~owned[faces]):
            chart = _fit_component(mesh, part, graph, axes, tolerance)
            if chart is not None:
                found.append(chart)
                continue
            # The sphere center lies on the axis of a tangent cylinder.
            # Rank candidates by complete supporting triangles before
            # assigning ownership. Trim away the remaining blend sheet.
            candidates = []
            triangles = mesh.faces[part]
            for center in centers:
                for axis in axes:
                    radial = _radial(mesh.vertices[np.unique(triangles)], center, axis)
                    evidence = _radial(mesh.vertices[triangles], center, axis)
                    normal_ok = abs(mesh.face_normals[part] @ axis) < 0.075
                    for radius in _radius_bands(radial, tolerance, 4):
                        near = (abs(evidence - radius).max(axis=1) <= tolerance) & normal_ok
                        if np.sum(near) >= 5:
                            candidates.append((near, center, axis, radius))
            for near, center, axis, radius in sorted(candidates, key=lambda c: -c[0].sum()):
                for strip in _parts(mesh, part, near & ~owned[part]):
                    if len(strip) >= 5:
                        found.append(Chart("cylinder", strip, center, axis, radius))
                        owned[strip] = True
            for residual in _parts(mesh, part, ~owned[part]):
                points = mesh.vertices[np.unique(mesh.faces[residual])]
                found.append(Chart("freeform", residual, points.mean(axis=0)))
    return found if any(chart.kind == "sphere" for chart in found) else []
