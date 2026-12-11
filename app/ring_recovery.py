"""Reconstruct an annular solid from complete, connected coaxial mesh rings."""

from __future__ import annotations

from collections.abc import Iterator

import cadquery as cq
import numpy as np
import trimesh

from .mesh import MeshData
from .profiles import _arc_segment, _circle_values, _line_error
from .surface_graph import _edge_chains, has_alternating_spans


def _ring_axes(mesh: trimesh.Trimesh, tolerance: float) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    # Large planar facets often expose a circular boundary even when the
    # part's local axes have been rotated into an assembly coordinate system.
    for facet in np.argsort(-mesh.facets_area)[:4]:
        for loop in _edge_chains(mesh.facets_boundary[facet]):
            if len(loop) < 25 or loop[0] != loop[-1]:
                continue
            points = mesh.vertices[loop[:-1]]
            origin = points.mean(axis=0)
            _, _, basis = np.linalg.svd(points - origin, full_matrices=False)
            if np.max(np.abs((points - origin) @ basis[2])) > tolerance:
                continue
            circle = _circle_values((points - origin) @ basis[:2].T)
            if circle is None or np.max(circle[3]) > tolerance:
                continue
            yield origin + circle[0] * basis[0] + circle[1] * basis[1], basis


def _closed_meridian(
    mesh: trimesh.Trimesh, origin: np.ndarray, basis: np.ndarray, tolerance: float,
) -> np.ndarray | None:
    local = (mesh.vertices - origin) @ basis.T
    rz = np.column_stack((np.hypot(local[:, 0], local[:, 1]), local[:, 2]))
    edges = mesh.edges_unique
    circumferential = np.linalg.norm(rz[edges[:, 0]] - rz[edges[:, 1]], axis=1) <= tolerance
    labels = trimesh.graph.connected_component_labels(
        edges[circumferential], node_count=len(rz),
    )
    populations = np.bincount(labels)
    if not 3 <= len(populations) <= 240 or populations.min() < 24:
        return None

    # Every mesh node must lie on a full circle and every strip of triangles
    # must connect two adjacent profile stations. A slot, missing sector or
    # cross bore breaks this correspondence.
    rings = np.column_stack([np.bincount(labels, weights=v) / populations for v in rz.T])
    if np.linalg.norm(rz - rings[labels], axis=1).max() > tolerance:
        return None
    angles = np.arctan2(local[:, 1], local[:, 0])
    for indices in np.split(np.argsort(labels), np.cumsum(populations)[:-1]):
        ordered = np.sort(angles[indices])
        gaps = np.diff(np.r_[ordered, ordered[0] + 2 * np.pi])
        if gaps.max() > np.radians(12) or has_alternating_spans(2 * np.sin(gaps / 2)):
            return None
    stations = np.sort(labels[mesh.faces], axis=1)
    if np.any(stations[:, 0] == stations[:, 2]) or np.any(
        (stations[:, 0] != stations[:, 1]) & (stations[:, 1] != stations[:, 2])
    ):
        return None
    ring_edges, bands = np.unique(stations[:, [0, 2]], axis=0, return_inverse=True)
    if len(ring_edges) != len(rings) or np.any(np.bincount(ring_edges.ravel()) != 2):
        return None
    first, second = rings[ring_edges[:, 0]], rings[ring_edges[:, 1]]
    expected_area = np.pi * (first[:, 0] + second[:, 0]) * np.linalg.norm(first - second, axis=1)
    measured_area = np.bincount(bands, weights=mesh.area_faces)
    if np.any(np.abs(measured_area - expected_area) > 0.02 * expected_area):
        return None
    loops = _edge_chains(ring_edges)
    if len(loops) != 1 or len(loops[0]) != len(rings) + 1:
        return None
    ordered = rings[loops[0][:-1]]
    lengths = np.linalg.norm(ordered - np.roll(ordered, -1, axis=0), axis=1)
    ordered = np.roll(ordered, -int(np.argmax(lengths)), axis=0)
    return np.vstack((ordered, ordered[0]))


def _revolve(
    points: np.ndarray, origin: np.ndarray, basis: np.ndarray, tolerance: float,
) -> cq.Solid | None:
    # A planar cap and a cylindrical wall require exactly equal heights and
    # radii respectively. Remove only the precision noise within each span.
    for axis in (0, 1):
        values = points[:-1, axis]
        for group in np.split(np.argsort(values), np.flatnonzero(
            np.diff(np.sort(values)) > tolerance
        ) + 1):
            if np.ptp(values[group]) <= tolerance:
                values[group] = values[group].mean()
    points[-1] = points[0]

    def world(point):
        return cq.Vector(*(origin + point[0] * basis[0] + point[1] * basis[2]))

    edges = []
    start = 0
    while start < len(points) - 1:
        for end in range(len(points) - 1, start, -1):
            span = points[start:end + 1]
            if _line_error(span) <= tolerance:
                edge = cq.Edge.makeLine(world(span[0]), world(span[-1]))
                break
            if len(span) >= 5 and _arc_segment(span, tolerance) is not None:
                edge = cq.Edge.makeThreePointArc(
                    world(span[0]), world(span[len(span) // 2]), world(span[-1]),
                )
                break
        else:
            return None
        edges.append(edge)
        start = end
    # A finely sampled arbitrary curve must not turn into a series of short
    # conical faces merely because its projected nodes form a closed polygon.
    for a, b in zip(edges, edges[1:] + edges[:1], strict=True):
        if a.geomType() == b.geomType() == "LINE":
            if abs(a.tangentAt().dot(b.tangentAt())) > np.cos(np.radians(12)):
                return None
    wire = cq.Wire.assembleEdges(edges)
    return cq.Solid.revolve(wire, [], 360, cq.Vector(*origin), cq.Vector(*(origin + basis[2])))


def recover_ring_revolution(data: MeshData) -> cq.Solid | None:
    mesh = data.mesh
    if mesh.euler_number != 0 or len(mesh.faces) < 96:
        return None
    tolerance = max(data.diagonal * 1e-6, 1e-7)
    for origin, basis in _ring_axes(mesh, tolerance):
        points = _closed_meridian(mesh, origin, basis, tolerance)
        if points is not None:
            return _revolve(points, origin, basis, tolerance)
    return None
