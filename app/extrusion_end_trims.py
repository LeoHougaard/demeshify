"""Recover an extruded outline clipped by coaxial conical end faces."""

from __future__ import annotations

import cadquery as cq
import numpy as np
from shapely import STRtree, line_locate_point, points
from shapely.geometry import LineString

from .mesh import MeshData
from .profiles import AXES, _circle_values, _fit_circle, _project, _section_rings
from .schemas import Axis


def _end_trim(data, axis, face_mask, end, tolerance):
    """Require both rims and every intermediate node to lie on one frustum."""
    ids = np.unique(data.mesh.faces[face_mask])
    vertices = data.mesh.vertices[ids]
    heights = vertices[:, AXES[axis][3]]
    low, high = np.min(heights), np.max(heights)
    if min(abs(end - low), abs(end - high)) > tolerance or high - low < tolerance:
        return None
    xy = _project(vertices, axis)
    rims = []
    for height in (low, high):
        rim = xy[np.abs(heights - height) <= tolerance]
        fitted = _circle_values(rim) if len(rim) >= 4 else None
        if fitted is None or np.max(fitted[3]) > tolerance:
            return None
        rims.append(fitted)
    center = np.array(rims[0][:2])
    if np.linalg.norm(center - rims[1][:2]) > tolerance:
        return None
    r0, r1 = (fit[2] for fit in rims)
    if (r1 - r0) * (0.5 * (low + high) - end) <= 0:
        return None
    radius = r0 + (r1 - r0) * (heights - low) / (high - low)
    if np.max(np.abs(np.linalg.norm(xy - center, axis=1) - radius)) > tolerance * 3:
        return None
    return low, high, center, r0, r1


def _outline_edges(xy, to_world, tolerance):
    """Keep uniformly tessellated circular spans analytic, including short arcs."""
    chords = np.roll(xy, -1, axis=0) - xy
    lengths = np.linalg.norm(chords, axis=1)
    dirs = chords / lengths[:, None]
    following = np.roll(dirs, -1, axis=0)
    turns = np.arctan2(
        dirs[:, 0] * following[:, 1] - dirs[:, 1] * following[:, 0],
        np.sum(dirs * following, axis=1),
    )
    # Three successive chords establish a circle only when the two turns
    # agree and all three chords have the same length to mesh precision.
    same_length = np.abs(lengths - np.roll(lengths, -1)) <= tolerance * 4
    circular = (
        same_length
        & np.roll(same_length, -1)
        & (np.abs(turns) > 0.001)
        & (np.abs(turns - np.roll(turns, -1)) * lengths < tolerance * 8)
    )
    starts = np.flatnonzero(circular & ~np.roll(circular, 1))
    if not len(starts):
        return []
    xy = np.roll(xy, -starts[0], axis=0)
    circular = np.roll(circular, -starts[0])
    chain = np.vstack([xy, xy[0]])
    spans = np.flatnonzero(np.diff(np.r_[False, circular, False])).reshape(-1, 2)
    edges = []
    cursor = 0

    def add_transition(sample):
        # Different triangulations above and below a shoulder can interleave
        # irregularly spaced nodes on one dimensionable cylindrical arc.
        circle = _circle_values(sample) if len(sample) >= 4 else None
        if circle and np.max(circle[3]) <= tolerance:
            angles = np.unwrap(np.arctan2(sample[:, 1] - circle[1], sample[:, 0] - circle[0]))
            steps = np.diff(angles)
            if (
                np.all(steps * steps[0] > 0)
                and np.max(np.abs(steps)) < np.deg2rad(40)
                and np.ptp(angles) > np.deg2rad(2)
            ):
                edges.append(
                    cq.Edge.makeThreePointArc(
                        to_world(sample[0]),
                        to_world(sample[len(sample) // 2]),
                        to_world(sample[-1]),
                    )
                )
                return
        # Thin triangles on an extruded spline can contribute several almost
        # coincident projected nodes. Reduce them before interpolating.
        reduced = np.array(LineString(sample).simplify(tolerance * 12).coords)
        vectors = np.diff(reduced, axis=0)
        dirs = vectors / np.linalg.norm(vectors, axis=1)[:, None]
        corners = np.flatnonzero(np.sum(dirs[:-1] * dirs[1:], axis=1) < np.cos(np.deg2rad(28))) + 1
        for left, right in zip(np.r_[0, corners], np.r_[corners, len(reduced) - 1], strict=True):
            pts = [to_world(p) for p in reduced[left : right + 1]]
            if len(pts) < 4:
                edges.extend(cq.Edge.makeLine(a, b) for a, b in zip(pts, pts[1:], strict=False))
            else:
                edges.append(cq.Edge.makeSpline(pts))

    for start, stop in spans:
        end = min(stop + 2, len(xy))
        if start < cursor or end - start < 3:
            continue
        sample = chain[start : end + 1]
        fit = _circle_values(sample)
        if fit is None or np.max(fit[3]) > tolerance:
            continue
        if start > cursor:
            add_transition(chain[cursor : start + 1])
        edges.append(
            cq.Edge.makeThreePointArc(
                to_world(sample[0]), to_world(sample[len(sample) // 2]), to_world(sample[-1])
            )
        )
        cursor = end
    if cursor == 0:
        return []
    if cursor < len(xy):
        add_transition(chain[cursor:])
    return edges


def _section_wires(data, axis, middle, world, tolerance, side_faces, circles):
    # Sections supply the ordering. Use actual side-wall mesh nodes for curve
    # fitting so diagonal triangle intersections do not distort trimmed flanks.
    lines = [LineString(_project(r, axis)) for r in _section_rings(data, axis, middle)]
    if not lines or any(not line.is_ring for line in lines):
        return []
    support = _project(data.mesh.vertices[np.unique(data.mesh.faces[side_faces])], axis)
    support = np.unique(support, axis=0)
    nodes = points(support)
    owners = STRtree(lines).nearest(nodes)
    wires = []
    for index, line in enumerate(lines):
        subset = support[owners == index]
        if len(subset) < 3:
            return []
        projected = points(subset)
        if np.max(line.distance(projected)) > max(data.diagonal * 0.001, 0.001):
            return []
        xy = subset[np.argsort(line_locate_point(line, projected))]
        xy = xy[np.linalg.norm(xy - np.roll(xy, 1, axis=0), axis=1) > tolerance]
        if len(xy) < 3:
            return []
        # A shoulder exposes only part of a cylinder that is measurable as a
        # complete circle in an adjoining slab. Place the shared rim nodes on
        # that same circle to avoid a sliver cap at the union.
        for center, radius in circles:
            offsets = xy - center
            lengths = np.linalg.norm(offsets, axis=1)
            on_rim = np.abs(lengths - radius) < tolerance
            xy[on_rim] = center + offsets[on_rim] * (radius / lengths[on_rim, None])
        circle = _circle_values(xy)
        if (
            circle
            and np.max(circle[3]) < tolerance
            and _fit_circle(np.vstack((xy, xy[0])), tolerance) is not None
        ):
            circles.append((np.array(circle[:2]), circle[2]))
            wire = cq.Wire.makeCircle(circle[2], world(circle[:2]), cq.Vector(*AXES[axis][0]))
        else:
            edges = _outline_edges(xy, world, tolerance)
            if not edges:
                return []
            wire = cq.Wire.assembleEdges(edges)
        wires.append(wire)
    return sorted(wires, key=lambda w: cq.Face.makeFromWires(w).Area(), reverse=True)


def _slab(data: MeshData, axis: Axis, low, high, band, caps, tolerance, circles):
    mesh = data.mesh
    normal, u, v, index = AXES[axis]
    axial = mesh.face_normals[:, index]
    oblique = (np.abs(axial) > 0.2) & ~caps & band
    trims = []
    middle = (low + high) / 2
    for sign, end in ((-1, low), (1, high)):
        mask = oblique & (axial * sign > 0)
        if mask.any():
            trim = _end_trim(data, axis, mask, end, tolerance)
            if trim is None or trim[0] <= middle <= trim[1]:
                return None
            trims.append(trim)

    def world(point):
        return cq.Vector(*(normal * low + u * point[0] + v * point[1]))

    wires = _section_wires(data, axis, middle, world, tolerance, band & ~(oblique | caps), circles)
    if not wires:
        return None
    shape = cq.Solid.extrudeLinear(wires[0], wires[1:], cq.Vector(*(normal * (high - low))))
    # Extend each cone past its full-radius rim to avoid a near-coincident
    # seam between the fitted cone and the outer circular sketch arcs.
    for a, b, center, r0, r1 in trims:
        slope = (r1 - r0) / (b - a)
        envelope = cq.Solid.makeCone(
            r0 + slope * (low - a),
            r0 + slope * (high - a),
            high - low,
            world(center),
            cq.Vector(*normal),
        )
        shape = shape.intersect(envelope)
    return shape, bool(trims and len(wires[0].Edges()) > 1)


def _trimmed_prism(data: MeshData, axis: Axis, tolerance: float) -> cq.Shape | None:
    mesh = data.mesh
    index = AXES[axis][3]
    low, high = mesh.bounds[:, index]
    axial = mesh.face_normals[:, index]
    caps = np.abs(axial) > 1 - 1e-8
    if not np.any(axial[caps] > 0) or not np.any(axial[caps] < 0):
        return None
    # Planar shoulders partition the mesh into at most a base and three additions.
    levels = np.sort(mesh.triangles_center[caps, index])
    levels = levels[np.r_[True, np.diff(levels) > tolerance]]
    if (
        not 2 <= len(levels) <= 5
        or abs(levels[0] - low) > tolerance
        or abs(levels[-1] - high) > tolerance
    ):
        return None
    oblique = (np.abs(axial) > 0.2) & ~caps
    if not np.any(oblique):
        return None
    heights = mesh.triangles[:, :, index]
    bottom, top = heights.min(1), heights.max(1)
    bands = []
    for low, high in zip(levels, levels[1:], strict=False):
        # Include walls spanning a shoulder even when their triangle centroid
        # is in the neighboring slab. Their projection is shared.
        band = (top > low + tolerance) & (bottom < high - tolerance)
        bands.append((low, high, band))
    circles = []
    solids = []
    profiled_trim = False
    # Resolve simple complete outlines before fitting their partial traces in
    # more detailed sections.
    for low, high, band in sorted(bands, key=lambda item: np.count_nonzero(item[2])):
        slab = _slab(data, axis, low, high, band, caps, tolerance, circles)
        if slab is None:
            return None
        solid, has_profiled_trim = slab
        solids.append(solid)
        profiled_trim |= has_profiled_trim
    if not profiled_trim:
        return None
    if len(solids) == 1:
        return solids[0].clean()
    return solids[0].fuse(*solids[1:]).clean()


def trimmed_extrusion(data: MeshData) -> cq.Shape | None:
    tolerance = max(data.diagonal * 2e-7, 0.00001)
    for axis in AXES:
        shape = _trimmed_prism(data, axis, tolerance)
        if shape is not None:
            return shape
    return None
