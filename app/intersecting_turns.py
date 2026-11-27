"""Trim intersecting turned walls directly against their neighboring supports."""

from __future__ import annotations

import cadquery as cq
import numpy as np
from OCP.BOPAlgo import BOPAlgo_Splitter
from OCP.BRep import BRep_Tool
from OCP.GeomAPI import GeomAPI_ProjectPointOnSurf
from OCP.gp import gp_Pnt

from .mesh import MeshData
from .profiles import _circle_values
from .surface_brep import _sew_faces
from .surface_graph import _plane_basis, _smooth_components


def _profile(heights, radii, precision):
    """Fit a meridian line despite chord-interpolated points on clipped rims."""
    median = np.median(radii)
    if np.median(abs(radii - median)) <= precision and np.ptp(radii) < precision * 400:
        return 0.0, median

    order = np.argsort(heights)
    sample = order[np.linspace(0, len(order) - 1, min(24, len(order)), dtype=int)]
    first, last = np.triu_indices(len(sample), 1)
    first, last = sample[first], sample[last]
    span = abs(heights[first] - heights[last]) > 0.25 * np.ptp(heights)
    first, last = first[span], last[span]
    slopes = (radii[first] - radii[last]) / (heights[first] - heights[last])
    offsets = radii[first] - heights[first] * slopes
    probes = order[np.linspace(0, len(order) - 1, min(len(order), 512), dtype=int)]
    errors = abs(heights[probes, None] * slopes + offsets - radii[probes, None])
    best = np.argmax(np.count_nonzero(errors <= precision, axis=0))
    inliers = abs(heights * slopes[best] + offsets[best] - radii) <= precision
    return np.polyfit(heights[inliers], radii[inliers], 1)


def _plane_frames(nodes, precision):
    planes, directions = {}, []
    for index, points in enumerate(nodes):
        origin = points.mean(axis=0)
        local = points - origin
        normal = np.linalg.svd(local, full_matrices=False)[2][-1]
        if np.max(abs(local @ normal)) > precision:
            continue
        direction = next((i for i, axis in enumerate(directions)
                          if abs(normal @ axis) > 1 - 1e-10), len(directions))
        if direction == len(directions):
            directions.append(normal)
        planes[index] = direction, origin
    return planes, directions


def _turned_axes(curves, directions, precision):
    # A long cylindrical arc establishes an axis that a short clipped cone
    # cannot constrain independently. Keep the most accurate center per axis.
    seeds = []
    for index, axis in enumerate(directions):
        basis = np.array(_plane_basis(axis))
        for points in curves:
            origin = points.mean(axis=0)
            xy = (points - origin) @ basis.T
            circle = _circle_values(xy)
            if circle is None or np.max(circle[3]) > precision * 200:
                continue
            offsets = xy - circle[:2]
            angles = np.sort(np.arctan2(offsets[:, 1], offsets[:, 0]))
            if np.diff(np.r_[angles, angles[0] + 2 * np.pi]).max() > np.pi:
                continue
            center = origin + np.array(circle[:2]) @ basis
            seeds.append((np.max(circle[3]), index, center - axis * (center @ axis)))
    lines = []
    for _, index, center in sorted(seeds, key=lambda seed: seed[0]):
        if all(i != index or np.linalg.norm(center - prior) > precision * 400
               for i, prior in lines):
            lines.append((index, center))
    if len({i for i, _ in lines}) < 2:
        return []
    return [(directions[i], center) for i, center in lines]


def _turned_face(axis, center, low, high, slope, radius, precision):
    # Stay on the fitted nappe when extending the cone past the mesh bounds.
    if slope > 0:
        low = max(low, (precision - radius) / slope)
    elif slope < 0:
        high = min(high, (precision - radius) / slope)
    origin = cq.Vector(*(center + axis * low))
    direction = cq.Vector(*axis)
    if slope == 0:
        solid = cq.Solid.makeCylinder(radius, high - low, origin, direction)
    else:
        solid = cq.Solid.makeCone(radius + slope * low, radius + slope * high,
                                  high - low, origin, direction)
    return next(f for f in solid.Faces() if f.geomType() != "PLANE")


def _supports(mesh, groups, scale):
    precision = scale * 5e-7
    nodes = [mesh.vertices[np.unique(mesh.faces[group])] for group in groups]
    planes, directions = _plane_frames(nodes, precision)
    lines = _turned_axes([p for i, p in enumerate(nodes) if i not in planes], directions, precision)
    if not lines:
        return None

    plane_models, turned_models = {}, {}
    faces, owners = [], []
    for i, points in enumerate(nodes):
        if i in planes:
            direction, origin = planes[i]
            axis = directions[direction]
            height = origin @ axis
            parallels = plane_models.setdefault(direction, [])
            owner = next((k for h, k in parallels if abs(h - height) <= precision), None)
            if owner is None:
                owner = len(faces)
                faces.append(cq.Face.makePlane(
                    scale * 3, scale * 3, cq.Vector(*origin), cq.Vector(*axis),
                ))
                parallels.append((height, owner))
        else:
            options = []
            for index, (axis, center) in enumerate(lines):
                relative = points - center
                heights = relative @ axis
                if np.ptp(heights) < precision:
                    continue
                radii = np.linalg.norm(relative - np.outer(heights, axis), axis=1)
                slope, radius = _profile(heights, radii, precision)
                error = np.max(abs(radii - (slope * heights + radius)))
                options.append((error, index, slope, radius, heights, radii))
            if not options:
                return None
            error, index, slope, radius, heights, radii = min(options, key=lambda fit: fit[0])
            if error > precision * 400:
                return None
            coaxial = turned_models.setdefault(index, [])
            owner = next((k for m, b, k in coaxial
                          if (m == 0) == (slope == 0)
                          and np.max(abs(radii - (m * heights + b))) <= precision * 300), None)
            if owner is None:
                owner = len(faces)
                axis, center = lines[index]
                levels = mesh.vertices @ axis
                faces.append(_turned_face(axis, center, levels.min() - scale * 0.1,
                                          levels.max() + scale * 0.1, slope, radius, precision))
                coaxial.append((slope, radius, owner))
        owners.append(owner)
    return faces, owners


def _trim_patch(data, model, neighbors, labels, patch, source_area):
    splitter = BOPAlgo_Splitter()
    splitter.SetRunParallel(False)
    splitter.SetFuzzyValue(data.diagonal * 3e-8)
    splitter.AddArgument(model.wrapped)
    for face in neighbors:
        splitter.AddTool(face.wrapped)
    splitter.Perform()
    if splitter.HasErrors():
        return None

    # Each neighboring support extends beyond its real trim and can cut the
    # face several times. Project interior witnesses onto the exact surface
    # and retain the cells belonging to the source patch.
    surface = BRep_Tool.Surface_s(model.wrapped)
    selected = []
    for cell in cq.Shape.cast(splitter.Shape()).Faces():
        vertices, indices = cell.tessellate(0.015, 0.15)
        if not indices:
            continue
        triangles = np.array([v.toTuple() for v in vertices])[indices]
        areas = np.linalg.norm(np.cross(triangles[:, 1] - triangles[:, 0],
                                        triangles[:, 2] - triangles[:, 0]), axis=1)
        interior = triangles[np.argsort(areas)[-7:]].mean(axis=1)
        projected = [GeomAPI_ProjectPointOnSurf(gp_Pnt(*p), surface).NearestPoint().Coord()
                     for p in interior]
        _, distances, ids = data.mesh.nearest.on_surface(np.asarray(projected))
        owned = (labels[ids] == patch) & (distances < data.diagonal * 0.0005)
        if np.count_nonzero(owned) > len(ids) // 2:
            selected.append(cell)
    if not selected:
        return None
    faces = cq.Compound.makeCompound(selected).clean().Faces()
    if len(faces) != 1 or abs(faces[0].Area() - source_area) > source_area * 0.025:
        return None
    return faces[0]


def recover_intersecting_turns(data: MeshData) -> cq.Shape | None:
    mesh = data.mesh
    components = _smooth_components(mesh, np.ones(len(mesh.faces), bool), 10)
    groups = sorted(components, key=len, reverse=True)
    if not 6 <= len(groups) <= 80 or min(map(len, groups)) < 2:
        return None
    supports = _supports(mesh, groups, data.diagonal)
    if supports is None:
        return None
    models, owners = supports
    labels = np.empty(len(mesh.faces), int)
    for i, group in enumerate(groups):
        labels[group] = i
    adjacency = labels[mesh.face_adjacency]
    faces = []
    for i, group in enumerate(groups):
        adjacent = np.unique(adjacency[np.any(adjacency == i, axis=1)])
        neighbors = sorted({owners[n] for n in adjacent} - {owners[i]})
        face = _trim_patch(data, models[owners[i]], [models[n] for n in neighbors],
                           labels, i, mesh.area_faces[group].sum())
        if face is None:
            return None
        faces.append(face.wrapped)
    sewing, solids = _sew_faces(faces, data.diagonal * 0.0001)
    if sewing.NbFreeEdges() or len(solids) != 1:
        return None
    shape = cq.Solid(solids[0])
    if len(shape.Faces()) != len(groups):
        return None
    return shape if shape.Volume() > 0 else cq.Solid(shape.wrapped.Reversed())
