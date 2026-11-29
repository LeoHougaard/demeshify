"""Recover a closed solid from creased plane, cylinder and cone regions.

The partition uses the mesh to decide which bounded cells contain material.
OpenCascade intersects the supports, so both incident faces receive the same
trim even at a countersink that ends on another curved wall.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

import cadquery as cq
import numpy as np
from OCP.BOPAlgo import BOPAlgo_Splitter
from OCP.BRepAlgoAPI import BRepAlgoAPI_Fuse
from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace
from OCP.BRepClass3d import BRepClass3d_SolidClassifier
from OCP.gp import gp_Ax3, gp_Cone, gp_Cylinder, gp_Dir, gp_Pln, gp_Pnt
from OCP.TopAbs import TopAbs_IN
from scipy.optimize import least_squares

from .mesh import MeshData
from .scoring import _point_mesh_distances
from .surface_brep import SurfaceBRepResult
from .surface_graph import (
    SurfaceGraph,
    _AnalyticFit,
    _build_adjacency,
    _detect_planar_patches,
    _make_analytic_patch,
    _normal_error_degrees,
    _plane_basis,
    _smooth_components,
)


@dataclass
class _Support:
    kind: str
    origin: np.ndarray
    axis: np.ndarray
    slope: float = 0.0
    radius: float = 0.0

    def distance(self, points):
        relative = points - self.origin
        height = relative @ self.axis
        if self.kind == "plane":
            return height
        radial = np.linalg.norm(relative - height[..., None] * self.axis, axis=-1)
        return (radial - self.radius - self.slope * height) / np.hypot(1.0, self.slope)

    def same_surface(self, other, tolerance):
        if self.kind != other.kind or abs(self.axis @ other.axis) < 1 - 1e-8:
            return False
        if self.kind == "plane":
            return abs(self.distance(other.origin)) < tolerance
        delta = other.origin - self.origin
        return (
            np.linalg.norm(np.cross(delta, self.axis)) < tolerance
            and abs(self.radius + self.slope * (delta @ self.axis) - other.radius) < tolerance
            and abs(self.slope - other.slope * (self.axis @ other.axis)) < 1e-4
        )

    def tool(self, reach):
        origin, axis = gp_Pnt(*self.origin), gp_Dir(*self.axis)
        if self.kind == "plane":
            return BRepBuilderAPI_MakeFace(
                gp_Pln(origin, axis), -reach, reach, -reach, reach
            ).Face()
        frame = gp_Ax3(origin, axis)
        low, high = -reach, reach
        if self.slope:
            surface = gp_Cone(frame, np.arctan(self.slope), self.radius)
            # The tool ends at the apex, so it only cuts with the supported nappe.
            apex = -self.radius / self.slope
            if self.slope > 0:
                low = max(low, apex)
            else:
                high = min(high, apex)
            low, high = np.array([low, high]) * np.hypot(1.0, self.slope)
        else:
            surface = gp_Cylinder(frame, self.radius)
        return BRepBuilderAPI_MakeFace(surface, 0.0, 2 * np.pi, low, high).Face()


def _fit_round_region(data, indices, axes, previous, tolerance):
    mesh = data.mesh
    points = mesh.vertices[np.unique(mesh.faces[indices])]
    center = points.mean(axis=0)
    local = points - center
    best = None
    for axis in axes:
        u, v = _plane_basis(axis)
        x, y, z = local @ u, local @ v, local @ axis
        if np.ptp(z) < tolerance:
            continue
        for conical in (False, True):
            # Squaring r(z) = r0 + slope*z leaves a linear system for
            # the two transverse coordinates of the axis in either model.
            columns = [2 * x, 2 * y, np.ones_like(z)]
            if conical:
                columns.extend((z, z * z))
            xy = np.linalg.lstsq(np.column_stack(columns), x * x + y * y, rcond=None)[0][:2]
            radial = np.hypot(x - xy[0], y - xy[1])
            slope, radius = np.polyfit(z, radial, 1) if conical else (0.0, radial.mean())
            if conical and not 0.005 < abs(slope) < 20:
                continue
            error = np.max(np.abs(radial - radius - slope * z))
            if error <= tolerance and (best is None or error < best[0]):
                best = error, axis, u, v, xy, radius, slope
    if best is None:
        return None
    _, axis, u, v, xy, radius, slope = best
    x, y, z = local @ u, local @ v, local @ axis

    # Use a robust loss because nodes on a trimmed intersection can lie on
    # either incident support within the mesh deflection.
    def residual(q):
        return np.hypot(x - q[0], y - q[1]) - q[2] - (q[3] * z if slope else 0.0)

    initial = [*xy, radius, slope] if slope else [*xy, radius]
    q = least_squares(residual, initial, loss="soft_l1", f_scale=tolerance / 3000).x
    origin = center + q[0] * u + q[1] * v
    radius, slope = q[2], q[3] if slope else 0.0
    for support in previous:
        if support.kind == "plane" or abs(axis @ support.axis) < 1 - 1e-8:
            continue
        delta = support.origin - origin
        perpendicular = delta - axis * (delta @ axis)
        if np.linalg.norm(perpendicular) < tolerance / 3:
            origin += perpendicular
            radial = np.linalg.norm(points - origin - z[:, None] * axis, axis=1)
            if slope:
                radius, slope = least_squares(
                    lambda q, radii: radii - q[0] - q[1] * z,
                    [radius, slope],
                    args=(radial,),
                    loss="soft_l1",
                    f_scale=tolerance / 3000,
                ).x
            else:
                radius = np.median(radial)
            break
    support = _Support("cone" if slope else "cylinder", origin, axis, slope, radius)
    errors = support.distance(points)
    relative = mesh.triangles_center[indices] - origin
    radial = relative - np.outer(relative @ axis, axis)
    normals = radial / np.maximum(np.linalg.norm(radial, axis=1)[:, None], 1e-15)
    normal_error = _normal_error_degrees(
        mesh.face_normals[indices], (normals - slope * axis) / np.hypot(1.0, slope)
    )
    if normal_error > 5 or np.max(abs(errors)) > tolerance or np.min(radius + slope * z) <= 0:
        return None
    if slope:
        apex = origin - axis * radius / slope
        axial = (points - apex) @ axis
        parameters = dict(apex=apex, axis=axis, semi_angle=np.arctan(abs(slope)))
    else:
        axial = z
        parameters = dict(origin=origin, axis=axis, radius=radius)
    parameters.update(start=axial.min(), end=axial.max())
    fit = _AnalyticFit(
        support.kind,
        parameters,
        np.sqrt(np.mean(errors**2)),
        np.max(abs(errors)),
        normal_error,
        0.0,
    )
    return support, fit


def _region_supports(data, tolerance):
    mesh = data.mesh
    components = _smooth_components(mesh, np.ones(len(mesh.faces), dtype=bool), 18.0)
    if not 3 <= len(components) <= 48:
        return None
    components.sort(key=lambda faces: -mesh.area_faces[faces].sum())
    planes = _detect_planar_patches(data, components, tolerance, 0.0, 18.0)
    plane_by_face = {int(p.face_indices[0]): p for p in planes}
    axes = []
    for plane in planes:
        if len(plane.face_indices) >= 8 and all(abs(plane.normal @ a) < 1 - 1e-5 for a in axes):
            axes.append(plane.normal)
    if not 2 <= len(axes) <= 8:
        return None

    graph = SurfaceGraph(planar_patches=planes, face_patch_ids=np.empty(len(mesh.faces), object))
    supports, owners = [], np.empty(len(mesh.faces), int)
    for indices in components:
        patch = plane_by_face.get(int(indices[0]))
        if patch is not None:
            support = _Support("plane", patch.origin, patch.normal)
        else:
            if len(indices) < 6:
                return None
            result = _fit_round_region(data, indices, axes, supports, tolerance)
            if result is None:
                return None
            support, fit = result
            patches = graph.conical_patches if fit.kind == "cone" else graph.cylindrical_patches
            patch = _make_analytic_patch(mesh, fit, indices, len(patches) + 1)
            patches.append(patch)
        graph.face_patch_ids[indices] = patch.patch_id
        index = next(
            (i for i, item in enumerate(supports) if item.same_surface(support, tolerance / 30)),
            len(supports),
        )
        if index == len(supports):
            supports.append(support)
        owners[indices] = index
    if not graph.conical_patches or not graph.cylindrical_patches:
        return None
    graph.adjacency = _build_adjacency(mesh, graph.face_patch_ids, graph.patches, tolerance)
    return graph, supports, owners


def _material_cell(shape, mesh, triangles, diagonal):
    classifier = BRepClass3d_SolidClassifier(shape.wrapped)

    def inside(point):
        classifier.Perform(gp_Pnt(*point), 1e-7)
        return classifier.State() == TopAbs_IN

    center = np.array(shape.Center().toTuple())
    probes = [center] if inside(center) else []
    normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    areas = np.linalg.norm(normals, axis=1)
    for i in np.argsort(-areas)[:10]:
        if areas[i] == 0:
            continue
        for ratio in (0.04, 0.01, 0.002, 0.0002):
            point = triangles[i].mean(0) - normals[i] * (ratio * diagonal / areas[i])
            if inside(point):
                probes.append(point)
                break
    if not probes:
        raise ValueError("Could not locate an interior sample of the partition cell")
    # Select the probe furthest from the triangulated skin before testing the
    # winding number. The centroid alone can lie outside a curved or hollow cell.
    probes = np.array(probes)
    point = probes[np.argmax(_point_mesh_distances(mesh, probes))]
    directions = mesh.triangles - point
    directions /= np.maximum(np.linalg.norm(directions, axis=2)[:, :, None], 1e-30)
    a, b, c = directions.transpose(1, 0, 2)
    angles = np.arctan2(
        np.einsum("ij,ij->i", a, np.cross(b, c)),
        1 + np.einsum("ij,ij->i", a, b) + np.einsum("ij,ij->i", b, c) + np.einsum("ij,ij->i", c, a),
    )
    return abs(angles.sum()) > np.pi


def _partition(data, supports, owners, tolerance):
    mesh, diagonal = data.mesh, data.diagonal
    minimum, maximum = mesh.bounds + np.array([[-0.02], [0.02]]) * diagonal
    stock = cq.Solid.makeBox(*(maximum - minimum), pnt=cq.Vector(*minimum))
    tools = [s.tool(2 * diagonal) for s in supports]
    distances = np.array([s.distance(mesh.vertices)[mesh.faces] for s in supports])
    keep = []
    pending = [(stock, np.arange(len(mesh.faces)))]
    count = 0
    while pending:
        cell, faces = pending.pop()
        count += 1
        if count > 160:
            return None
        kinds = owners[faces]

        costs = []
        for index in np.unique(kinds):
            # Prefer a support that splits few other surface regions.
            other = kinds != index
            plus = (distances[index, faces].max(axis=1) > tolerance) & other
            minus = (distances[index, faces].min(axis=1) < -tolerance) & other
            a, b = len(np.unique(kinds[plus])), len(np.unique(kinds[minus]))
            costs.append((a + b, -abs(a - b), -mesh.area_faces[faces[~other]].sum(), index))

        index = min(costs)[-1]
        splitter = BOPAlgo_Splitter()
        splitter.SetRunParallel(False)
        splitter.SetFuzzyValue(1e-6)
        splitter.AddArgument(cell.wrapped)
        splitter.AddTool(tools[index])
        splitter.Perform()
        if splitter.HasErrors():
            return None
        other = faces[kinds != index]
        for piece in cq.Shape.cast(splitter.Shape()).Solids():
            vertices, facets = piece.tessellate(0.03, 0.22)
            if not facets:
                return None
            xyz = np.array([v.toTuple() for v in vertices])
            triangles = xyz[facets]
            values = supports[index].distance(np.vstack((xyz, triangles.mean(axis=1))))
            side = 1 if values.max() > -values.min() else -1
            remaining = other[(side * distances[index, other]).max(axis=1) > tolerance]
            if len(remaining):
                pending.append((piece, remaining))
            elif _material_cell(piece, mesh, triangles, diagonal):
                keep.append(piece)
    if not keep:
        return None
    if len(keep) == 1:
        return keep[0].clean()
    return keep[0]._bool_op(keep[:1], keep[1:], BRepAlgoAPI_Fuse(), parallel=False).clean()


def recover_creased_solid(data: MeshData, original: SurfaceGraph) -> SurfaceBRepResult | None:
    mesh = data.mesh
    if (
        not original.conical_patches
        or not original.cylindrical_patches
        or not mesh.is_watertight
        or not mesh.is_winding_consistent
        or mesh.body_count != 1
        or len(mesh.faces) > 20_000
    ):
        return None
    tolerance = max(data.diagonal * 0.0003, 1e-7)
    fitted = _region_supports(data, tolerance)
    if fitted is None:
        return None
    graph, supports, owners = fitted
    shape = _partition(data, supports, owners, tolerance * 0.4)
    if shape is None or not shape.isValid() or len(shape.Solids()) != 1 or len(shape.Shells()) != 1:
        return None
    shape = shape.Solids()[0]
    faces = shape.Faces()
    counts = Counter(face.geomType().lower() for face in faces)
    if (
        set(counts) != {p.kind for p in graph.patches}
        or not np.isclose(shape.Volume(), mesh.volume, rtol=0.02)
        or not np.isclose(shape.Area(), mesh.area, rtol=0.02)
    ):
        return None
    return SurfaceBRepResult(
        shape,
        graph,
        dict(counts),
        len(faces),
        1,
        0,
        tolerance,
        valid=True,
        closed=True,
        topology_vertex_count=len(shape.Vertices()),
        topology_edge_count=len(shape.Edges()),
    )
