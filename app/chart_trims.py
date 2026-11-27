"""Trim connected spherical-blend charts in their native surface coordinates."""

from __future__ import annotations

import math
from collections import defaultdict

import numpy as np
from OCP.BRepBuilderAPI import (
    BRepBuilderAPI_MakeEdge,
    BRepBuilderAPI_MakeFace,
    BRepBuilderAPI_MakeWire,
)
from OCP.BRepCheck import BRepCheck_Analyzer
from OCP.BRepLib import BRepLib
from OCP.GCE2d import GCE2d_MakeArcOfCircle, GCE2d_MakeSegment
from OCP.Geom import (
    Geom_BezierSurface,
    Geom_ConicalSurface,
    Geom_CylindricalSurface,
    Geom_Plane,
    Geom_SphericalSurface,
)
from OCP.Geom2dAPI import Geom2dAPI_Interpolate
from OCP.gp import gp_Ax3, gp_Cone, gp_Cylinder, gp_Dir, gp_Pln, gp_Pnt, gp_Pnt2d, gp_Sphere
from OCP.TColgp import TColgp_Array2OfPnt, TColgp_HArray1OfPnt2d

from .spherical_blends import Chart, _parts
from .surface_graph import (
    FreeformPatch,
    PlanarPatch,
    SurfaceGraph,
    _AnalyticFit,
    _boundary_loops,
    _build_adjacency,
    _make_analytic_patch,
    _normal_error_degrees,
    _plane_basis,
)


def _bezier_graph(chart, mesh, tolerance):
    """Fit a height field with affine UV coordinates, including ruled profiles."""
    points = mesh.vertices[np.unique(mesh.faces[chart.faces])]
    centered = points - chart.origin
    if chart.axis is None:
        frame = np.linalg.svd(centered, full_matrices=False)[2]
        v_degree = 3
    else:
        projected = centered - np.outer(centered @ chart.axis, chart.axis)
        first = np.linalg.svd(projected, full_matrices=False)[2][0]
        frame = np.array([first, chart.axis, np.cross(first, chart.axis)])
        v_degree = 1
    xyz = centered @ frame.T
    lower = xyz[:, :2].min(axis=0)
    span = np.ptp(xyz[:, :2], axis=0)
    if np.min(span) <= tolerance:
        raise ValueError("Degenerate height field")

    def parameters(nodes):
        return ((nodes - chart.origin) @ frame[:2].T - lower) / span

    def bernstein(t, degree):
        return np.array(
            [math.comb(degree, i) * t**i * (1 - t) ** (degree - i) for i in range(degree + 1)]
        ).T

    uv = parameters(points)
    u_degree = 5 if chart.axis is not None else 3
    basis = (
        bernstein(uv[:, 0], u_degree)[:, :, None] * bernstein(uv[:, 1], v_degree)[:, None, :]
    ).reshape(len(uv), -1)
    heights, _, rank, _ = np.linalg.lstsq(basis, xyz[:, 2], rcond=1e-8)
    if rank < basis.shape[1]:
        raise ValueError("Insufficient independent samples for a height field")
    if np.max(abs(basis @ heights - xyz[:, 2])) > tolerance:
        raise ValueError("Residual surface does not fit all chart nodes")
    # A height field cannot represent a fold, even if its vertices interpolate.
    facing = mesh.face_normals[chart.faces] @ frame[2]
    if np.min(facing) * np.max(facing) <= 0:
        raise ValueError("Folded height field")
    poles = TColgp_Array2OfPnt(1, u_degree + 1, 1, v_degree + 1)
    for (i, j), z in np.ndenumerate(heights.reshape(u_degree + 1, v_degree + 1)):
        xy = lower + span * np.array([i / u_degree, j / v_degree])
        poles.SetValue(i + 1, j + 1, gp_Pnt(*(chart.origin + np.r_[xy, z] @ frame)))
    return Geom_BezierSurface(poles), parameters


def _chart_surface(chart, mesh, tolerance):
    if chart.kind == "freeform":
        return _bezier_graph(chart, mesh, tolerance)
    axis = chart.axis
    if chart.kind == "sphere":
        # Keep the latitude pole and the meridian cut outside this cap.
        first = mesh.vertices[np.unique(mesh.faces[chart.faces])].mean(axis=0) - chart.origin
        first /= np.linalg.norm(first)
        axis, _ = _plane_basis(first)
        second = np.cross(axis, first)
    else:
        first, second = _plane_basis(axis)
    position = gp_Ax3(gp_Pnt(*chart.origin), gp_Dir(*axis), gp_Dir(*first))
    if chart.kind == "plane":
        return Geom_Plane(
            gp_Pln(position)
        ), lambda points: (points - chart.origin) @ np.array([first, second]).T
    if chart.kind == "sphere":
        surface = Geom_SphericalSurface(gp_Sphere(position, chart.radius))
    elif chart.kind == "cylinder":
        surface = Geom_CylindricalSurface(gp_Cylinder(position, chart.radius))
    else:
        surface = Geom_ConicalSurface(gp_Cone(position, chart.semi_angle, 0))

    def parameters(points):
        delta = points - chart.origin
        x, y, height = delta @ first, delta @ second, delta @ axis
        if chart.kind == "sphere":
            height = np.arctan2(height, np.hypot(x, y))
        elif chart.kind == "cone":
            height /= math.cos(chart.semi_angle)
        return np.column_stack((np.arctan2(y, x), height))

    return surface, parameters


def _trim_curve(points, planar):
    start, end = points[0], points[-1]
    chord = end - start
    delta = points - start
    length = np.linalg.norm(chord)
    if length > 1e-12 and max(abs(delta[:, 0] * chord[1] - delta[:, 1] * chord[0])) < length * 1e-7:
        return GCE2d_MakeSegment(gp_Pnt2d(*start), gp_Pnt2d(*end)).Value()
    if planar and len(points) >= 4 and length > 1e-7:
        arc = GCE2d_MakeArcOfCircle(
            gp_Pnt2d(*start), gp_Pnt2d(*points[len(points) // 2]), gp_Pnt2d(*end)
        )
        if arc.IsDone():
            circle = arc.Value().BasisCurve().Circ2d()
            radii = np.linalg.norm(points - circle.Location().Coord(), axis=1)
            if max(abs(radii - circle.Radius())) < 1e-5:
                return arc.Value()
    # Interpolate a smooth intersection in UV between consecutive junctions.
    # The neighboring chart has the same measured nodes and endpoints.
    samples = TColgp_HArray1OfPnt2d(1, len(points))
    for i, point in enumerate(points, 1):
        samples.SetValue(i, gp_Pnt2d(*point))
    interpolator = Geom2dAPI_Interpolate(samples, False, 1e-10)
    interpolator.Perform()
    return interpolator.Curve()


def _trim_face(mesh, faces, surface, parameters, planar, owners):
    wires = []
    for loop in _boundary_loops(mesh, faces):
        if len(loop) < 4 or not np.array_equal(loop[0], loop[-1]):
            raise ValueError("Open chart boundary")
        nodes = loop[:-1]
        tangent = nodes - np.roll(nodes, 1, axis=0)
        tangent /= np.linalg.norm(tangent, axis=1)[:, None]
        corners = np.sum(tangent * np.roll(tangent, -1, axis=0), axis=1) < 0.96
        cuts = [i for i, node in enumerate(nodes) if corners[i] or len(owners[tuple(node)]) > 2]
        if len(cuts) < 2:
            start = cuts[0] if cuts else min(range(len(nodes)), key=lambda i: tuple(nodes[i]))
            cuts = sorted([start, (start + len(nodes) // 2) % len(nodes)])
        start = cuts[0]
        cuts = [index - start for index in cuts] + [len(nodes)]
        uv = parameters(np.vstack((nodes[start:], nodes[: start + 1])))
        if surface.IsUPeriodic():
            uv[:, 0] = np.unwrap(uv[:, 0])
        if np.linalg.norm(uv[-1] - uv[0]) > 1e-7:
            raise ValueError("Chart crosses the meridian cut")
        wire = BRepBuilderAPI_MakeWire()
        for first, last in zip(cuts[:-1], cuts[1:], strict=True):
            curve = _trim_curve(uv[first : last + 1], planar)
            wire.Add(BRepBuilderAPI_MakeEdge(curve, surface).Edge())
        area = np.sum(uv[:-1, 0] * uv[1:, 1] - uv[1:, 0] * uv[:-1, 1])
        wires.append((area, wire.Wire()))
    maker = None
    for area, wire in sorted(wires, key=lambda item: -abs(item[0])):
        if (area > 0) != (maker is None):
            wire.Reverse()
        if maker is None:
            maker = BRepBuilderAPI_MakeFace(surface, wire, True)
        else:
            maker.Add(wire)
    if maker is None or not maker.IsDone():
        raise ValueError("Chart has no bounded face")
    face = maker.Face()
    BRepLib.BuildCurves3d_s(face, 1e-7)
    if not BRepCheck_Analyzer(face).IsValid():
        raise ValueError("Invalid chart trim")
    return face


def trim_charts(mesh, charts, tolerance):
    regions = []
    labels = np.full(len(mesh.faces), -1)
    for chart in charts:
        surface, parameters = _chart_surface(chart, mesh, tolerance)
        parts = [chart.faces]
        if surface.IsUPeriodic():
            angles = np.sort(parameters(mesh.vertices[np.unique(mesh.faces[chart.faces])])[:, 0])
            if max(np.diff(np.r_[angles, angles[0] + 2 * np.pi])) < 0.15:
                # Split a complete periodic wall along source edges so each
                # ordered trim loop has a single-valued UV representation.
                side = parameters(mesh.triangles_center[chart.faces])[:, 0] > 0
                parts = _parts(mesh, chart.faces, side) + _parts(mesh, chart.faces, ~side)
        for part in parts:
            if np.any(labels[part] >= 0):
                raise ValueError("Overlapping surface charts")
            labels[part] = len(regions)
            regions.append((part, surface, parameters, chart.kind == "plane"))
    if np.any(labels < 0):
        raise ValueError("Unowned triangles")
    owners = defaultdict(set)
    for (i, j), (a, b) in zip(mesh.face_adjacency, mesh.face_adjacency_edges, strict=True):
        if labels[i] != labels[j]:
            for vertex in (a, b):
                owners[tuple(mesh.vertices[vertex])].update((labels[i], labels[j]))
    return [_trim_face(mesh, *region, owners) for region in regions]


def chart_graph(mesh, charts: list[Chart], tolerance) -> SurfaceGraph:
    graph = SurfaceGraph(face_patch_ids=np.empty(len(mesh.faces), object))
    for index, chart in enumerate(charts):
        ids = chart.faces
        vertices = np.unique(mesh.faces[ids])
        points = mesh.vertices[vertices]
        name = f"{chart.kind}-{index:03d}"
        if chart.kind in {"plane", "freeform"}:
            loops = _boundary_loops(mesh, ids)
            area = float(mesh.area_faces[ids].sum())
            if chart.kind == "freeform":
                patch = FreeformPatch(name, ids, vertices, area, loops)
                graph.freeform_patches.append(patch)
            else:
                u, v = _plane_basis(chart.axis)
                uv = [(loop - chart.origin) @ np.array([u, v]).T for loop in loops]
                patch = PlanarPatch(
                    name, ids, vertices, chart.origin, chart.axis, u, v, area, uv, None, loops
                )
                graph.planar_patches.append(patch)
        else:
            radii = np.linalg.norm(points - chart.origin, axis=1)
            if chart.kind == "sphere":
                params = dict(center=chart.origin, radius=chart.radius)
                errors = radii - chart.radius
                group = graph.spherical_patches
                normals = mesh.triangles_center[ids] - chart.origin
            else:
                height = (points - chart.origin) @ chart.axis
                params = dict(axis=chart.axis, start=min(height), end=max(height))
                errors = np.linalg.norm(np.cross(points - chart.origin, chart.axis), axis=1)
                normals = mesh.triangles_center[ids] - chart.origin
                normals -= np.outer(normals @ chart.axis, chart.axis)
                if chart.kind == "cylinder":
                    params.update(origin=chart.origin, radius=chart.radius)
                    errors -= chart.radius
                    group = graph.cylindrical_patches
                else:
                    params.update(apex=chart.origin, semi_angle=chart.semi_angle)
                    errors -= height * np.tan(chart.semi_angle)
                    normals /= np.linalg.norm(normals, axis=1)[:, None]
                    normals -= np.tan(chart.semi_angle) * chart.axis
                    group = graph.conical_patches
            normals /= np.linalg.norm(normals, axis=1)[:, None]

            normal_error = _normal_error_degrees(mesh.face_normals[ids], normals)
            fit = _AnalyticFit(
                chart.kind, params, np.sqrt(np.mean(errors**2)), max(abs(errors)), normal_error, 0
            )
            patch = _make_analytic_patch(mesh, fit, ids, index)
            group.append(patch)
        graph.face_patch_ids[ids] = patch.patch_id
    graph.adjacency = _build_adjacency(mesh, graph.face_patch_ids, graph.patches, tolerance)
    return graph
