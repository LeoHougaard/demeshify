"""Complete preview tessellation, independent of reconstruction and grading.

Coordinates and face orientation are retained. Deflections are absolute native
shape units; the 0.01 default is millimetres only for a shape already in mm.
The caller owns unit conversion, output scale, and any intentional orientation.
"""
from __future__ import annotations

import math
import os
import struct
import tempfile
from pathlib import Path

import cadquery as cq
import numpy as np
from OCP.BRep import BRep_Tool
from OCP.BRepAdaptor import BRepAdaptor_Curve, BRepAdaptor_Surface
from OCP.BRepBuilderAPI import BRepBuilderAPI_Copy
from OCP.BRepMesh import BRepMesh_IncrementalMesh
from OCP.BRepTools import BRepTools
from OCP.GeomAbs import GeomAbs_Line, GeomAbs_Plane
from OCP.gp import gp_Pnt, gp_Vec
from OCP.IMeshTools import IMeshTools_Parameters
from OCP.Poly import Poly_Triangle
from OCP.StlAPI import StlAPI_Writer
from OCP.TopAbs import (
    TopAbs_EDGE,
    TopAbs_FACE,
    TopAbs_FORWARD,
    TopAbs_REVERSED,
    TopAbs_VERTEX,
    TopAbs_WIRE,
)
from OCP.TopExp import TopExp
from OCP.TopLoc import TopLoc_Location
from OCP.TopoDS import TopoDS, TopoDS_Face
from OCP.TopTools import (
    TopTools_IndexedDataMapOfShapeListOfShape,
    TopTools_IndexedMapOfShape,
)

from .step import triangulation_arrays


class DegeneratePreviewTriangle(ValueError):
    """The native tessellation cannot be represented as complete binary STL."""


class IncompletePreviewTessellation(ValueError):
    """The native mesher left a face without triangles."""


def _collapsed_uv_edge(face, poly, indices, corners) -> bool:
    """Certify a repeated native vertex as the image of a collapsed UV edge.

    Natural closed faces can have no topological pole edges. Native positions
    must already coincide exactly; five surface/derivative checks distinguish a
    singular edge from an ordinary periodic seam or binary precision loss.
    """
    if not poly.HasUVNodes():
        return False
    surface = BRepAdaptor_Surface(face.wrapped)
    epsilon = 64 * np.finfo(float).eps
    for first, second in ((0, 1), (1, 2), (2, 0)):
        if not np.array_equal(corners[first], corners[second]):
            continue
        start = poly.UVNode(int(indices[first]) + 1)
        end = poly.UVNode(int(indices[second]) + 1)
        uv = np.array([start.X(), start.Y()])
        delta = np.array([end.X() - start.X(), end.Y() - start.Y()])
        if not np.all(np.isfinite(uv)) or not np.all(np.isfinite(delta)):
            continue
        length = float(np.linalg.norm(delta))
        if length == 0:
            continue
        try:
            for fraction in np.linspace(0.0, 1.0, 5):
                parameter = uv + fraction * delta
                point, du, dv = gp_Pnt(), gp_Vec(), gp_Vec()
                surface.D1(float(parameter[0]), float(parameter[1]), point, du, dv)
                derivatives = np.array([du.Coord(), dv.Coord()])
                reference = float(np.max(np.linalg.norm(derivatives, axis=1)))
                position = np.asarray(point.Coord())
                if not np.all(np.isfinite(derivatives)) or not np.all(np.isfinite(position)):
                    break
                if (reference == 0
                        or np.linalg.norm(delta @ derivatives) > epsilon * reference * length):
                    break
                scale = max(float(np.max(np.abs(corners[first]))), reference)
                parameter_scale = max(1.0, float(np.max(np.abs(parameter))))
                if np.max(np.abs(position - corners[first])) > epsilon * scale * parameter_scale:
                    break
            else:
                return True
        except Exception:
            continue
    return False


def _complete_triangles(shape: cq.Shape) -> int:
    faces = shape.Faces()
    if not faces:
        raise ValueError("A preview requires at least one B-rep face")
    # STL cannot represent loose curves/points. Do not silently discard them.
    for kind in (TopAbs_WIRE, TopAbs_EDGE, TopAbs_VERTEX):
        present, owned = TopTools_IndexedMapOfShape(), TopTools_IndexedMapOfShape()
        TopExp.MapShapes_s(shape.wrapped, kind, present)
        for face in faces:
            TopExp.MapShapes_s(face.wrapped, kind, owned)
        if present.Extent() != owned.Extent():
            raise ValueError("The preview contains geometry outside its faces")
    count = 0
    for face in faces:
        if face.wrapped.Orientation() not in (TopAbs_FORWARD, TopAbs_REVERSED):
            raise ValueError("A preview face has no supported orientation")
        location = TopLoc_Location()
        poly = BRep_Tool.Triangulation_s(face.wrapped, location)
        if poly is None or poly.NbNodes() < 3 or poly.NbTriangles() < 1:
            raise IncompletePreviewTessellation("Preview tessellation omitted a face")
        points, triangles = triangulation_arrays(poly, location)
        with np.errstate(over="ignore", invalid="ignore"):
            encoded = points.astype(np.float32)
            if not np.all(np.isfinite(encoded)):
                raise ValueError("Preview coordinates exceed the binary STL range")
        if np.any(triangles < 0) or np.any(triangles >= len(points)):
            raise ValueError("Preview tessellation contains invalid triangle indices")
        native_corners = points[triangles]
        native_cross = np.cross(
            native_corners[:, 1] - native_corners[:, 0],
            native_corners[:, 2] - native_corners[:, 0],
        )
        zero = np.flatnonzero(np.all(native_cross == 0, axis=1))
        if len(zero):
            for index in zero:
                if not _collapsed_uv_edge(face, poly, triangles[index], native_corners[index]):
                    raise DegeneratePreviewTriangle(
                        "Preview tessellation contains a degenerate triangle"
                    )
            # Only exact zero-geometric singular artifacts are removed, on the
            # independent mesh copy. No positive native area may be discarded.
            triangles = np.delete(triangles, zero, axis=0)
            if not len(triangles):
                raise IncompletePreviewTessellation("Preview tessellation omitted a face")
            poly.ResizeTriangles(len(triangles), False)
            for index, triangle in enumerate(triangles, start=1):
                poly.SetTriangle(index, Poly_Triangle(*(int(node) + 1 for node in triangle)))
        # Validate the coordinates the binary STL will actually contain.
        corners = encoded.astype(float)[triangles]
        cross = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
        if not np.all(np.isfinite(cross)) or np.any(np.linalg.norm(cross, axis=1) == 0):
            raise DegeneratePreviewTriangle("Preview tessellation contains a degenerate triangle")
        count += len(triangles)
    return count


CHORD_EDGE_TOLERANCE_FACTOR = 2.0


def _faces_bounded_by_loose_chords(shape: cq.Shape, deflection: float) -> list[cq.Face]:
    """Curved faces sharing a loose straight edge with a retained facet.

    A retained facet is a face of three straight edges. Where a curved face
    meets one, the shared edge is a mesh chord whose tolerance is its sag.
    Surface deflection control cannot bring triangles at that edge within a
    deflection smaller than the sag and can refine for hours.
    """

    limit = deflection * CHORD_EDGE_TOLERANCE_FACTOR
    owners = TopTools_IndexedDataMapOfShapeListOfShape()
    TopExp.MapShapesAndAncestors_s(shape.wrapped, TopAbs_EDGE, TopAbs_FACE, owners)

    def is_facet(face: TopoDS_Face) -> bool:
        edges = TopTools_IndexedMapOfShape()
        TopExp.MapShapes_s(face, TopAbs_EDGE, edges)
        return edges.Extent() == 3 and all(
            BRepAdaptor_Curve(TopoDS.Edge_s(edges.FindKey(index))).GetType() == GeomAbs_Line
            for index in range(1, 4)
        )

    found = TopTools_IndexedMapOfShape()
    for index in range(1, owners.Extent() + 1):
        edge = TopoDS.Edge_s(owners.FindKey(index))
        if (BRep_Tool.Tolerance_s(edge) <= limit
                or BRepAdaptor_Curve(edge).GetType() != GeomAbs_Line):
            continue
        neighbours = [TopoDS.Face_s(face) for face in owners.FindFromIndex(index)]
        if not any(is_facet(face) for face in neighbours):
            continue
        for face in neighbours:
            if BRepAdaptor_Surface(face).GetType() != GeomAbs_Plane:
                found.Add(face)
    return [cq.Face(found.FindKey(index)) for index in range(1, found.Extent() + 1)]


def _meshed(face: cq.Face) -> bool:
    triangulation = BRep_Tool.Triangulation_s(face.wrapped, TopLoc_Location())
    return triangulation is not None and triangulation.NbTriangles() >= 1


def premesh_loose_chord_faces(shape: cq.Shape, deflection: float, angle: float) -> None:
    """Mesh faces bounded by loose chords without surface deflection control.

    A later full meshing pass at the same deflection keeps these faces'
    triangulations and controls surface deflection everywhere else. A face
    this pass cannot mesh is meshed alone with control; if that fails too,
    every triangulation is removed so the full pass starts from scratch.
    """

    def parameters(controlled: bool) -> IMeshTools_Parameters:
        result = IMeshTools_Parameters()
        result.Deflection, result.Angle = deflection, angle
        result.Relative, result.InParallel = False, False
        result.ForceFaceDeflection = True
        result.ControlSurfaceDeflection = controlled
        result.EnableControlSurfaceDeflectionAllSurfaces = controlled
        return result

    for face in _faces_bounded_by_loose_chords(shape, deflection):
        BRepMesh_IncrementalMesh(face.wrapped, parameters(False))
        if _meshed(face):
            continue
        BRepTools.Clean_s(face.wrapped)
        BRepMesh_IncrementalMesh(face.wrapped, parameters(True))
        if not _meshed(face):
            BRepTools.Clean_s(shape.wrapped)
            return


def export_stl_preview(
    shape: cq.Shape,
    destination: Path,
    *,
    linear_deflection: float = 0.01,
    angular_deflection: float = 0.04,
    control_surface_deflection: bool = True,
) -> int:
    """Write a complete binary STL from a separate native copy; return triangles.

    This does not scale, repair, reorient or modify the caller's B-rep. Existing
    output survives meshing/writer failure. Native geometry acceptance and STEP
    export remain the caller's responsibility; this is only a preview helper.
    """
    if (not math.isfinite(linear_deflection) or linear_deflection <= 0
            or not math.isfinite(angular_deflection) or angular_deflection <= 0):
        raise ValueError("Preview deflections must be finite and positive")
    copied = cq.Shape.cast(BRepBuilderAPI_Copy(shape.wrapped, True, False).Shape())
    if not copied.isValid():
        raise ValueError("An invalid B-rep cannot produce a complete preview")
    parameters = IMeshTools_Parameters()
    parameters.Deflection, parameters.Angle = linear_deflection, angular_deflection
    parameters.Relative, parameters.InParallel = False, False
    # Surface deflection control inserts interior nodes; beside a tangent edge
    # some land nanometres from the edge and form slivers that collapse when
    # written as float32. Callers may retry without it.
    parameters.ControlSurfaceDeflection = control_surface_deflection
    parameters.ForceFaceDeflection = True
    parameters.EnableControlSurfaceDeflectionAllSurfaces = control_surface_deflection
    if control_surface_deflection:
        premesh_loose_chord_faces(copied, linear_deflection, angular_deflection)
    mesher = BRepMesh_IncrementalMesh(copied.wrapped, parameters)
    if not mesher.IsDone():
        raise ValueError("Preview tessellation did not complete")
    triangles = _complete_triangles(copied)
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=destination.parent, prefix=".step-preview-", suffix=".stl", delete=False,
    ) as temporary:
        staged = Path(temporary.name)
    try:
        writer = StlAPI_Writer()
        writer.ASCIIMode = False
        if not writer.Write(copied.wrapped, str(staged)):
            raise ValueError("The native preview STL writer failed")
        with staged.open("rb") as stream:
            stream.seek(80)
            encoded_count = stream.read(4)
        if (len(encoded_count) != 4 or struct.unpack("<I", encoded_count)[0] != triangles
                or staged.stat().st_size != 84 + triangles * 50):
            raise ValueError("The preview STL does not contain every tessellated triangle")
        os.replace(staged, destination)
    finally:
        staged.unlink(missing_ok=True)
    return triangles
