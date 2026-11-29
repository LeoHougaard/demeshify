import hashlib
from pathlib import Path

import cadquery as cq
import numpy as np
from OCP.Poly import Poly_Triangulation
from OCP.TopAbs import (
    TopAbs_EDGE,
    TopAbs_FACE,
    TopAbs_SHELL,
    TopAbs_VERTEX,
    TopAbs_WIRE,
)
from OCP.TopExp import TopExp
from OCP.TopLoc import TopLoc_Location
from OCP.TopTools import TopTools_IndexedMapOfShape


def triangulation_arrays(
    poly: Poly_Triangulation, location: TopLoc_Location,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract placed nodes and zero-based native triangles in OCCT order."""
    nodes = (poly.Node(i) for i in range(1, poly.NbNodes() + 1))
    if not location.IsIdentity():
        transform = location.Transformation()
        nodes = (point.Transformed(transform) for point in nodes)
    points = np.asarray([point.Coord() for point in nodes], dtype=np.float64)
    triangles = np.asarray(
        [poly.Triangle(i).Get() for i in range(1, poly.NbTriangles() + 1)], dtype=np.int64,
    )
    triangles -= 1
    return points.reshape(-1, 3), triangles.reshape(-1, 3)


# One parsed STEP that its reader has only inspected (validity, topology
# counts), offered once to the next reader of the same bytes. Parsing dense
# faceted STEP files takes seconds and is deterministic, so this is the shape
# a second parse would return.
_INSPECTED_STEP: tuple[str, bytes, cq.Shape, bool | None] | None = None
# The handed-over shape and its already computed ``isValid()`` result.
_HANDED_OVER_VALIDITY: tuple[cq.Shape, bool] | None = None


def _step_identity(path: Path) -> tuple[str, bytes]:
    resolved = Path(path).resolve()
    return str(resolved), hashlib.sha256(resolved.read_bytes()).digest()


def offer_inspected_step(path: Path, shape: cq.Shape, *, valid: bool | None = None) -> None:
    """Let the next ``load_step_shape(path)`` reuse an unmodified parse once.

    Only pass a shape returned by ``load_step_shape(path)`` that has been read
    but not meshed, edited or used as a modelling argument since. ``valid`` is
    its ``isValid()`` result, if already computed, for ``shape_is_valid``.
    """

    global _INSPECTED_STEP
    try:
        _INSPECTED_STEP = (*_step_identity(path), shape, valid)
    except OSError:
        _INSPECTED_STEP = None


def shape_is_valid(shape: cq.Shape) -> bool:
    """``shape.isValid()``; the first check of a handed-over parse reuses its result."""

    global _HANDED_OVER_VALIDITY
    known, _HANDED_OVER_VALIDITY = _HANDED_OVER_VALIDITY, None
    if known is not None and known[0] is shape:
        return known[1]
    return shape.isValid()


def load_step_shape(path: Path) -> cq.Shape:
    """Read every transfer root without discarding or merging its geometry."""

    global _INSPECTED_STEP, _HANDED_OVER_VALIDITY
    offered, _INSPECTED_STEP = _INSPECTED_STEP, None
    _HANDED_OVER_VALIDITY = None
    if offered is not None:
        try:
            if _step_identity(path) == offered[:2]:
                if offered[3] is not None:
                    _HANDED_OVER_VALIDITY = (offered[2], offered[3])
                return offered[2]
        except OSError:
            pass
    roots = cq.importers.importStep(str(path)).vals()
    if not roots:
        raise ValueError("The STEP contains no transferred geometry")
    return roots[0] if len(roots) == 1 else cq.Compound.makeCompound(roots)


def unowned_geometry_counts(shape: cq.Shape) -> dict[str, int]:
    """Count topology outside the solids, including free wires and vertices.

    Compare native topology identities, rather than bounds or sampled surfaces.
    A map unions shared subshapes so multi-solid assemblies are not double counted.
    Compound containers are allowed; every geometric subshape must belong to a solid.
    """

    solids = shape.Solids()
    counts = {}
    for name, kind in (
        ("shell", TopAbs_SHELL),
        ("face", TopAbs_FACE),
        ("wire", TopAbs_WIRE),
        ("edge", TopAbs_EDGE),
        ("vertex", TopAbs_VERTEX),
    ):
        delivered = TopTools_IndexedMapOfShape()
        owned = TopTools_IndexedMapOfShape()
        TopExp.MapShapes_s(shape.wrapped, kind, delivered)
        for solid in solids:
            TopExp.MapShapes_s(solid.wrapped, kind, owned)
        difference = delivered.Extent() - owned.Extent()
        if difference:
            counts[name] = difference
    return counts
