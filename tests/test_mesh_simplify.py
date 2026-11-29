import cadquery as cq
import numpy as np
import trimesh

from app.mesh_simplify import cluster_simplify


def _subdivided(mesh, levels):
    for _ in range(levels):
        mesh = mesh.subdivide()
    return mesh


def test_planar_faces_and_sharp_corners_survive_simplification():
    box = _subdivided(trimesh.creation.box(extents=(30, 20, 10)), 5)
    simplified = cluster_simplify(box, 2_000)
    assert simplified is not None
    assert len(simplified.faces) < len(box.faces) / 4
    assert simplified.is_watertight
    # Every simplified vertex still lies on the box surface, including corners.
    distance = np.abs(np.abs(simplified.vertices) - np.array([15, 10, 5]))
    assert np.max(np.min(distance, axis=1)) < 1e-9
    assert abs(simplified.volume - box.volume) < 1e-6 * box.volume
    for corner in trimesh.creation.box(extents=(30, 20, 10)).vertices:
        assert np.min(np.linalg.norm(simplified.vertices - corner, axis=1)) < 1e-9


def test_bodies_and_holes_are_preserved(tmp_path):
    plate = (cq.Workplane("XY").box(40, 30, 6).faces(">Z").workplane()
             .rarray(20, 12, 2, 2).hole(5))
    path = tmp_path / "plate.stl"
    cq.exporters.export(plate, str(path), tolerance=0.01, angularTolerance=0.05)
    single = _subdivided(trimesh.load(path, force="mesh"), 2)
    copies = trimesh.util.concatenate([single, single.copy().apply_translation([60, 0, 0])])
    simplified = cluster_simplify(copies, 6_000)
    assert simplified is not None
    assert simplified.body_count == 2
    assert simplified.euler_number == copies.euler_number
    assert abs(simplified.volume - copies.volume) < 0.02 * copies.volume


def test_open_or_empty_inputs_are_refused():
    open_box = trimesh.creation.box()
    open_box.faces = open_box.faces[2:]
    assert cluster_simplify(open_box, 100) is None
    assert cluster_simplify(trimesh.creation.box(), 0) is None
