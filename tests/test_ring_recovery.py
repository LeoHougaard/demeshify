from collections import Counter

import cadquery as cq

from app.mesh import load_mesh
from app.ring_recovery import recover_ring_revolution


def test_rotated_stepped_sleeve_keeps_shoulder_cone_and_rounds(tmp_path):
    path = tmp_path / "sleeve.stl"
    sleeve = (
        cq.Workplane("XZ").polyline([(3, 0), (8, 0), (8, 2), (6, 2), (6, 5),
                                    (5, 6), (3, 6)]).close().revolve()
        .edges("<Z").fillet(0.3).val()
        .rotate((0, 0, 0), (3, 2, 1), 47).translate((12, -7, 19))
    )
    sleeve.exportStl(str(path), tolerance=0.015, angularTolerance=0.12, relative=False)
    recovered = recover_ring_revolution(load_mesh(path, path.name))

    assert recovered is not None and recovered.isValid()
    assert Counter(f.geomType() for f in recovered.Faces()) == Counter(
        f.geomType() for f in sleeve.Faces()
    )
    assert abs(sleeve.Volume() - recovered.Volume()) < 0.0001


def test_broken_ring_does_not_fill_keyway(tmp_path):
    path = tmp_path / "slotted.stl"
    ring = cq.Workplane("XY").circle(8).circle(5).extrude(3)
    slot = cq.Workplane("XY").box(2, 1, 4).translate((5, 0, 1.5))
    keyed = ring.cut(slot).val()
    keyed.exportStl(str(path), tolerance=0.01, angularTolerance=0.1, relative=False)

    assert recover_ring_revolution(load_mesh(path, path.name)) is None
