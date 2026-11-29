from collections import Counter

import cadquery as cq
import numpy as np

from app.intersecting_turns import recover_intersecting_turns
from app.mesh import load_mesh


def test_recovers_rotated_countersink_intersected_by_a_cross_bore(tmp_path):
    stock = cq.Solid.makeBox(14, 12, 10, cq.Vector(-7, -6, -5))
    source = stock.cut(
        cq.Solid.makeCylinder(3, 12, cq.Vector(0, 0, -6)),
        cq.Solid.makeCone(3, 4.5, 1.5, cq.Vector(0, 0, 3.5)),
        cq.Solid.makeCylinder(2, 16, cq.Vector(-8, 0, 1), cq.Vector(1, 0, 0)),
    ).clean().rotate((0, 0, 0), (1, 2, 3), 37)
    path = tmp_path / "bores.stl"
    source.exportStl(str(path), tolerance=0.004, angularTolerance=0.065,
                     relative=False, parallel=False)

    solid = recover_intersecting_turns(load_mesh(path, path.name))

    assert solid is not None and solid.isValid()
    assert len(solid.Shells()) == 1 and solid.Shells()[0].Closed()
    assert Counter(f.geomType() for f in solid.Faces()) == {"PLANE": 6, "CYLINDER": 3, "CONE": 1}
    assert np.isclose(solid.Volume(), source.Volume(), rtol=1e-5)
