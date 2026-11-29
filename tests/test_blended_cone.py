import math
from types import SimpleNamespace

import numpy as np
import pytest
import trimesh

from app.surface_graph import _blended_cone_regions, _boundary_loops


def blended_band(*, omit_cone_interior=False, perturb=False):
    angles = np.linspace(0.4, 1.0, 15)
    fillet = np.column_stack((np.sin(angles), 3 - np.cos(angles)))
    offsets = np.array([-1.0]) if omit_cone_interior else np.array([-1.0, -0.5])
    cone = fillet[0] + offsets[:, None] * np.array([1.0, np.tan(angles[0])])
    profile = np.vstack((cone, fillet))
    if perturb:
        profile[-4, 1] += 0.02
    n = 64
    theta = np.arange(n) * math.tau / n
    vertices = np.array([(r * np.cos(t), r * np.sin(t), z) for z, r in profile for t in theta])
    faces = []
    for i in range(len(profile) - 1):
        for j in range(n):
            a, b = n * i + j, n * i + (j + 1) % n
            faces.extend(((a, b, b + n), (a, b + n, a + n)))
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    transform = trimesh.transformations.rotation_matrix(0.6, (1, 2, 3))
    transform[:3, 3] = (3, -1, 5)
    mesh.apply_transform(transform)
    data = SimpleNamespace(mesh=mesh, diagonal=np.linalg.norm(mesh.extents))
    faces = np.arange(len(mesh.faces))
    return data, faces, _boundary_loops(mesh, faces)


def test_recovers_only_the_complete_source_cone_and_toroidal_blend():
    data, faces, loops = blended_band()
    result = _blended_cone_regions(data, faces, loops, 1e-4, 5.0, 1e-5)
    assert [fit.kind for fit, _ in result] == ["cone", "torus"]
    assert sorted(np.concatenate([indices for _, indices in result])) == list(faces)
    cone, torus = [fit for fit, _ in result]
    assert cone.parameters["semi_angle"] == pytest.approx(0.4, abs=1e-4)
    assert torus.parameters["minor_radius"] == pytest.approx(1.0, abs=1e-4)
    assert torus.parameters["major_radius"] == pytest.approx(3.0, abs=1e-4)


@pytest.mark.parametrize("options", [{"omit_cone_interior": True}, {"perturb": True}])
def test_rejects_unsupported_or_non_circular_profile_without_partial_ownership(options):
    data, faces, loops = blended_band(**options)
    assert not _blended_cone_regions(data, faces, loops, 1e-4, 5.0, 1e-5)


def test_a_slot_crossing_the_blend_is_retained():
    data, faces, _ = blended_band()
    # Drop one longitudinal strip. Revolving the remaining meridian would
    # silently fill the slot even though every surviving node fits perfectly.
    retained = faces[(faces // 2) % 64 != 0]
    loops = _boundary_loops(data.mesh, retained)
    assert not _blended_cone_regions(data, retained, loops, 1e-4, 5.0, 1e-5)
