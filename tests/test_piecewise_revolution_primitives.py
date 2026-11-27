import math
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import trimesh

import app.surface_graph as graph
from app.surface_graph import (
    SurfaceOfRevolutionPatch,
    _boundary_loops,
    _build_adjacency,
    _fit_component,
    _make_analytic_patch,
    _piecewise_linear_revolution_regions,
)


def revolved_source(profile, *, sections=48, phases=None):
    profile = np.asarray(profile, dtype=float)
    angles = np.arange(sections) * math.tau / sections
    phases = np.zeros(len(profile)) if phases is None else phases
    vertices = np.asarray([(radius * np.cos(angle), radius * np.sin(angle), axial)
                           for (axial, radius), phase in zip(profile, phases, strict=True)
                           for angle in angles + phase])
    faces = []
    for row in range(len(profile) - 1):
        for column in range(sections):
            low = row * sections + column
            next_low = row * sections + (column + 1) % sections
            faces.extend(((low, next_low, next_low + sections),
                          (low, next_low + sections, low + sections)))
    rotation = trimesh.transformations.rotation_matrix(.63, (1., -2., .5))
    vertices = trimesh.transform_points(vertices, rotation)
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    axis = rotation[:3, 2].copy()
    meridian = trimesh.transform_points(np.column_stack((profile[:, 1],
                                                        np.zeros(len(profile)), profile[:, 0])),
                                       rotation)
    indices = np.arange(len(mesh.faces))
    patch = SurfaceOfRevolutionPatch(
        'revolution-source', indices, np.arange(len(vertices)), np.zeros(3), axis,
        rotation[:3, 0].copy(), meridian, float(mesh.area), _boundary_loops(mesh, indices),
        0., 0., 0.,
    )
    return SimpleNamespace(mesh=mesh, diagonal=float(np.linalg.norm(mesh.extents))), patch


def assert_exact_shared_ring(data, pieces, axis, axial, radius):
    patches = [_make_analytic_patch(data.mesh, fit, indices, number)
               for number, (fit, indices) in enumerate(pieces, 1)]
    labels = np.empty(len(data.mesh.faces), dtype=object)
    for patch in patches:
        labels[patch.face_indices] = patch.patch_id
    adjacency = _build_adjacency(data.mesh, labels, patches, 1e-4)
    assert len(adjacency) == 1
    assert len(adjacency[0].boundary_curves) == 1
    ring = adjacency[0].boundary_curves[0]
    assert len(ring) == 49
    assert ring @ axis == pytest.approx(np.full(len(ring), axial), abs=1e-12)
    assert np.linalg.norm(ring - np.outer(ring @ axis, axis), axis=1) == pytest.approx(
        np.full(len(ring), radius), abs=1e-12,
    )
    assert np.array_equal(np.sort(np.concatenate([indices for _, indices in pieces])),
                          np.arange(len(data.mesh.faces)))


@pytest.mark.parametrize('profile', [
    [(0., 2.), (1., 2.), (1.5, 2.25), (2., 2.5)],
    [(0., 2.5), (.5, 2.25), (1., 2.), (2., 2.)],
])
def test_cone_cylinder_breakpoint_retains_exact_source_shared_ring(profile):
    data, patch = revolved_source(profile)
    original_vertices = data.mesh.vertices.copy()
    pieces = _piecewise_linear_revolution_regions(data, patch, 1e-4, 5., 1e-4)
    assert sorted(fit.kind for fit, _ in pieces) == ['cone', 'cylinder']
    cone = next(fit for fit, _ in pieces if fit.kind == 'cone')
    cylinder = next(fit for fit, _ in pieces if fit.kind == 'cylinder')
    assert math.tan(cone.parameters['semi_angle']) == pytest.approx(.5, abs=1e-8)
    assert cylinder.parameters['radius'] == pytest.approx(2., abs=1e-8)
    assert all(fit.max_error < 1e-8 for fit, _ in pieces)
    assert np.array_equal(data.mesh.vertices, original_vertices)
    assert_exact_shared_ring(data, pieces, patch.axis, 1., 2.)


def test_two_distinct_cone_slopes_preserve_the_existing_meridian_corner():
    data, patch = revolved_source([(0., 2.), (.5, 2.1), (1., 2.2),
                                   (1.5, 2.45), (2., 2.7)])
    pieces = _piecewise_linear_revolution_regions(data, patch, 1e-4, 5., 1e-4)
    assert [fit.kind for fit, _ in pieces] == ['cone', 'cone']
    slopes = sorted(math.tan(fit.parameters['semi_angle']) for fit, _ in pieces)
    assert slopes == pytest.approx([.2, .5], abs=1e-8)
    assert_exact_shared_ring(data, pieces, patch.axis, 1., 2.2)


def test_staggered_angular_rows_do_not_fragment_an_exact_conical_meridian():
    data, patch = revolved_source(
        [(0., 2.), (1., 2.), (1.5, 2.25), (2., 2.5)], sections=48,
        phases=(0., math.pi / 48, 0., math.pi / 48),
    )
    cone_angles = np.arcsin(np.clip(data.mesh.face_normals[96:] @ patch.axis, -1., 1.))
    assert np.ptp(cone_angles) > math.radians(.5)
    pieces = _piecewise_linear_revolution_regions(data, patch, 1e-4, 5., 1e-4)
    assert sorted(fit.kind for fit, _ in pieces) == ['cone', 'cylinder']
    assert all(fit.max_error < 1e-8 for fit, _ in pieces)
    assert np.array_equal(np.sort(np.concatenate([indices for _, indices in pieces])),
                          np.arange(len(data.mesh.faces)))


def test_coarse_staggered_rows_do_not_bypass_existing_primitive_validation():
    data, patch = revolved_source(
        [(0., 2.), (1., 2.), (1.5, 2.25), (2., 2.5)], sections=24,
        phases=(0., math.pi / 24, 0., math.pi / 24),
    )
    assert _fit_component(data, np.arange(48), 1e-4, 5.,
                          allowed_kinds=('cylinder',)) is None
    assert _fit_component(data, np.arange(48, 144), 1e-4, 5.,
                          allowed_kinds=('cone',)) is None
    assert _piecewise_linear_revolution_regions(data, patch, 1e-4, 5., 1e-4) == []


def test_rounded_meridian_is_not_replaced_by_independent_conical_chords():
    angles = np.asarray((0., .2, .4, .6))
    data, patch = revolved_source(np.column_stack((np.sin(angles), 2. - np.cos(angles))))
    # A single tessellated meridian interval can fit a cone, which is why the
    # extra independent interior level is necessary before splitting a curve.
    chord_fit = _fit_component(data, np.arange(96), 1e-4, 5., allowed_kinds=('cone',))
    assert chord_fit is not None and chord_fit.kind == 'cone'
    assert _piecewise_linear_revolution_regions(data, patch, 1e-4, 5., 1e-4) == []


def test_tangent_cylinder_and_round_meridian_remain_one_original_region():
    angles = np.asarray((.2, .4))
    rounded = np.column_stack((1. + .5 * np.sin(angles), 2. + .5 * (1. - np.cos(angles))))
    data, patch = revolved_source(np.vstack(((0., 2.), (1., 2.), rounded)))
    original = patch.face_indices.copy()
    assert _piecewise_linear_revolution_regions(data, patch, 1e-4, 5., 1e-4) == []
    assert np.array_equal(patch.face_indices, original)


def test_single_existing_conical_support_is_not_fragmented():
    data, patch = revolved_source([(0., 2.), (.5, 2.25), (1., 2.5)])
    assert _piecewise_linear_revolution_regions(data, patch, 1e-4, 5., 1e-4) == []


def source_cylinders(data, indices):
    cylinders = []
    for number, faces in enumerate(indices, 1):
        fit = graph._fit_component(data, faces, 1e-4, 5., allowed_kinds=('cylinder',))
        assert fit is not None and fit.kind == 'cylinder'
        cylinders.append(graph._make_analytic_patch(data.mesh, fit, faces, number))
    return cylinders


def meridian_with_source_supports(profile):
    data, patch = revolved_source(profile)
    indices = [np.arange(96), np.arange(len(data.mesh.faces) - 96, len(data.mesh.faces))]
    cylinders = source_cylinders(data, indices)
    residual = np.arange(96, len(data.mesh.faces) - 96)
    return data, patch, cylinders, residual


def test_source_coaxial_axis_can_partition_before_generic_revolution_is_fit():
    data, patch, cylinders, residual = meridian_with_source_supports(
        [(0., 2.), (1., 2.), (1.5, 2.1), (2., 2.2),
         (2.5, 2.45), (3., 2.7), (4., 2.7)])
    before = data.mesh.vertices.copy()
    axis = graph._coaxial_cylinder_axis(cylinders, data.diagonal, 1e-4)
    assert axis is not None and abs(float(axis @ patch.axis)) == pytest.approx(1.)
    pieces = graph._coaxial_profile_regions(data, residual, axis, 1e-4, 5., 1e-4)
    assert [fit.kind for fit, _ in pieces] == ['cone', 'cone']
    assert [len(faces) for _, faces in pieces] == [192, 192]
    assert max(fit.max_error for fit, _ in pieces) < 1e-8
    assert np.array_equal(np.sort(np.concatenate([faces for _, faces in pieces])), residual)
    assert np.array_equal(data.mesh.vertices, before)


def test_one_source_cylinder_or_duplicate_ownership_cannot_establish_axis():
    data, _, cylinders, _ = meridian_with_source_supports(
        [(0., 2.), (1., 2.), (1.5, 2.1), (2., 2.2), (3., 2.2)])
    assert graph._coaxial_cylinder_axis(cylinders[:1], data.diagonal, 1e-4) is None
    duplicate = replace(cylinders[0], patch_id='cylinder-duplicate')
    assert graph._coaxial_cylinder_axis(
        [cylinders[0], duplicate], data.diagonal, 1e-4) is None


@pytest.mark.parametrize('alteration', ['offset', 'different_axis'])
def test_independent_real_cylinder_geometry_must_be_coaxial(alteration):
    first, _ = revolved_source([(0., 2.), (1., 2.)])
    other = first.mesh.copy()
    if alteration == 'offset':
        other.apply_translation((5., 0., 0.))
    else:
        other.apply_transform(trimesh.transformations.rotation_matrix(.2, (1., 0., 0.)))
    mesh = trimesh.util.concatenate([first.mesh, other])
    data = SimpleNamespace(mesh=mesh, diagonal=float(np.linalg.norm(mesh.extents)))
    cylinders = source_cylinders(data, [np.arange(96), np.arange(96, 192)])
    assert graph._coaxial_cylinder_axis(cylinders, data.diagonal, 1e-4) is None


def test_source_supported_axis_does_not_turn_rounded_meridian_into_cones():
    data, _, cylinders, residual = meridian_with_source_supports(
        [(0., 2.), (1., 2.), (1.2, 2.02), (1.4, 2.08),
         (1.6, 2.18), (2.6, 2.18)])
    axis = graph._coaxial_cylinder_axis(cylinders, data.diagonal, 1e-4)
    assert axis is not None
    assert graph._coaxial_profile_regions(
        data, residual, axis, 1e-4, 5., 1e-4) == []


def test_whole_source_cone_survives_before_any_local_or_generic_fit():
    data, _, cylinders, residual = meridian_with_source_supports(
        [(0., 2.), (1., 2.), (1.5, 2.25), (2., 2.5), (3., 2.5)])
    axis = graph._coaxial_cylinder_axis(cylinders, data.diagonal, 1e-4)
    assert axis is not None
    assert graph._piecewise_linear_axis_regions(
        data, residual, axis, 1e-4, 5., 1e-4) == []
    pieces = graph._coaxial_profile_regions(data, residual, axis, 1e-4, 5., 1e-4)
    assert len(pieces) == 1 and pieces[0][0].kind == 'cone'
    assert np.array_equal(pieces[0][1], residual)
    assert pieces[0][0].max_error < 1e-8

def test_revolution_axis_jacobian_matches_centered_differences():
    rng = np.random.default_rng(17)
    centers = rng.normal(size=(31, 3))
    normals = rng.normal(size=centers.shape)
    normals /= np.linalg.norm(normals, axis=1)[:, None]
    x = np.array([0.3, -0.6, 0.4, 1.2, 0.4, -0.7])
    scale = 4.0
    centers[0] = x[3:] + x[:3] * 0.2

    def residual(params):
        length = np.linalg.norm(params[:3])
        tangent = np.cross(params[:3] / length, centers - params[3:])
        radii = np.maximum(np.linalg.norm(tangent, axis=1), scale * 1e-5)
        return np.r_[np.sum(normals * tangent, axis=1) / radii, 0.1 * (length - 1)]

    step = 1e-7
    numerical = np.column_stack([
        (residual(x + delta) - residual(x - delta)) / (2 * step)
        for delta in np.eye(6) * step
    ])
    np.testing.assert_allclose(
        graph._revolution_normal_jacobian(x, centers, normals, scale),
        numerical, atol=1e-8, rtol=1e-7,
    )


@pytest.mark.parametrize("alteration", [
    "none", "two_rings", "curved", "shifted_contact", "exact_cylinder", "offset_axis",
])
def test_cone_fillet_requires_matching_contact_and_a_straight_meridian(alteration):
    # A circular meridian starts tangent to the datum plane and ends with
    # slope 1/2. Trim one angular sector from the rotated source mesh.
    angle = np.linspace(0., math.atan(2), 17)
    profile = list(zip(0.5 * (1 - np.cos(angle)), 3 + 0.5 * np.sin(angle), strict=True))
    h, radius = profile[-1]
    offsets = [1.] if alteration == "two_rings" else [.5, 1.]
    for offset in offsets:
        bow = .025 if alteration == "curved" and offset == .5 else 0.
        slope = 0. if alteration == "exact_cylinder" else .5
        profile.append((h + offset, radius + slope * offset + bow))
    data, revolution = revolved_source(profile)
    mesh, axis = data.mesh, revolution.axis
    # Each row has 48 segments. Use the first twelve in each row.
    rows = np.arange(len(mesh.faces)).reshape(-1, 96)[:, :24]
    blend_faces = rows[:16].flatten()
    flank_faces = rows[16:].flatten()
    torus = _make_analytic_patch(mesh, graph._AnalyticFit("torus", {
        "center": .5 * axis, "axis": axis, "major_radius": 3., "minor_radius": .5,
    }, 0., 0., 0., 0.), blend_faces, 1)
    plane = SimpleNamespace(origin=np.zeros(3), normal=axis)
    cylinder = SimpleNamespace(face_indices=flank_faces, max_error=.01)
    rim = mesh.vertices[:13]
    contact = mesh.vertices[48 * 16:48 * 16 + 13].copy()
    if alteration == "shifted_contact":
        contact += .01 * axis
    datum = SimpleNamespace(axis=axis, origin=np.zeros(3), max_error=0.)
    if alteration == "offset_axis":
        datum.origin += np.cross(axis, [0.1, 0., 0.])
    result = graph._fit_tangent_cone_fillet(
        mesh, plane, rim, torus, [cylinder], contact, 1e-3, 5., 1, datum,
    )
    if alteration != "none":
        assert result is None
        return
    cone, blend = result
    assert cone.shared_fillet_trim and math.tan(cone.semi_angle) == pytest.approx(.5)
    assert np.array_equal(cone.face_indices, flank_faces)
    assert np.array_equal(blend.face_indices, blend_faces)
    assert blend.minor_radius == pytest.approx(.5)
    assert max(cone.max_error, blend.max_error) < 1e-10


@pytest.mark.parametrize("tilt_datum", [False, True])
@pytest.mark.parametrize("annular", [False, True])
def test_tilted_fillet_seed_uses_opposite_cylinder_to_select_plane(tilt_datum, annular):
    arc = np.linspace(0, math.atan(2), 17)
    profile = [(0., 2.5), *zip(.5 * (1 - np.cos(arc)), 3 + .5 * np.sin(arc), strict=True)]
    h, r = profile[-1]
    profile.extend([(h + .5, r + .25), (h + 1, r + .5), (h + 2, r + .5)])
    data, revolution = revolved_source(profile)
    mesh, axis = data.mesh, revolution.axis
    rows = np.arange(len(mesh.faces)).reshape(-1, 96)
    if not annular:
        rows = rows[:, :24]
    x, y = graph._plane_basis(axis)
    plane = graph.PlanarPatch(
        'plane-001', rows[0], np.unique(mesh.faces[rows[0]]), np.zeros(3),
        axis, x, y, mesh.area_faces[rows[0]].sum(), [], None,
    )
    # Independent torus fits on short sectors can tilt despite a well-defined
    # adjacent cylinder and plane. The joint solve rechecks every source node.
    seed_axis = np.cos(.03) * axis + np.sin(.03) * x
    torus = _make_analytic_patch(mesh, graph._AnalyticFit('torus', dict(
        center=.5 * axis, axis=seed_axis, major_radius=3., minor_radius=.5,
    ), 0., .01, 0., 0.), rows[1:17].flatten(), 1)
    cylinders = []
    for index, (faces, radius, error) in enumerate([
        (rows[17:19].flatten(), r, .01), (rows[19], r + .5, 0.),
    ], 1):
        cylinders.append(_make_analytic_patch(mesh, graph._AnalyticFit('cylinder', dict(
            origin=np.zeros(3), axis=axis, radius=radius, start=0., end=h + 2,
        ), 0., error, 0., 0.), faces, index))
    if tilt_datum:
        cylinders[-1].axis = seed_axis
    owners = np.full(len(mesh.faces), '', dtype=object)
    revolutions = []
    if annular:
        flank = cylinders.pop(0)
        revolutions.append(replace(
            revolution, face_indices=flank.face_indices, vertex_indices=flank.vertex_indices,
            boundary_loops=flank.boundary_loops, max_error=flank.max_error,
        ))
    for patch in (plane, torus, *cylinders, *revolutions):
        owners[patch.face_indices] = patch.patch_id
    surface = graph.SurfaceGraph(planar_patches=[plane], cylindrical_patches=cylinders,
                                 toroidal_patches=[torus], revolution_patches=revolutions,
                                 face_patch_ids=owners)
    graph._recover_tangent_cone_fillets(mesh, surface, 1e-3, 5.)
    if tilt_datum:
        assert not surface.conical_patches
        expected = revolutions[0] if annular else cylinders[0]
        assert np.all(owners[rows[17:19]] == expected.patch_id)
        return
    assert len(surface.conical_patches) == 1
    assert not surface.revolution_patches
    assert surface.conical_patches[0].shared_fillet_trim
    assert np.all(owners[rows[17:19]] == surface.conical_patches[0].patch_id)
    assert np.allclose(surface.toroidal_patches[0].axis, axis)
