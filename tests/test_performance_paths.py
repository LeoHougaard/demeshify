"""Faster execution paths must reproduce the original results exactly."""

import hashlib
import json
import os
import re
import subprocess
import sys
import time
from types import SimpleNamespace

import cadquery as cq
import numpy as np
import pytest
import trimesh

from app import jobs, step, storage
from app import surface_reconstruction as surface_reconstruction
from app.ray_contains import point_containment

linux_only = pytest.mark.skipif(
    not sys.platform.startswith("linux"), reason="the worker is forked only on Linux"
)
posix_only = pytest.mark.skipif(
    sys.platform == "win32", reason="Windows starts every job in a fresh interpreter"
)


def _meshes():
    yield trimesh.creation.box(extents=(3, 2, 1))
    yield trimesh.creation.icosphere(subdivisions=3, radius=5)
    yield trimesh.creation.torus(major_radius=8, minor_radius=2, major_sections=48,
                                 minor_sections=24)
    yield trimesh.creation.annulus(r_min=2, r_max=4, height=3, sections=40)
    open_box = trimesh.creation.box(extents=(4, 4, 4))
    open_box.faces = open_box.faces[2:]
    yield open_box


@pytest.mark.parametrize("mesh", list(_meshes()))
def test_parallel_ray_containment_matches_trimesh_including_surface_points(mesh):
    rng = np.random.default_rng(4)
    low, high = mesh.bounds
    direction = np.array([0.4395064455, 0.617598629942, 0.652231566745])
    edges = mesh.vertices[mesh.edges_unique]
    point_sets = [
        rng.uniform(low - 0.2 * (high - low), high + 0.2 * (high - low), size=(1500, 3)),
        mesh.vertices,
        mesh.triangles_center,
        edges.mean(axis=1),
        mesh.triangles_center + mesh.face_normals * 1e-5,
        mesh.triangles_center - mesh.face_normals * 1e-5,
        # Default rays through mesh vertices exercise the randomized retry.
        mesh.vertices - direction * float(np.max(high - low)) * 0.3,
    ]
    contains = point_containment(mesh)
    for points in point_sets:
        np.random.seed(99)
        expected = mesh.contains(points)
        expected_state = np.random.get_state()
        np.random.seed(99)
        actual = contains(points)
        actual_state = np.random.get_state()
        assert np.array_equal(actual, expected)
        # The retry draws the same random directions as trimesh.
        assert np.array_equal(actual_state[1], expected_state[1])
        assert actual_state[2] == expected_state[2]


def test_parallel_ray_containment_answers_other_queries_exactly():
    mesh = trimesh.creation.icosphere(subdivisions=2, radius=3)
    contains = point_containment(mesh)
    points = np.random.default_rng(1).uniform(-4, 4, size=(300, 3))
    assert np.array_equal(contains(points), mesh.contains(points))
    # Rays in different directions bypass the projection and query the R-tree.
    intersector = contains.__closure__[0].cell_contents
    origins = np.zeros((3, 3))
    directions = np.eye(3)
    expected = mesh.ray.intersects_id(origins, directions, multiple_hits=True)
    actual = intersector.intersects_id(origins, directions, multiple_hits=True)
    assert sorted(zip(*expected, strict=True)) == sorted(zip(*actual, strict=True))


def _write_box(path):
    trimesh.creation.box(extents=(7, 5, 3)).export(path)
    return path


def _outputs(directory):
    step_text = (directory / "reconstruction.step").read_text(encoding="utf-8")
    report = json.loads((directory / "report.json").read_text(encoding="utf-8"))
    report.pop("elapsed_seconds")
    report.pop("id")
    return (
        re.sub(r"FILE_NAME\([^;]*;", "", step_text, flags=re.S),
        (directory / "reconstruction.stl").read_bytes(),
        report,
    )


_CONVERT = """
import sys
from pathlib import Path
from app import surface_reconstruction
expected_fork = sys.argv[2] == "1"
assert surface_reconstruction._can_fork_worker() is expected_fork
calls = []
original = surface_reconstruction._run_forked_worker
surface_reconstruction._run_forked_worker = lambda *a, **k: calls.append(a) or original(*a, **k)
report = surface_reconstruction.reconstruct_surfaces("fork-check", Path(sys.argv[1]), "box.stl")
assert report.status == "complete" and bool(calls) is expected_fork
"""


@linux_only
def test_forked_worker_matches_a_fresh_interpreter(tmp_path):
    results = []
    for fork in ("1", "0"):
        directory = tmp_path / f"fork-{fork}"
        directory.mkdir()
        stl_path = _write_box(directory / "input.stl")
        subprocess.run(
            [sys.executable, "-c", _CONVERT, str(stl_path), fork],
            cwd=storage.ROOT, env={**os.environ, "STL_TO_STEP_FORK_WORKER": fork},
            check=True, timeout=600,
        )
        results.append(_outputs(directory))
    assert results[0] == results[1]


def test_fork_requires_a_process_that_has_not_written_step(tmp_path):
    # OCCT numbers STEP products per process; a forked worker would continue
    # this process's count instead of starting at one like a fresh worker.
    cq.exporters.export(cq.Workplane("XY").box(1, 1, 1), str(tmp_path / "written.step"))
    assert not surface_reconstruction._step_writer_is_pristine()
    assert not surface_reconstruction._can_fork_worker()


@linux_only
def test_forked_worker_contains_a_native_crash(tmp_path):
    command = [sys.executable, "-m", "app.surface_worker", "--run-id", "x",
               "--stl-path", str(tmp_path / "missing.stl"), "--original-name", "x"]
    completed = surface_reconstruction._run_forked_worker(command, cwd=tmp_path, timeout=60)
    # A missing input is an ordinary Python failure in the worker.
    assert completed.returncode == 1
    assert "missing.stl" in completed.stderr

    def crash(argv):
        import faulthandler

        faulthandler.disable()  # pytest's crash report is noise for this signal
        os.kill(os.getpid(), 11)

    import app.surface_worker as surface_worker

    original = surface_worker.main
    surface_worker.main = crash
    try:
        completed = surface_reconstruction._run_forked_worker(command, cwd=tmp_path, timeout=60)
    finally:
        surface_worker.main = original
    assert completed.returncode == -11
    assert os.getpid()  # the parent survived


@linux_only
def test_forked_worker_deadline_kills_the_child(tmp_path):
    import app.surface_worker as surface_worker

    original = surface_worker.main

    def hang(argv):
        print("started", flush=True)
        time.sleep(60)

    surface_worker.main = hang
    started = time.monotonic()
    try:
        with pytest.raises(subprocess.TimeoutExpired) as raised:
            surface_reconstruction._run_forked_worker(
                [sys.executable, "-m", "app.surface_worker"], cwd=tmp_path, timeout=0.5,
            )
    finally:
        surface_worker.main = original
    assert time.monotonic() - started < 10
    assert "started" in raised.value.stdout


def test_fork_is_refused_when_other_threads_exist(monkeypatch):
    import threading

    stop = threading.Event()
    thread = threading.Thread(target=stop.wait)
    thread.start()
    try:
        assert not surface_reconstruction._can_fork_worker()
    finally:
        stop.set()
        thread.join()
    monkeypatch.setenv("STL_TO_STEP_FORK_WORKER", "0")
    assert not surface_reconstruction._can_fork_worker()


@posix_only
def test_standby_worker_serves_one_job_with_identical_results(tmp_path, monkeypatch):
    monkeypatch.setattr(storage, "RUNS", tmp_path)
    jobs.reset_job_system()
    outputs = []
    try:
        for warm in (False, True):
            jobs.enable_standby_worker(warm)
            standby = jobs._STANDBY
            assert (standby is not None) == warm
            run_id = ("b" if warm else "a") * 32
            directory = tmp_path / run_id
            directory.mkdir()
            stl_path = _write_box(directory / "input.stl")
            report = jobs.reconstruct_in_worker(
                run_id, stl_path, "box.stl", "mm", engine="surface_brep",
            )
            assert report.status == "complete"
            if warm:
                # The prepared worker ran this job and exited; a new one waits.
                assert standby[1].wait(timeout=30) == 0
                assert jobs._STANDBY is not None and jobs._STANDBY[1] is not standby[1]
            assert (directory / "geometry-worker.stdout.log").is_file()
            outputs.append(_outputs(directory))
        assert outputs[0] == outputs[1]
    finally:
        jobs.terminate_job_processes()
        jobs.enable_standby_worker(False)
        jobs.reset_job_system()
    assert jobs._STANDBY is None


@posix_only
def test_standby_worker_is_not_used_for_a_different_environment(tmp_path, monkeypatch):
    monkeypatch.setattr(storage, "RUNS", tmp_path / "first")
    jobs.reset_job_system()
    try:
        jobs.enable_standby_worker()
        original = jobs._STANDBY[1]
        monkeypatch.setattr(storage, "RUNS", tmp_path / "second")
        assert jobs._claim_standby(jobs._worker_environment()) is None
        assert original.wait(timeout=30) is not None
    finally:
        jobs.enable_standby_worker(False)
        jobs.reset_job_system()


def test_standby_worker_can_be_disabled(monkeypatch):
    monkeypatch.setenv("STL_TO_STEP_WARM_WORKER", "0")
    try:
        jobs.enable_standby_worker()
        assert jobs._STANDBY is None
    finally:
        jobs.enable_standby_worker(False)


def test_inspected_step_is_reused_once_and_only_for_identical_bytes(tmp_path):
    path = tmp_path / "part.step"
    cq.exporters.export(cq.Workplane("XY").box(3, 2, 1), str(path))
    first = step.load_step_shape(path)
    step.offer_inspected_step(path, first, valid=True)
    assert step.load_step_shape(path) is first
    assert step.shape_is_valid(first) is True
    # Consumed: the next read parses the file again.
    second = step.load_step_shape(path)
    assert second is not first

    step.offer_inspected_step(path, second, valid=True)
    cq.exporters.export(cq.Workplane("XY").box(4, 2, 1), str(path))
    assert step.load_step_shape(path) is not second

    # A recorded validity applies only to the handed-over object, once.
    third = step.load_step_shape(path)
    step.offer_inspected_step(path, third, valid=False)
    assert step.load_step_shape(path) is third
    other = SimpleNamespace(isValid=lambda: True)
    assert step.shape_is_valid(other) is True
    assert step.shape_is_valid(third) is True


def test_inspected_step_identity_includes_the_full_contents(tmp_path):
    path = tmp_path / "part.step"
    cq.exporters.export(cq.Workplane("XY").box(3, 2, 1), str(path))
    digest = hashlib.sha256(path.read_bytes()).digest()
    assert step._step_identity(path) == (str(path.resolve()), digest)


@posix_only
def test_no_standby_worker_is_registered_after_shutdown(tmp_path, monkeypatch):
    monkeypatch.setattr(storage, "RUNS", tmp_path)
    jobs.reset_job_system()
    try:
        jobs.enable_standby_worker()
        standby = jobs._STANDBY[1]
        jobs.terminate_job_processes()
        assert jobs._STANDBY is None
        assert standby.wait(timeout=30) is not None
        # A job finishing during shutdown must not start a replacement.
        jobs._start_standby()
        assert jobs._STANDBY is None
    finally:
        jobs.enable_standby_worker(False)
        jobs.reset_job_system()
