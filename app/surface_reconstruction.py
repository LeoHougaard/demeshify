from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import traceback
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import point_cloud_utils as pcu
import trimesh

from .jobs import CONVERSION_TIMEOUT_SECONDS
from .mesh import MeshData, load_mesh, mesh_warnings
from .prismatic_recovery import recover_prismatic_solid
from .schemas import ReconstructionReport, SurfaceBRepReport
from .scoring import _local_samples, _point_mesh_distances, score_exported_shape
from .storage import atomic_write_text
from .surface_brep import (
    build_bore_topology_brep,
    build_faceted_brep,
    build_planar_topology_brep,
    build_spherical_blend_brep,
    build_surface_brep,
    export_surface_brep,
)
from .verification import acceptance_threshold, passes_geometry_gate, verification_warnings


def _acceptance_threshold(diagonal: float) -> float:
    return acceptance_threshold(diagonal)


def _passes_surface_gate(result: object, score: object, threshold: float) -> bool:
    return bool(
        result.valid
        and result.closed
        and not result.faceted_fallback
        and not result.source_mesh_fallback
        and result.free_edge_count == 0
        and passes_geometry_gate(score, threshold)
    )


def _report_has_valid_solid(report: ReconstructionReport) -> bool:
    """Apply the geometric/STEP gate without relabeling facets as analytic."""

    surface = report.surface
    score = report.score
    diagonal = sum(value * value for value in report.mesh.dimensions_mm) ** 0.5
    return bool(
        surface
        and score
        and surface.closed
        and surface.free_edge_count == 0
        and passes_geometry_gate(score, _acceptance_threshold(diagonal))
    )


def _preserve_analytic_diagnostic(directory: Path) -> None:
    """Keep a failed fitted result beside the verified fallback carrier."""

    for source_name, diagnostic_name in (
        ("reconstruction.step", "analytic_diagnostic.step"),
        ("reconstruction.stl", "analytic_diagnostic.stl"),
        ("joined_surfaces.step", "analytic_diagnostic_joined_surfaces.step"),
        ("surface_graph.json", "analytic_diagnostic_surface_graph.json"),
        ("report.json", "analytic_diagnostic_report.json"),
    ):
        source = directory / source_name
        if source.is_file():
            source.replace(directory / diagnostic_name)


def _reconstruct_surfaces_direct(
    run_id: str,
    stl_path: Path,
    original_name: str,
    input_units: str = "mm",
    progress_callback: Callable[[str], None] | None = None,
    *,
    browser_recovery: bool = False,
) -> ReconstructionReport:
    """Recover, trim, sew, and verify a surface-based OpenCascade solid."""

    started = time.perf_counter()

    def update(label: str) -> None:
        if progress_callback is not None:
            progress_callback(label)

    update("reconstruction_started")
    data = load_mesh(stl_path, original_name, input_units)
    update(
        f"mesh_loaded triangles={data.report.triangle_count} "
        f"watertight={data.report.watertight}"
    )
    recovered = recover_prismatic_solid(data, run_id, stl_path.parent)
    if recovered is not None:
        recovered.elapsed_seconds = time.perf_counter() - started
        atomic_write_text(stl_path.parent / "report.json", recovered.model_dump_json(indent=2))
        update("surface_reconstruction_complete preview=reconstruction.stl")
        return recovered
    update("surface_detection_start")
    threshold = _acceptance_threshold(data.diagonal)
    def verify_alternative(candidate, prefix):
        with tempfile.TemporaryDirectory(dir=stl_path.parent, prefix=prefix) as temporary:
            working = Path(temporary)
            export_surface_brep(
                candidate, working, data.source_path, source_unit_scale=data.report.unit_scale,
            )
            grade = score_exported_shape(data, working, require_solid=True)
            if not _passes_surface_gate(candidate, grade, threshold):
                return None
            for name in ("reconstruction.step", "reconstruction.stl", "surface_graph.json"):
                shutil.copy2(working / name, stl_path.parent / name)
            return grade

    result = score = None
    try:
        candidate = build_spherical_blend_brep(data)
        if candidate is not None:
            update("surface_spherical_blend_verification_start")
            score = verify_alternative(candidate, "blend-")
            if score is not None:
                result = candidate
    except Exception:
        # A failed alternate construction leaves the ordinary fitter available.
        pass
    if result is None:
        result = build_surface_brep(data, update)
        if not result.closed and result.graph.cylindrical_patches and result.graph.conical_patches:
            try:
                from .creased_solid import recover_creased_solid

                candidate = recover_creased_solid(data, result.graph)
                if candidate is not None:
                    score = verify_alternative(candidate, "partition-")
                    if score is not None:
                        result = candidate
                        update("surface_partition_verified")
            except Exception:
                pass
        # Retain a supported bore on a closed carrier before scoring open diagnostics.
        if not result.closed and result.graph.freeform_patches and result.graph.cylindrical_patches:
            try:
                hybrid = build_bore_topology_brep(data, result.graph)
            except Exception:
                hybrid = None
            if hybrid is not None:
                result = hybrid
                update("surface_bore_topology_recovered")
        if score is None:
            update("surface_export_start")
            export_surface_brep(
                result, stl_path.parent, data.source_path, source_unit_scale=data.report.unit_scale,
            )
            diagnostic_only = (
                browser_recovery and data.report.watertight and not result.closed
                and bool(result.graph.freeform_patches)
            )
            if not diagnostic_only:
                update("surface_verification_start preview=reconstruction.stl")
                score = score_exported_shape(data, stl_path.parent, require_solid=False)
    passed = score is not None and _passes_surface_gate(result, score, threshold)

    if (
        not passed and data.report.watertight and data.report.body_count == 1
        and len(data.mesh.faces) < 20_000 and not result.graph.freeform_patches
        and time.perf_counter() - started < 60
    ):
        # Broad trim tolerances can collapse a small shoulder or hole boundary.
        # Retry only failed constructions; existing accepted models are retained.
        # The worker's process deadline also bounds this optional attempt.
        update("surface_fine_trimming_start")
        with tempfile.TemporaryDirectory(dir=stl_path.parent, prefix="fine-trim-") as temporary:
            working = Path(temporary)
            try:
                refined = build_surface_brep(data, update, trimming_tolerance_scale=0.1)
                export_surface_brep(
                    refined, working, data.source_path,
                    source_unit_scale=data.report.unit_scale,
                )
                refined_score = score_exported_shape(data, working, require_solid=False)
                if _passes_surface_gate(refined, refined_score, threshold):
                    for name in ("reconstruction.step", "reconstruction.stl", "surface_graph.json"):
                        shutil.copy2(working / name, stl_path.parent / name)
                    result, score, passed = refined, refined_score, True
                    result.warnings.append("Recovered the solid with a finer trimming tolerance.")
            except Exception:
                pass

    if not passed and not result.graph.freeform_patches:
        # Give the ordinary fine trimming retry first chance on analytic
        # models. Verify any source-topology repair on its own before adoption.
        with tempfile.TemporaryDirectory(
            dir=stl_path.parent, prefix="source-topology-",
        ) as temporary:
            working = Path(temporary)
            try:
                repair = None
                if time.perf_counter() - started < 60:
                    repair = build_planar_topology_brep(data, result.graph)
                if repair is None and not result.closed:
                    repair = build_bore_topology_brep(data, result.graph)
                if repair is not None:
                    update("surface_bore_topology_verification_start" if repair.faceted_fallback
                           else "surface_planar_topology_verification_start")
                    export_surface_brep(
                        repair, working, data.source_path,
                        source_unit_scale=data.report.unit_scale,
                    )
                    repair_score = score_exported_shape(data, working, require_solid=False)
                    if (repair.valid and repair.closed and repair.free_edge_count == 0
                            and passes_geometry_gate(repair_score, threshold)):
                        for name in (
                            "reconstruction.step", "reconstruction.stl", "surface_graph.json",
                        ):
                            shutil.copy2(working / name, stl_path.parent / name)
                        result, score = repair, repair_score
                        passed = _passes_surface_gate(result, score, threshold)
            except Exception:
                pass

    warnings = [*mesh_warnings(data), *result.warnings]
    if score is not None:
        warnings.extend(verification_warnings(score, threshold))
    if result.point_fitted_face_count:
        warnings.append(
            f"{result.point_fitted_face_count} residual regions were represented "
            "by B-spline surfaces fitted to STL boundary and interior nodes."
        )
    geometry_verified = (
        score is not None and result.valid and result.closed and result.free_edge_count == 0
        and passes_geometry_gate(score, threshold)
    )
    if score is None:
        warnings.append("Open fitted STEP retained for diagnosis. Distance scoring was skipped.")
    elif not passed and not geometry_verified:
        message = (
            "Surface recognition produced a valid fitted B-rep face set, but the "
            "joining experiment is not yet watertight. Closure is not used as a "
            "recognition criterion."
            if result.valid and score.valid_brep and not result.closed
            else "The fitted surface model did not meet the automatic "
            "high-confidence tolerance; inspect it before manufacturing."
        )
        warnings.append(message)

    surface = SurfaceBRepReport(
        recognized_surface_count=len(result.graph.patches),
        surface_counts=result.surface_counts,
        adjacency_count=len(result.graph.adjacency),
        brep_face_count=result.face_count,
        solid_count=result.solid_count,
        free_edge_count=result.free_edge_count,
        sewing_tolerance_mm=result.sewing_tolerance,
        closed=result.closed,
        point_fitted_face_count=result.point_fitted_face_count,
        topology_vertex_count=result.topology_vertex_count,
        topology_edge_count=result.topology_edge_count,
        faceted_fallback=result.faceted_fallback,
        faceted_patch_count=result.faceted_patch_count,
        faceted_face_count=result.faceted_face_count,
        source_mesh_fallback=result.source_mesh_fallback,
        fallback_geometry_verified=result.faceted_fallback and geometry_verified,
    )
    report = ReconstructionReport(
        id=run_id,
        status="complete" if passed else "best_effort",
        engine="surface_brep",
        mesh=data.report,
        plan=None,
        surface=surface,
        score=score,
        warnings=warnings,
        elapsed_seconds=time.perf_counter() - started,
    )
    atomic_write_text(stl_path.parent / "report.json", report.model_dump_json(indent=2))
    update(
        f"surface_reconstruction_complete surfaces={len(result.graph.patches)} "
        "preview=reconstruction.stl"
    )
    return report


def _reconstruct_faceted_only(
    run_id: str,
    stl_path: Path,
    original_name: str,
    input_units: str,
    reason: str,
    progress_callback: Callable[[str], None] | None,
) -> ReconstructionReport:
    started = time.perf_counter()

    def update(label: str) -> None:
        if progress_callback is not None:
            progress_callback(label)

    update("faceted_recovery_started")
    data = load_mesh(stl_path, original_name, input_units)
    recovery_data = data
    if data.report.watertight and len(data.mesh.faces) > 20_000:
        update("faceted_recovery_simplifying")
        try:
            source_samples = _local_samples(data.mesh)
            reduction_vertices = np.asarray(data.mesh.vertices)
            reduction_faces = np.asarray(data.mesh.faces, dtype=np.int32)
            budgets = (12_000, 24_000, 48_000, 60_000)
            staging_budget = 48_000
            if len(reduction_faces) > staging_budget * 4:
                # Collapse the millions of finest edges once. Each budget then
                # starts from the same intermediate, while all acceptance
                # checks still use the original full-resolution input.
                reduction_vertices, reduction_faces, _, _ = pcu.decimate_triangle_mesh(
                    reduction_vertices, reduction_faces, staging_budget,
                )
            for budget in budgets:
                if budget >= len(data.mesh.faces):
                    break
                if budget > staging_budget:
                    # Very thin parts can still lose more than 2% volume at
                    # 48,000 faces. Retry from the original mesh: a coarser
                    # intermediate cannot recover the discarded detail.
                    vertices, faces, _, _ = pcu.decimate_triangle_mesh(
                        np.asarray(data.mesh.vertices),
                        np.asarray(data.mesh.faces, dtype=np.int32), budget,
                    )
                elif budget < len(reduction_faces):
                    vertices, faces, _, _ = pcu.decimate_triangle_mesh(
                        reduction_vertices, reduction_faces, budget,
                    )
                else:
                    vertices, faces = reduction_vertices, reduction_faces
                mesh = trimesh.Trimesh(vertices, faces, process=True)
                if (
                    not mesh.is_watertight or not mesh.is_winding_consistent
                    or mesh.body_count != data.report.body_count
                    or abs(mesh.volume - data.mesh.volume) > abs(data.mesh.volume) * 0.02
                ):
                    continue
                deviation = max(
                    float(np.max(_point_mesh_distances(mesh, source_samples))),
                    float(np.max(_point_mesh_distances(data.mesh, _local_samples(mesh)))),
                )
                if deviation <= _acceptance_threshold(data.diagonal):
                    recovery_data = MeshData(mesh, data.report, data.source_path)
                    break
        except (RuntimeError, ValueError):
            pass
    simplified = recovery_data is not data
    with tempfile.TemporaryDirectory(dir=stl_path.parent, prefix="faceted-") as temporary:
        source_scale = data.report.unit_scale
        if simplified:
            recovery_data.source_path = Path(temporary) / "input-mm.stl"
            recovery_data.mesh.export(recovery_data.source_path)
            source_scale = 1.0
        result = build_faceted_brep(recovery_data, reason=reason)
        if simplified:
            result.warnings = [
                f"Built a simplified faceted STEP with {result.face_count:,} faces "
                f"from {data.report.triangle_count:,} source triangles because {reason}. "
                "Verification compares the STEP with the full-resolution input mesh."
            ]
        export_surface_brep(
            result, stl_path.parent, recovery_data.source_path,
            source_unit_scale=source_scale, verify_roundtrip=False,
        )
    score = score_exported_shape(data, stl_path.parent, require_solid=False)
    passed = _passes_surface_gate(
        result,
        score,
        _acceptance_threshold(data.diagonal),
    )
    surface = SurfaceBRepReport(
        recognized_surface_count=0,
        surface_counts=result.surface_counts,
        adjacency_count=0,
        brep_face_count=result.face_count,
        solid_count=result.solid_count,
        free_edge_count=result.free_edge_count,
        sewing_tolerance_mm=result.sewing_tolerance,
        closed=result.closed,
        topology_vertex_count=result.topology_vertex_count,
        topology_edge_count=result.topology_edge_count,
        faceted_fallback=True,
        faceted_patch_count=1,
        faceted_face_count=result.faceted_face_count,
        source_mesh_fallback=True,
        simplified_fallback=simplified,
        fallback_geometry_verified=bool(
            result.closed and passes_geometry_gate(score, _acceptance_threshold(data.diagonal))
        ),
    )
    report = ReconstructionReport(
        id=run_id,
        status="complete" if passed else "best_effort",
        engine="surface_brep",
        mesh=data.report,
        plan=None,
        surface=surface,
        score=score,
        warnings=[
            *mesh_warnings(data), *result.warnings,
            *verification_warnings(score, _acceptance_threshold(data.diagonal)),
        ],
        elapsed_seconds=time.perf_counter() - started,
    )
    atomic_write_text(stl_path.parent / "report.json", report.model_dump_json(indent=2))
    update(
        f"faceted_recovery_complete faces={result.faceted_face_count} "
        "preview=reconstruction.stl"
    )
    return report


def _can_fork_worker() -> bool:
    """Fork only where it is safe: Linux, a single OS thread, not disabled.

    The API's geometry worker calls this before any native work, while it is
    still single-threaded. Any process with other threads (native or Python)
    keeps the original fresh-interpreter worker.
    """

    if not (
        sys.platform.startswith("linux")
        and hasattr(os, "fork")
        and os.environ.get("STL_TO_STEP_FORK_WORKER", "1") != "0"
        and threading.active_count() == 1
    ):
        return False
    try:
        if len(os.listdir("/proc/self/task")) != 1:
            return False
    except OSError:
        return False
    return _step_writer_is_pristine()


def _step_writer_is_pristine() -> bool:
    """Whether this process has not written a STEP file yet.

    OCCT names each written STEP product "Open CASCADE STEP translator <version>
    <n>", where n counts STEP writes in the process. A fresh worker starts at
    one; a forked worker continues its parent's count. Probe the count in a
    throwaway fork so that the real worker only forks when its STEP files
    would be byte-identical to a fresh interpreter's.
    """

    pid = os.fork()
    if pid == 0:  # pragma: no cover - exercised in the forked probe
        code = 1
        try:
            os.dup2(os.open(os.devnull, os.O_WRONLY), 1)
            os.dup2(1, 2)
            import cadquery as cq

            with tempfile.TemporaryDirectory(prefix="step-probe-") as directory:
                path = Path(directory) / "probe.step"
                cq.Workplane("XY").box(1, 1, 1).val().exportStep(str(path))
                if re.search(rb"PRODUCT\('Open CASCADE STEP translator \S+ 1'", path.read_bytes()):
                    code = 0
        except BaseException:
            pass
        os._exit(code)
    _, status = os.waitpid(pid, 0)
    return os.waitstatus_to_exitcode(status) == 0


def _read_capture(stream) -> str:
    stream.flush()
    stream.seek(0)
    return stream.read().decode("utf-8", errors="replace")


def _run_forked_worker(command: list[str], *, cwd: Path, timeout: float) -> SimpleNamespace:
    """Run ``python -m app.surface_worker ARGS`` in a forked copy of this process.

    The child is a separate process, so a native crash or deadline still only
    terminates the worker. Forking skips the 2-3 second re-import of OCP,
    VTK, trimesh and SciPy that a fresh interpreter needs. The worker module and
    arguments are identical to the spawned command; only the startup differs.
    """

    module_index = command.index("-m")
    arguments = command[module_index + 2:]
    with tempfile.TemporaryFile() as stdout, tempfile.TemporaryFile() as stderr:
        sys.stdout.flush()
        sys.stderr.flush()
        pid = os.fork()
        if pid == 0:  # pragma: no cover - exercised in the forked child
            code = 1
            try:
                os.dup2(stdout.fileno(), 1)
                os.dup2(stderr.fileno(), 2)
                # Write where a fresh interpreter would, even if this process
                # had replaced ``sys.stdout`` or ``sys.stderr``.
                sys.stdout = open(1, "w", encoding="utf-8", closefd=False)  # noqa: SIM115
                sys.stderr = open(  # noqa: SIM115
                    2, "w", encoding="utf-8", errors="backslashreplace", closefd=False,
                )
                os.chdir(cwd)
                from .surface_worker import main as worker_main

                worker_main(arguments)
                code = 0
            except SystemExit as exc:
                code = exc.code if isinstance(exc.code, int) else (0 if exc.code is None else 1)
            except BaseException:
                traceback.print_exc()
            finally:
                try:
                    sys.stdout.flush()
                    sys.stderr.flush()
                finally:
                    os._exit(code)
        deadline = time.monotonic() + timeout
        delay = 0.001
        while True:
            waited, status = os.waitpid(pid, os.WNOHANG)
            if waited:
                break
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                try:
                    os.kill(pid, 9)
                except ProcessLookupError:
                    pass
                os.waitpid(pid, 0)
                raise subprocess.TimeoutExpired(
                    command, timeout, output=_read_capture(stdout), stderr=_read_capture(stderr),
                )
            time.sleep(min(delay, remaining))
            delay = min(delay * 2, 0.05)
        return SimpleNamespace(
            returncode=os.waitstatus_to_exitcode(status),
            stdout=_read_capture(stdout),
            stderr=_read_capture(stderr),
        )


def _run_worker(command: list[str], **options) -> object:
    """Launch the isolated analytic worker; same contract as ``subprocess.run``."""

    if _can_fork_worker():
        return _run_forked_worker(command, cwd=options["cwd"], timeout=options["timeout"])
    return subprocess.run(command, **options)


def reconstruct_surfaces(
    run_id: str,
    stl_path: Path,
    original_name: str,
    input_units: str = "mm",
    progress_callback: Callable[[str], None] | None = None,
    *,
    isolate: bool = True,
) -> ReconstructionReport:
    """Run native surface fitting in isolation and recover with exact facets.

    OpenCascade fitting routines can terminate the Python process for a small
    class of malformed parameterizations. A child process contains that native
    failure. The parent accepts its verified report or constructs the manifold
    source-topology carrier when the child crashes or exceeds its time budget.
    """

    started = time.perf_counter()
    if not isolate:
        return _reconstruct_surfaces_direct(
            run_id,
            stl_path,
            original_name,
            input_units,
            progress_callback,
        )
    if progress_callback is not None:
        progress_callback("surface_isolated_worker_start")
    worker_progress_path = stl_path.parent / "surface-worker-progress.log"
    worker_progress_path.unlink(missing_ok=True)
    command = [
        sys.executable,
        "-m",
        "app.surface_worker",
        "--run-id",
        run_id,
        "--stl-path",
        str(stl_path.resolve()),
        "--original-name",
        original_name,
        "--input-units",
        input_units,
        "--progress-path",
        str(worker_progress_path.resolve()),
    ]
    creation_flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
    try:
        completed = _run_worker(
            command,
            cwd=Path(__file__).resolve().parents[1],
            capture_output=True,
            text=True,
            timeout=CONVERSION_TIMEOUT_SECONDS,
            creationflags=creation_flags,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        completed = None
        worker_stdout, worker_stderr = exc.stdout, exc.stderr
        reason = (
            "the isolated analytic worker exceeded "
            f"{CONVERSION_TIMEOUT_SECONDS} seconds"
        )
    else:
        worker_stdout = getattr(completed, "stdout", "")
        worker_stderr = getattr(completed, "stderr", "")
        reason = (
            "the isolated analytic worker terminated unexpectedly "
            f"(exit code {completed.returncode})"
        )
    for name, output in (
        ("surface-worker.stdout.log", worker_stdout),
        ("surface-worker.stderr.log", worker_stderr),
    ):
        if isinstance(output, bytes):
            output = output.decode("utf-8", errors="replace")
        (stl_path.parent / name).write_text(output or "", encoding="utf-8")
    report_path = stl_path.parent / "report.json"
    if completed is not None and completed.returncode == 0 and report_path.is_file():
        try:
            report = ReconstructionReport.model_validate_json(
                report_path.read_text(encoding="utf-8")
            )
            if _report_has_valid_solid(report) or not report.mesh.watertight:
                report.elapsed_seconds = time.perf_counter() - started
                atomic_write_text(report_path, report.model_dump_json(indent=2))
                if progress_callback is not None:
                    progress_callback(
                        "surface_isolated_worker_done preview=reconstruction.stl"
                    )
                return report
            _preserve_analytic_diagnostic(stl_path.parent)
            reason = (
                "the isolated analytic reconstruction did not pass the strict "
                "solid, error, and STEP round-trip gate; its diagnostic artifacts "
                "were preserved separately"
            )
            if progress_callback is not None:
                progress_callback(
                    "surface_isolated_worker_invalid recovering=faceted"
                )
        except Exception:
            reason = "the isolated analytic worker returned an unreadable report"
    if progress_callback is not None:
        progress_callback("surface_isolated_worker_recovering")
    _preserve_analytic_diagnostic(stl_path.parent)
    report = _reconstruct_faceted_only(
        run_id,
        stl_path,
        original_name,
        input_units,
        reason,
        progress_callback,
    )
    report.elapsed_seconds = time.perf_counter() - started
    atomic_write_text(report_path, report.model_dump_json(indent=2))
    return report
