from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import uuid
from pathlib import Path
from threading import Lock

from . import storage
from .schemas import PlanEditRequest, ReconstructionReport

CONVERSION_TIMEOUT_SECONDS = 3600
# The outer watchdog starts before the analytic worker. Allow time for
# startup and faceted recovery if analytic fitting uses its full budget.
SURFACE_RECOVERY_ALLOWANCE_SECONDS = 240

_ACTIVE_PROCESSES: dict[int, tuple[str | None, subprocess.Popen]] = {}
_ACTIVE_PROCESSES_LOCK = Lock()
_CANCELLED_JOBS: set[str] = set()
_SHUTDOWN = False
# One pre-imported geometry worker, kept only while the API server enables it.
# Interpreter start-up and the OCP/VTK/trimesh imports take 2-3 seconds, which
# dominated small conversions. Each standby serves exactly one job.
_STANDBY_LOCK = Lock()
_STANDBY: tuple[tuple[object, ...], subprocess.Popen] | None = None
_STANDBY_ENABLED = False


class JobCancelledError(RuntimeError):
    pass


def reset_job_system() -> None:
    global _SHUTDOWN
    with _ACTIVE_PROCESSES_LOCK:
        _SHUTDOWN = False
        _CANCELLED_JOBS.clear()


def allow_job(run_id: str) -> None:
    """Permit a newly admitted operation after its predecessor has drained."""

    with _ACTIVE_PROCESSES_LOCK:
        if _SHUTDOWN:
            raise JobCancelledError("The server is shutting down")
        _CANCELLED_JOBS.discard(run_id)


def _terminate_process(process: subprocess.Popen) -> None:
    if process.poll() is not None:
        return
    if sys.platform == "win32":
        flags = subprocess.CREATE_NO_WINDOW
        try:
            subprocess.run(
                ["taskkill", "/PID", str(process.pid), "/T", "/F"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                creationflags=flags,
                timeout=10,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired):
            pass
        if process.poll() is None:
            try:
                process.kill()
            except ProcessLookupError:
                pass
    else:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass


def _worker_environment() -> dict[str, str]:
    return {**os.environ, "STL_TO_STEP_RUNS_DIR": str(storage.RUNS)}


def _standby_key(environment: dict[str, str]) -> tuple[object, ...]:
    return (sys.executable, str(storage.ROOT), tuple(sorted(environment.items())))


def _discard_standby() -> None:
    global _STANDBY
    with _STANDBY_LOCK:
        standby, _STANDBY = _STANDBY, None
    if standby is not None:
        _terminate_process(standby[1])
        try:
            standby[1].wait(timeout=10)
        except subprocess.TimeoutExpired:
            pass


def enable_standby_worker(enabled: bool = True) -> None:
    """Keep one pre-imported worker ready for the next geometry job.

    Only the API server enables this. Set ``STL_TO_STEP_WARM_WORKER=0`` to
    start every job in a fresh interpreter instead.
    """

    global _STANDBY_ENABLED
    _STANDBY_ENABLED = bool(
        enabled
        # The stream handover is exercised on Linux and macOS; Windows keeps
        # starting each job in a fresh interpreter.
        and sys.platform != "win32"
        and os.environ.get("STL_TO_STEP_WARM_WORKER", "1") != "0"
    )
    if _STANDBY_ENABLED:
        _start_standby()
    else:
        _discard_standby()


def _start_standby() -> None:
    global _STANDBY
    if not _STANDBY_ENABLED:
        return
    environment = _worker_environment()
    key = _standby_key(environment)
    with _STANDBY_LOCK:
        if _STANDBY is not None:
            if _STANDBY[0] == key and _STANDBY[1].poll() is None:
                return
        stale, _STANDBY = _STANDBY, None
    if stale is not None:
        _terminate_process(stale[1])
    with _ACTIVE_PROCESSES_LOCK:
        if _SHUTDOWN:
            return
    flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
    try:
        process = subprocess.Popen(
            [sys.executable, "-m", "app.job_worker", "--standby"],
            cwd=storage.ROOT,
            env=environment,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=flags,
            start_new_session=sys.platform != "win32",
        )
    except OSError:
        return
    with _ACTIVE_PROCESSES_LOCK, _STANDBY_LOCK:
        # Shutdown may have swept the standby slot while this one started.
        if _STANDBY is None and _STANDBY_ENABLED and not _SHUTDOWN:
            _STANDBY = (key, process)
            return
    _terminate_process(process)


def _claim_standby(environment: dict[str, str]) -> subprocess.Popen | None:
    global _STANDBY
    if not _STANDBY_ENABLED:
        return None
    with _STANDBY_LOCK:
        standby, _STANDBY = _STANDBY, None
    if standby is None:
        return None
    key, process = standby
    if key != _standby_key(environment) or process.poll() is not None:
        _terminate_process(process)
        return None
    return process


def _hand_off(
    process: subprocess.Popen, command: list[str], stdout_path: Path, stderr_path: Path,
) -> bool:
    """Give a standby worker the same arguments a fresh worker would receive."""

    message = json.dumps({
        "argv": command[3:],
        "stdout": str(stdout_path.resolve()),
        "stderr": str(stderr_path.resolve()),
    })
    try:
        process.stdin.write((message + "\n").encode("utf-8"))
        process.stdin.close()
    except (OSError, ValueError):
        _terminate_process(process)
        return False
    return True


def terminate_job_processes(run_id: str | None = None) -> None:
    """Terminate active workers and prevent late registration after cancellation."""

    global _SHUTDOWN
    if run_id is None:
        with _ACTIVE_PROCESSES_LOCK:
            _SHUTDOWN = True
        _discard_standby()
    with _ACTIVE_PROCESSES_LOCK:
        if run_id is None:
            _SHUTDOWN = True
        else:
            _CANCELLED_JOBS.add(run_id)
        processes = [
            process
            for owner, process in _ACTIVE_PROCESSES.values()
            if run_id is None or owner == run_id
        ]
    for process in processes:
        _terminate_process(process)


def run_bounded_process(
    command: list[str],
    *,
    cwd: Path,
    timeout: float,
    stdout_path: Path,
    stderr_path: Path,
    env: dict[str, str] | None = None,
    job_id: str | None = None,
    standby: subprocess.Popen | None = None,
) -> int:
    """Supervise native work and terminate its descendants when the deadline expires.

    ``standby`` is an already started ``app.job_worker --standby`` process. It
    receives ``command``'s worker arguments instead of a new interpreter
    being launched; supervision, logs, deadline and cancellation are the same.
    """

    flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
    with stdout_path.open("w", encoding="utf-8") as stdout, stderr_path.open(
        "w", encoding="utf-8"
    ) as stderr:
        if standby is not None and _hand_off(standby, command, stdout_path, stderr_path):
            process = standby
        else:
            process = subprocess.Popen(
                command,
                cwd=cwd,
                env=env,
                stdout=stdout,
                stderr=stderr,
                creationflags=flags,
                start_new_session=sys.platform != "win32",
            )
        with _ACTIVE_PROCESSES_LOCK:
            _ACTIVE_PROCESSES[process.pid] = (job_id, process)
            cancelled = job_id is not None and (
                _SHUTDOWN or job_id in _CANCELLED_JOBS
            )
        try:
            try:
                if cancelled:
                    raise JobCancelledError(job_id or "Job cancelled during shutdown")
                return process.wait(timeout=timeout)
            except BaseException:
                _terminate_process(process)
                process.wait()
                raise
        finally:
            with _ACTIVE_PROCESSES_LOCK:
                _ACTIVE_PROCESSES.pop(process.pid, None)


def _run_job(directory: Path, request: dict[str, object]) -> ReconstructionReport:
    request_path = directory / f".geometry-job-{uuid.uuid4().hex}.json"
    error_path = request_path.with_suffix(".error.json")
    request_path.write_text(json.dumps(request), encoding="utf-8")
    environment = _worker_environment()
    timeout = CONVERSION_TIMEOUT_SECONDS
    if request.get("engine") == "surface_brep":
        timeout += SURFACE_RECOVERY_ALLOWANCE_SECONDS
    standby = _claim_standby(environment)
    options = {"standby": standby} if standby is not None else {}
    try:
        returncode = run_bounded_process(
            [sys.executable, "-m", "app.job_worker", str(request_path.resolve())],
            cwd=storage.ROOT,
            timeout=timeout,
            stdout_path=directory / "geometry-worker.stdout.log",
            stderr_path=directory / "geometry-worker.stderr.log",
            env=environment,
            job_id=str(request["run_id"]) if "run_id" in request else None,
            **options,
        )
        if returncode:
            if error_path.is_file():
                error = json.loads(error_path.read_text(encoding="utf-8"))
                if error["type"] == "RevisionConflictError":
                    from .editor import RevisionConflictError

                    raise RevisionConflictError(error["message"])
                if error["type"] == "FileNotFoundError":
                    raise FileNotFoundError(error["message"])
                raise ValueError(error["message"])
            raise RuntimeError(f"Geometry worker terminated with exit code {returncode}")
        return ReconstructionReport.model_validate_json(
            (directory / "report.json").read_text(encoding="utf-8")
        )
    except subprocess.TimeoutExpired as exc:
        raise TimeoutError(
            f"Geometry work exceeded the {timeout}-second total deadline"
        ) from exc
    finally:
        request_path.unlink(missing_ok=True)
        error_path.unlink(missing_ok=True)
        _start_standby()


def reconstruct_in_worker(
    run_id: str,
    stl_path: Path,
    original_name: str,
    input_units: str = "mm",
    progress_callback=None,
    *,
    engine: str,
) -> ReconstructionReport:
    report = _run_job(
        stl_path.parent,
        {
            "mode": "reconstruct",
            "engine": engine,
            "run_id": run_id,
            "stl_path": str(stl_path.resolve()),
            "original_name": original_name,
            "input_units": input_units,
        },
    )
    if progress_callback:
        progress_callback("geometry_worker_done")
    return report


def edit_in_worker(run_id: str, request: PlanEditRequest) -> ReconstructionReport:
    directory = storage.run_dir(run_id, create=False)
    if not (directory / "report.json").is_file():
        raise FileNotFoundError(run_id)
    return _run_job(
        directory,
        {"mode": "edit", "run_id": run_id, "edit": request.model_dump(mode="json")},
    )
