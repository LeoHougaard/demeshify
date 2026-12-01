from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
import time
import traceback
from pathlib import Path


def _preload() -> None:
    """Import the geometry stack ahead of a job; failures resurface in ``main``."""

    try:
        from . import editor, reconstruction, schemas, storage, surface_reconstruction  # noqa: F401
    except Exception:
        pass


def standby() -> int:
    """Wait, fully imported, for one job from the API server, then run it.

    The server writes one JSON line naming the request and the job's log
    files. Start-up output is kept and copied to the job's stderr log.
    """

    startup_log = tempfile.TemporaryFile()
    os.dup2(startup_log.fileno(), 2)
    _preload()
    line = sys.stdin.readline()
    if not line.strip():
        return 0
    handoff = json.loads(line)
    sys.stdout.flush()
    sys.stderr.flush()
    with open(handoff["stdout"], "ab") as stdout, open(handoff["stderr"], "ab") as stderr:
        startup_log.seek(0)
        shutil.copyfileobj(startup_log, stderr)
        stderr.flush()
        os.dup2(stdout.fileno(), 1)
        os.dup2(stderr.fileno(), 2)
    startup_log.close()
    return main(handoff["argv"])


def main(argv: list[str] | None = None) -> int:
    started = time.perf_counter()
    arguments = sys.argv[1:] if argv is None else argv
    request_path = Path(arguments[0])
    try:
        from .editor import apply_plan_edit
        from .reconstruction import reconstruct
        from .schemas import PlanEditRequest
        from .storage import atomic_write_text
        from .surface_reconstruction import reconstruct_surfaces

        request = json.loads(request_path.read_text(encoding="utf-8"))

        def update(label: str) -> None:
            with (request_path.parent / "surface-worker-progress.log").open(
                "a", encoding="utf-8"
            ) as stream:
                stream.write(label.replace("\n", " ") + "\n")

        if request["mode"] == "edit":
            # apply_plan_edit publishes the complete revision transactionally.
            # Do not rewrite its report outside that rollback boundary.
            apply_plan_edit(
                request["run_id"], PlanEditRequest.model_validate(request["edit"])
            )
            return 0
        operation = (
            reconstruct_surfaces if request["engine"] == "surface_brep" else reconstruct
        )
        report = operation(
            request["run_id"], Path(request["stl_path"]), request["original_name"],
            request["input_units"], update,
        )
        report.elapsed_seconds = time.perf_counter() - started
        atomic_write_text(request_path.parent / "report.json", report.model_dump_json(indent=2))
        return 0
    except Exception as exc:
        request_path.with_suffix(".error.json").write_text(
            json.dumps({"type": type(exc).__name__, "message": str(exc)}), encoding="utf-8"
        )
        traceback.print_exc()
        return 1


def _exit_without_teardown(code: int) -> None:
    """Exit once every result file is closed, skipping native module teardown.

    Finalizing OCP, VTK and the other extension modules took about half a
    second per job and has no observable effect on the written artifacts.
    """

    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)


if __name__ == "__main__":
    _exit_without_teardown(standby() if sys.argv[1:] == ["--standby"] else main())
