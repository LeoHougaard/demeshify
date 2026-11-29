from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from .surface_brep import DenseFacetingAbort
from .surface_reconstruction import (
    DENSE_FACETING_EXIT_CODE,
    _reconstruct_surfaces_direct,
)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--stl-path", type=Path, required=True)
    parser.add_argument("--original-name", required=True)
    parser.add_argument("--input-units", default="mm")
    parser.add_argument("--progress-path", type=Path)
    arguments = parser.parse_args(argv)

    def update(label: str) -> None:
        if arguments.progress_path is None:
            return
        with arguments.progress_path.open("a", encoding="utf-8") as stream:
            stream.write(label.replace("\n", " ") + "\n")

    try:
        _reconstruct_surfaces_direct(
            arguments.run_id,
            arguments.stl_path,
            arguments.original_name,
            arguments.input_units,
            update,
        )
    except DenseFacetingAbort as exc:
        print(f"Stopped at the facet budget: {exc}", file=sys.stderr, flush=True)
        raise SystemExit(DENSE_FACETING_EXIT_CODE) from None


if __name__ == "__main__":
    main()
    # Every artifact is closed above. Skip native extension teardown, which
    # costs about half a second; an exception above still exits normally.
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
