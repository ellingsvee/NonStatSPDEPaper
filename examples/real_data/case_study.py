"""Local serial entry point for the real-data case study.

For cluster (parallel) execution, use ``examples.real_data.cluster`` instead.
This script runs every task one after the other in a single process; it is
useful for smoke tests and debugging.
"""

from __future__ import annotations

import argparse

from examples.real_data.cluster import (
    analyze,
    run_full_task,
    run_cv_task,
    task_grid,
)
from examples.real_data.specs import load_spec, with_quick_overrides


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", default="precip", help="Spec name or JSON path.")
    parser.add_argument(
        "--quick", action="store_true", help="Use the smoke-test overrides."
    )
    parser.add_argument("--model", action="append", help="Restrict to model name(s).")
    parser.add_argument(
        "--realization",
        action="append",
        type=int,
        help="Restrict CV to one or more realizations.",
    )
    parser.add_argument("--skip-full", action="store_true")
    parser.add_argument("--skip-cv", action="store_true")
    parser.add_argument("--skip-analyze", action="store_true")
    parser.add_argument(
        "--params-only",
        action="store_true",
        help="Run only the full-data fits and save parameter "
        "estimates. Skips CV (which does predictions) and "
        "analyze. Use this when memory is tight or you "
        "only need the fitted parameters.",
    )
    parser.add_argument(
        "--cv-only",
        action="store_true",
        help="Run only the CV tasks. Skips the full-data fits and the analyze step.",
    )
    parser.add_argument(
        "--overwrite", action="store_true", help="Refit even if a saved fit exists."
    )
    args = parser.parse_args()

    spec = load_spec(args.spec)
    if args.quick:
        spec = with_quick_overrides(spec)

    if args.params_only and args.cv_only:
        parser.error("--params-only and --cv-only are mutually exclusive.")
    if args.params_only:
        args.skip_cv = True
        args.skip_analyze = True
    if args.cv_only:
        args.skip_full = True
        args.skip_analyze = True

    keep = set(args.model or [])
    realization_filter = set(args.realization or [])

    if not args.skip_full:
        for t in task_grid(spec, "full"):
            if keep and t["model"] not in keep:
                continue
            run_full_task(spec, t["model"], overwrite=args.overwrite)

    if not args.skip_cv:
        for t in task_grid(spec, "cv"):
            if keep and t["model"] not in keep:
                continue
            if realization_filter and t["realization"] not in realization_filter:
                continue
            run_cv_task(
                spec, t["model"], int(t["realization"]), overwrite=args.overwrite
            )

    if not args.skip_analyze:
        analyze(spec)
        print(f"Wrote case-study outputs under {spec.analysis_dir} and {spec.cv_dir}")


if __name__ == "__main__":
    main()
