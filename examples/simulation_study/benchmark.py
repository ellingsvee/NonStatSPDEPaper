"""Quick timing probe for an experiment.

For each ``(sweep_value, model)`` combination, run a short probe fit (a few
Adam iterations, no L-BFGS by default) and extrapolate to the experiment's
configured iteration counts and ``n_reps``.

The probe is intentionally simple: one fit per task, Adam only. L-BFGS is
skipped by default because each scipy L-BFGS iteration runs an internal line
search of up to 20 evaluations, which makes a small ``--lbfgs-iter`` probe
take an unpredictably long time. The estimator assumes one L-BFGS iteration
costs roughly the same as one Adam iteration — that is approximate, but it is
good enough to decide whether an experiment will finish in minutes, hours, or
days.

Caveats:
* ``per_iter`` is fit_seconds / probe_iters, so it includes any one-off
  JIT-compile cost. With small probe counts this overestimates the
  steady-state per-iteration cost; the extrapolation is therefore a loose
  upper bound.
* Each repetition uses different data, so JAX may recompile per rep. We
  conservatively assume it does, which lines up with empirically slow second
  calls.

Usage:
    uv run python -m examples.simulation_study.benchmark <experiment> \\
        [--adam-iter 5] [--lbfgs-iter 0] [--rep 0]
"""

from __future__ import annotations

import argparse
import time
from dataclasses import replace

from examples.simulation_study.experiments import get_experiment
from examples.simulation_study.param_specs import override_spec
from examples.simulation_study.runner import (
    ExperimentConfig,
    _safe_run_single,
)


def _format_seconds(s: float) -> str:
    if s < 60:
        return f"{s:6.1f}s"
    if s < 3600:
        return f"{s / 60:6.1f}m"
    return f"{s / 3600:6.2f}h"


def _check_no_iter_collision(exp: ExperimentConfig) -> None:
    forbidden = {
        "max_iter",
        "lbfgs_iter",
        "optimization.max_iter",
        "optimization.lbfgs_iter",
    }
    if exp.sweep_name in forbidden:
        raise SystemExit(
            f"Experiment {exp.name!r} sweeps over {exp.sweep_name!r}; cannot "
            "override iteration counts for benchmarking."
        )


def benchmark_experiment(
    exp: ExperimentConfig,
    adam_iter: int,
    lbfgs_iter: int,
    rep: int,
) -> None:
    _check_no_iter_collision(exp)

    base = exp.base_spec()
    full_adam = base.optimization.max_iter
    full_lbfgs = base.optimization.lbfgs_iter
    full_iters = full_adam + full_lbfgs
    probe_iters = adam_iter + lbfgs_iter
    if probe_iters <= 0:
        raise SystemExit("--adam-iter + --lbfgs-iter must be > 0")

    probed = override_spec(base, "max_iter", adam_iter)
    probed = override_spec(probed, "lbfgs_iter", lbfgs_iter)
    probed = replace(
        probed,
        optimization=replace(probed.optimization, log_every=max(1, probe_iters)),
    )
    exp.spec = probed

    print(
        f"[{exp.name}] benchmark: probe = {adam_iter} adam + {lbfgs_iter} lbfgs "
        f"({probe_iters} iters); full = {full_adam} + {full_lbfgs} "
        f"({full_iters} iters); n_reps = {exp.n_reps}; rep used = {rep}"
    )
    print()

    header = (
        f"{'sweep_value':>12}  {'model':<28}  "
        f"{'wall':>8}  {'fit':>8}  {'per_iter':>9}  "
        f"{'per_rep':>8}  {'task_total':>10}"
    )
    print(header)
    print("-" * len(header))

    grand_total = 0.0
    for sweep_idx, sv in enumerate(exp.sweep_values):
        for spec in exp.models:
            kwargs = dict(
                sweep_idx=sweep_idx,
                sweep_value=sv,
                rep=rep,
                spec=spec,
                exp=exp,
            )

            t0 = time.perf_counter()
            row = _safe_run_single(kwargs)
            wall = time.perf_counter() - t0

            err = row.get("error")
            if err:
                print(f"{str(sv):>12}  {spec.name:<28}  ERROR: {err}")
                continue

            fit_s = float(row["fit_seconds"])
            setup_eval = max(0.0, wall - fit_s)
            per_iter = fit_s / probe_iters
            per_rep = setup_eval + full_iters * per_iter
            task_total = exp.n_reps * per_rep
            grand_total += task_total

            print(
                f"{str(sv):>12}  {spec.name:<28}  "
                f"{_format_seconds(wall)}  {_format_seconds(fit_s)}  "
                f"{per_iter * 1000:7.0f}ms  "
                f"{_format_seconds(per_rep)}  {_format_seconds(task_total)}"
            )

    print("-" * len(header))
    print(f"Estimated total for {exp.name}: {_format_seconds(grand_total)}")
    print(
        "Notes: per_iter = fit_time / probe_iters (includes JIT compile, so "
        "this is a loose upper bound). L-BFGS iters are assumed to cost the "
        "same as Adam iters."
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment")
    parser.add_argument(
        "--adam-iter",
        type=int,
        default=5,
        help="Adam steps per probe fit (default: 5).",
    )
    parser.add_argument(
        "--lbfgs-iter",
        type=int,
        default=0,
        help=(
            "L-BFGS steps per probe fit (default: 0; each L-BFGS step does "
            "up to 20 line-search evals so this gets expensive fast)."
        ),
    )
    parser.add_argument(
        "--rep",
        type=int,
        default=0,
        help="Which repetition seed to use for the probe (default: 0).",
    )
    args = parser.parse_args()

    exp = get_experiment(args.experiment)
    benchmark_experiment(exp, args.adam_iter, args.lbfgs_iter, args.rep)


if __name__ == "__main__":
    main()
