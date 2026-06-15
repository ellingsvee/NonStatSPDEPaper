from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("TF_GPU_ALLOCATOR", "cuda_malloc_async")

import jax
import numpy as np
import sparsejax as sj

from examples.benchmarks._runtime_utils import (
    OUT_DIR,
    RuntimeConfig,
    append_csv,
    enumerate_configs,
    init_csv,
    move_to_device,
    plot_runtime_rows,
    read_csv_rows,
    time_jitted,
    upsert_csv_rows,
)
from examples.setup import (
    TrueParamsSpec,
    gen_init_params,
    gen_mesh,
    gen_observations,
    gen_true_params,
)
from fracnonstatspde.inference import log_likelihood
from fracnonstatspde.matrices import make_fem_base


DEFAULT_CSV = OUT_DIR / "benchmark_loglik_grad_scaling.csv"
DEFAULT_EVAL_OUTPUT = OUT_DIR / "benchmark_loglik_eval_scaling.pdf"
DEFAULT_GRAD_OUTPUT = OUT_DIR / "benchmark_grad_eval_scaling.pdf"

CSV_FIELDS = [
    "device_kind",
    "mode",
    "label",
    "phase",
    "n_vertices",
    "runtime_ms",
    "warmup_ms",
]


@dataclass
class Result:
    config: RuntimeConfig
    phase: str
    n_vertices: int
    runtime_ms: float
    warmup_ms: float


def _build_functions(Y, A, mesh, fem, rc, dense: bool):
    def objective(params):
        if dense:
            with sj.dense_mode():
                return -log_likelihood(Y, A, params, mesh, fem, rc)
        return -log_likelihood(Y, A, params, mesh, fem, rc)

    eval_fn = jax.jit(objective)
    grad_fn = jax.jit(jax.grad(objective))
    return eval_fn, grad_fn


def _time_one(
    cfg: RuntimeConfig, device, mesh_n: int, n_iters: int, m: int
) -> tuple[Result, Result]:
    with jax.default_device(device):
        mesh = gen_mesh(mesh_n)
        fem = make_fem_base(mesh)
        p_true, ops_true, rc = gen_true_params(mesh, fem, TrueParamsSpec(m=m))
        Y, A = gen_observations(mesh, p_true, ops_true, n_obs=200, n_realizations=1)
        p_init, _, _ = gen_init_params(mesh, fem, p_true, m=m)

        Y = jax.device_put(Y, device)
        A = move_to_device(A, device)
        p_init = move_to_device(p_init, device)

        eval_fn, grad_fn = _build_functions(
            Y, A, mesh, fem, rc, dense=(cfg.mode == "Dense")
        )
        eval_ms, eval_warmup_ms, _ = time_jitted(eval_fn, p_init, n_iters)
        grad_ms, grad_warmup_ms, _ = time_jitted(grad_fn, p_init, n_iters)

    return (
        Result(cfg, "log_likelihood", mesh.n, eval_ms, eval_warmup_ms),
        Result(cfg, "gradient", mesh.n, grad_ms, grad_warmup_ms),
    )


def _row(result: Result) -> dict:
    return {
        "device_kind": result.config.device_kind,
        "mode": result.config.mode,
        "label": result.config.label,
        "phase": result.phase,
        "n_vertices": result.n_vertices,
        "runtime_ms": result.runtime_ms,
        "warmup_ms": result.warmup_ms,
    }


def plot_from_csv(
    csv_path: str | Path,
    eval_out: str | Path,
    grad_out: str | Path,
) -> None:
    rows = read_csv_rows(csv_path)
    eval_rows = [r for r in rows if r["phase"] == "log_likelihood"]
    grad_rows = [r for r in rows if r["phase"] == "gradient"]
    plot_runtime_rows(
        eval_rows,
        eval_out,
        y_field="runtime_ms",
        ylabel="Log-likelihood runtime (s)",
    )
    plot_runtime_rows(
        grad_rows,
        grad_out,
        y_field="runtime_ms",
        ylabel="Gradient runtime (s)",
    )


def main(
    mesh_ns: list[int],
    n_iters: int,
    csv_path: str | Path,
    eval_out: str | Path,
    grad_out: str | Path,
    m: int,
    *,
    devices: set[str] | None = None,
    modes: set[str] | None = None,
    append: bool = False,
) -> None:
    np.random.seed(0)
    configs = [
        (cfg, dev)
        for cfg, dev in enumerate_configs()
        if (devices is None or cfg.device_kind in devices)
        and (modes is None or cfg.mode in modes)
    ]
    print("Configurations:")
    for cfg, dev in configs:
        print(f"  {cfg.label:<14} on {dev}")
    print(f"Mesh sizes: {mesh_ns}")
    print(f"Rational approximation order: {m}")
    print(f"Timing iters per size after warm-up: {n_iters}")

    if not append:
        init_csv(csv_path, CSV_FIELDS)
    print(f"Writing CSV incrementally to {csv_path}")
    any_results = False
    print(
        f"\n{'config':<14} {'phase':<15} {'n_vert':>7} "
        f"{'runtime ms':>12} {'warmup ms':>10}  status"
    )
    print("-" * 76)
    for mesh_n in mesh_ns:
        for cfg, dev in configs:
            try:
                results = _time_one(cfg, dev, mesh_n, n_iters, m)
                for result in results:
                    row = _row(result)
                    if append:
                        upsert_csv_rows(
                            csv_path,
                            CSV_FIELDS,
                            [row],
                            ["device_kind", "mode", "phase", "n_vertices"],
                        )
                    else:
                        append_csv(csv_path, CSV_FIELDS, row)
                    print(
                        f"{cfg.label:<14} {result.phase:<15} {result.n_vertices:>7} "
                        f"{result.runtime_ms:>12.2f} {result.warmup_ms:>10.0f}  ok"
                    )
                any_results = True
            except Exception as exc:
                msg = type(exc).__name__ + ": " + str(exc).splitlines()[0][:50]
                print(
                    f"{cfg.label:<14} {'-':<15} {mesh_n * mesh_n:>7} "
                    f"{'-':>12} {'-':>10}  skipped ({msg})"
                )

    if any_results:
        plot_from_csv(csv_path, eval_out, grad_out)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mesh-ns",
        type=int,
        nargs="+",
        default=[10, 25, 50, 100],
        help="Grid resolutions, measured as vertices per side before triangulation.",
    )
    parser.add_argument("--iters", type=int, default=1)
    parser.add_argument(
        "--m", type=int, default=1, help="Rational approximation order."
    )
    parser.add_argument("--csv", type=str, default=str(DEFAULT_CSV))
    parser.add_argument("--eval-out", type=str, default=str(DEFAULT_EVAL_OUTPUT))
    parser.add_argument("--grad-out", type=str, default=str(DEFAULT_GRAD_OUTPUT))
    parser.add_argument("--devices", nargs="+", choices=["CPU", "GPU"], default=None)
    parser.add_argument("--modes", nargs="+", choices=["Sparse", "Dense"], default=None)
    parser.add_argument(
        "--append",
        action="store_true",
        help="Upsert measured rows into --csv instead of starting a fresh CSV.",
    )
    parser.add_argument(
        "--plot-only",
        action="store_true",
        help="Skip benchmarking; just plot from --csv.",
    )
    args = parser.parse_args()
    if args.plot_only:
        plot_from_csv(args.csv, args.eval_out, args.grad_out)
    else:
        main(
            args.mesh_ns,
            args.iters,
            args.csv,
            args.eval_out,
            args.grad_out,
            args.m,
            devices=set(args.devices) if args.devices is not None else None,
            modes=set(args.modes) if args.modes is not None else None,
            append=args.append,
        )
