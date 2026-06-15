from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("TF_GPU_ALLOCATOR", "cuda_malloc_async")

import jax
import jax.numpy as jnp
import numpy as np
import sparsejax as sj
from sparsejax import SparseMatrix

from examples.benchmarks._runtime_utils import (
    OUT_DIR,
    append_csv,
    init_csv,
    time_jitted,
    upsert_csv_rows,
)
from examples.setup import TrueParamsSpec, gen_mesh, gen_true_params
from fracnonstatspde.matrices import make_fem_base


DEFAULT_CSV = OUT_DIR / "benchmark_sparse_ops.csv"

CSV_FIELDS = [
    "device_kind",
    "operation",
    "phase",
    "grad_target",
    "mesh_n",
    "n_vertices",
    "nnz",
    "runtime_ms",
    "warmup_ms",
    "n_iters",
]


@dataclass
class OpSpec:
    name: str
    value_fn: Callable
    grad_argnums: tuple[int, ...]
    grad_target: str


def _devices(devices_filter: set[str] | None = None) -> list[tuple[str, jax.Device]]:
    devices = [("CPU", jax.devices("cpu")[0])]
    try:
        devices.append(("GPU", jax.devices("gpu")[0]))
    except RuntimeError:
        pass
    return [
        (device_kind, device)
        for device_kind, device in devices
        if devices_filter is None or device_kind in devices_filter
    ]


def _make_specs(Q: SparseMatrix, b: jax.Array, w: jax.Array) -> list[OpSpec]:
    def matmul(data, rhs):
        Qd = SparseMatrix(data, indices=Q.indices, shape=Q.shape)
        return jnp.dot(w, Qd @ rhs)

    def solve(data, rhs):
        Qd = SparseMatrix(data, indices=Q.indices, shape=Q.shape)
        return jnp.dot(w, sj.cholesky_solve(Qd, rhs))

    def logdet(data):
        Qd = SparseMatrix(data, indices=Q.indices, shape=Q.shape)
        return sj.logdet(Qd)

    return [
        OpSpec("sparse_matmul", matmul, (0, 1), "matrix_data+rhs"),
        OpSpec("sparse_solve", solve, (0, 1), "matrix_data+rhs"),
        OpSpec("sparse_logdet", logdet, (0,), "matrix_data"),
    ]


def _put_args(device, args):
    return tuple(jax.device_put(a, device) if hasattr(a, "shape") else a for a in args)


def _time_spec(
    spec: OpSpec, args: tuple, n_iters: int, device
) -> tuple[float, float, float, float]:
    with jax.default_device(device):
        value_jit = jax.jit(lambda xs: spec.value_fn(*xs))
        grad_jit = jax.jit(
            lambda xs: jax.grad(spec.value_fn, argnums=spec.grad_argnums)(*xs)
        )
        eval_ms, eval_warmup_ms, _ = time_jitted(value_jit, args, n_iters)
        grad_ms, grad_warmup_ms, _ = time_jitted(grad_jit, args, n_iters)
    return eval_ms, eval_warmup_ms, grad_ms, grad_warmup_ms


def _row(
    *,
    device_kind: str,
    operation: str,
    phase: str,
    grad_target: str,
    mesh_n: int,
    n_vertices: int,
    nnz: int,
    runtime_ms: float,
    warmup_ms: float,
    n_iters: int,
) -> dict:
    return {
        "device_kind": device_kind,
        "operation": operation,
        "phase": phase,
        "grad_target": grad_target,
        "mesh_n": mesh_n,
        "n_vertices": n_vertices,
        "nnz": nnz,
        "runtime_ms": runtime_ms,
        "warmup_ms": warmup_ms,
        "n_iters": n_iters,
    }


def main(
    mesh_ns: list[int],
    n_iters: int,
    csv_path: str | Path,
    m: int,
    *,
    devices: set[str] | None = None,
    append: bool = False,
) -> None:
    np.random.seed(0)
    if not append:
        init_csv(csv_path, CSV_FIELDS)
    print(f"Writing CSV incrementally to {csv_path}")
    print(f"Rational approximation order: {m}")
    print(
        f"\n{'device':<6} {'operation':<15} {'phase':<8} {'n_vert':>7} "
        f"{'nnz':>8} {'runtime ms':>12} {'warmup ms':>10}  status"
    )
    print("-" * 84)

    for mesh_n in mesh_ns:
        mesh = gen_mesh(mesh_n)
        fem = make_fem_base(mesh)
        _, ops, _ = gen_true_params(mesh, fem, TrueParamsSpec(m=m))
        Q = ops.Q
        rng = np.random.default_rng(0)
        b = jnp.asarray(rng.standard_normal(Q.shape[0]), dtype=Q.data.dtype)
        w = jnp.asarray(rng.standard_normal(Q.shape[0]), dtype=Q.data.dtype)

        for device_kind, device in _devices(devices):
            try:
                Qd = SparseMatrix(
                    jax.device_put(Q.data, device), indices=Q.indices, shape=Q.shape
                )
                bd, wd = _put_args(device, (b, w))
                specs = _make_specs(Qd, bd, wd)
            except Exception as exc:
                msg = type(exc).__name__ + ": " + str(exc).splitlines()[0][:50]
                print(
                    f"{device_kind:<6} {'-':<15} {'-':<8} {mesh.n:>7} "
                    f"{Q.nnz:>8} {'-':>12} {'-':>10}  skipped ({msg})"
                )
                continue

            for spec in specs:
                try:
                    args = (Qd.data, bd) if spec.name != "sparse_logdet" else (Qd.data,)
                    eval_ms, eval_warmup_ms, grad_ms, grad_warmup_ms = _time_spec(
                        spec, args, n_iters, device
                    )
                    for phase, runtime_ms, warmup_ms in (
                        ("eval", eval_ms, eval_warmup_ms),
                        ("grad", grad_ms, grad_warmup_ms),
                    ):
                        row = _row(
                            device_kind=device_kind,
                            operation=spec.name,
                            phase=phase,
                            grad_target="" if phase == "eval" else spec.grad_target,
                            mesh_n=mesh_n,
                            n_vertices=mesh.n,
                            nnz=Q.nnz,
                            runtime_ms=runtime_ms,
                            warmup_ms=warmup_ms,
                            n_iters=n_iters,
                        )
                        if append:
                            upsert_csv_rows(
                                csv_path,
                                CSV_FIELDS,
                                [row],
                                [
                                    "device_kind",
                                    "operation",
                                    "phase",
                                    "mesh_n",
                                    "n_vertices",
                                ],
                            )
                        else:
                            append_csv(csv_path, CSV_FIELDS, row)
                        print(
                            f"{device_kind:<6} {spec.name:<15} {phase:<8} "
                            f"{mesh.n:>7} {Q.nnz:>8} {runtime_ms:>12.2f} "
                            f"{warmup_ms:>10.0f}  ok"
                        )
                except Exception as exc:
                    msg = type(exc).__name__ + ": " + str(exc).splitlines()[0][:50]
                    print(
                        f"{device_kind:<6} {spec.name:<15} {'-':<8} {mesh.n:>7} "
                        f"{Q.nnz:>8} {'-':>12} {'-':>10}  skipped ({msg})"
                    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--mesh-ns", type=int, nargs="+", default=[10, 25, 50, 100])
    parser.add_argument("--iters", type=int, default=1)
    parser.add_argument(
        "--m", type=int, default=1, help="Rational approximation order."
    )
    parser.add_argument("--csv", type=str, default=str(DEFAULT_CSV))
    parser.add_argument("--devices", nargs="+", choices=["CPU", "GPU"], default=None)
    parser.add_argument(
        "--append",
        action="store_true",
        help="Upsert measured rows into --csv instead of starting a fresh CSV.",
    )
    args = parser.parse_args()
    main(
        args.mesh_ns,
        args.iters,
        args.csv,
        args.m,
        devices=set(args.devices) if args.devices is not None else None,
        append=args.append,
    )
