from __future__ import annotations
from typing import Literal

import csv
from pathlib import Path

from dataclasses import dataclass
from time import perf_counter

import jax
import matplotlib.pyplot as plt
import numpy as np

import sparsejax as sj

from examples.benchmarks._runtime_utils import CPU_COLOR, GPU_COLOR
from fracnonstatspde.inference import log_likelihood
from fracnonstatspde.matrices import make_fem_base

from examples.setup import gen_init_params, gen_mesh, gen_observations, gen_true_params

DEFAULT_OUTPUT = Path("examples/benchmarks/output/benchmark_runtime_scaling.pdf")
DEFAULT_CSV = Path("examples/benchmarks/output/benchmark_runtime_scaling.csv")
DEFAULT_OUTPUT.parent.mkdir(parents=True, exist_ok=True)

CSV_FIELDS = ["device_kind", "mode", "label", "n_vertices", "per_step_ms", "warmup_ms"]


@dataclass
class Config:
    device_kind: Literal["CPU", "GPU"]
    mode: Literal["Sparse", "Dense"]

    @property
    def label(self) -> str:
        return f"{self.mode} ({self.device_kind})"


@dataclass
class Result:
    config: Config
    n_vertices: int
    per_step_ms: float
    warmup_ms: float


def _move_to_device(tree, device):
    return jax.tree_util.tree_map(
        lambda x: jax.device_put(x, device) if hasattr(x, "shape") else x, tree
    )


def _build_step(Y, A, mesh, fem, rc, dense: bool):
    def loss(params):
        if dense:
            with sj.dense_mode():
                return -log_likelihood(Y, A, params, mesh, fem, rc)
        return -log_likelihood(Y, A, params, mesh, fem, rc)

    value_and_grad = jax.value_and_grad(loss)

    @jax.jit
    def step(params):
        return value_and_grad(params)

    return step


def _time_one(cfg: Config, device, mesh_n: int, n_iters: int) -> Result:
    with jax.default_device(device):
        mesh = gen_mesh(mesh_n)
        fem = make_fem_base(mesh)
        p_true, ops_true, rc = gen_true_params(mesh, fem)
        Y, A = gen_observations(mesh, p_true, ops_true, n_obs=200, n_realizations=1)
        p_init, _, _ = gen_init_params(mesh, fem, p_true)

        Y = jax.device_put(Y, device)
        A = _move_to_device(A, device)
        p_init = _move_to_device(p_init, device)

        step = _build_step(Y, A, mesh, fem, rc, dense=(cfg.mode.lower() == "dense"))

        t0 = perf_counter()
        v, g = step(p_init)
        jax.block_until_ready((v, g))
        warmup_ms = (perf_counter() - t0) * 1e3

        t0 = perf_counter()
        for _ in range(n_iters):
            v, g = step(p_init)
        jax.block_until_ready((v, g))
        per_step_ms = (perf_counter() - t0) * 1e3 / n_iters

    return Result(
        config=cfg,
        n_vertices=mesh.n,
        per_step_ms=per_step_ms,
        warmup_ms=warmup_ms,
    )


def _enumerate_configs():
    configs = []
    cpu = jax.devices("cpu")[0]
    for mode in ("Sparse", "Dense"):
        # for mode in ("Sparse",):
        configs.append((Config("CPU", mode), cpu))
    try:
        gpu = jax.devices("gpu")[0]
    except RuntimeError:
        gpu = None
    if gpu is not None:
        for mode in ("Sparse", "Dense"):
            # for mode in ("Sparse",):
            configs.append((Config("GPU", mode), gpu))
    return configs


def _row_from_result(r: Result) -> dict:
    return {
        "device_kind": r.config.device_kind,
        "mode": r.config.mode,
        "label": r.config.label,
        "n_vertices": r.n_vertices,
        "per_step_ms": r.per_step_ms,
        "warmup_ms": r.warmup_ms,
    }


def _init_csv(csv_path: str | Path) -> None:
    csv_path = Path(csv_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        writer.writeheader()


def _append_csv(result: Result, csv_path: str | Path) -> None:
    with open(csv_path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        writer.writerow(_row_from_result(result))


def _read_csv(csv_path: str | Path) -> list[dict]:
    rows: list[dict] = []
    with open(csv_path, newline="") as f:
        for row in csv.DictReader(f):
            rows.append(
                {
                    "device_kind": row["device_kind"],
                    "mode": row["mode"],
                    "label": row["label"],
                    "n_vertices": int(row["n_vertices"]),
                    "per_step_ms": float(row["per_step_ms"]),
                    "warmup_ms": float(row["warmup_ms"]),
                }
            )
    return rows


def _plot_rows(rows: list[dict], out_path: str | Path) -> None:
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    by_label: dict[str, list[dict]] = {}
    for r in rows:
        by_label.setdefault(r["label"], []).append(r)

    style = {
        "Sparse (CPU)": ("o", "-", CPU_COLOR),
        "Dense (CPU)": ("s", "--", CPU_COLOR),
        "Sparse (GPU)": ("o", "-", GPU_COLOR),
        "Dense (GPU)": ("s", "--", GPU_COLOR),
    }

    for label, rs in by_label.items():
        rs.sort(key=lambda r: r["n_vertices"])
        xs = [r["n_vertices"] for r in rs]
        ys = [r["per_step_ms"] / 1e3 for r in rs]
        marker, linestyle, color = style.get(label, ("o", "-", None))
        ax.plot(xs, ys, label=label, marker=marker, linestyle=linestyle, color=color)

    ax.set(xscale="log", yscale="log")
    ax.set_xlabel("Mesh vertices")
    ax.set_ylabel("Per-step runtime (s)")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path)
    print(f"\nSaved plot to {out_path}")


def plot_from_csv(csv_path: str | Path, out_path: str | Path) -> None:
    """Read a benchmark CSV written by this script and produce the plot."""
    rows = _read_csv(csv_path)
    _plot_rows(rows, out_path)


def main(
    mesh_ns: list[int],
    n_iters: int,
    out_path: str,
    csv_path: str | Path,
) -> None:
    np.random.seed(0)
    configs = _enumerate_configs()
    print("Configurations:")
    for cfg, dev in configs:
        print(f"  {cfg.label:<14} on {dev}")
    print(f"Mesh sizes: {mesh_ns}")
    print(f"Timing iters per size (after warm-up): {n_iters}")

    _init_csv(csv_path)
    print(f"Writing CSV incrementally to {csv_path}")
    any_results = False
    print(
        f"\n{'config':<14} {'n_vert':>7} {'per-step ms':>12} {'warmup ms':>10}  status"
    )
    print("-" * 60)
    for mesh_n in mesh_ns:
        for cfg, dev in configs:
            try:
                r = _time_one(cfg, dev, mesh_n, n_iters)
                _append_csv(r, csv_path)
                any_results = True
                print(
                    f"{cfg.label:<14} {r.n_vertices:>7} "
                    f"{r.per_step_ms:>12.2f} {r.warmup_ms:>10.0f}  ok"
                )
            except Exception as e:
                msg = type(e).__name__ + ": " + str(e).splitlines()[0][:50]
                print(
                    f"{cfg.label:<14} {mesh_n * mesh_n:>7} "
                    f"{'-':>12} {'-':>10}  skipped ({msg})"
                )

    if any_results:
        plot_from_csv(csv_path, out_path)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mesh-ns",
        type=int,
        nargs="+",
        default=[10, 25, 50, 100],
        help="Grid resolutions (number of vertices per side).",
    )
    parser.add_argument("--iters", type=int, default=1)
    parser.add_argument("--out", type=str, default=str(DEFAULT_OUTPUT))
    parser.add_argument("--csv", type=str, default=str(DEFAULT_CSV))
    parser.add_argument(
        "--plot-only",
        action="store_true",
        help="Skip benchmarking; just plot from --csv to --out.",
    )
    args = parser.parse_args()
    if args.plot_only:
        plot_from_csv(args.csv, args.out)
    else:
        main(
            mesh_ns=args.mesh_ns,
            n_iters=args.iters,
            out_path=args.out,
            csv_path=args.csv,
        )
