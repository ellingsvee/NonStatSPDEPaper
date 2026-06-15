from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path
from time import perf_counter

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("TF_GPU_ALLOCATOR", "cuda_malloc_async")

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt

from examples.benchmarks._runtime_utils import OUT_DIR, init_csv, upsert_csv_rows
from examples.benchmarks.benchmark_rspde_comparison import (
    _make_template_params,
    _params_from_theta,
)
from examples.setup import gen_mesh, gen_observations
from fracnonstatspde.inference import log_likelihood
from fracnonstatspde.matrices import (
    compute_spde_operators,
    load_rational_coeffs,
    make_fem_base,
)


DEFAULT_CSV = OUT_DIR / "benchmark_finite_difference_accuracy.csv"
DEFAULT_OUTPUT = OUT_DIR / "benchmark_finite_difference_accuracy.pdf"

CSV_FIELDS = [
    "mesh_n",
    "n_vertices",
    "n_obs",
    "n_params",
    "rational_order",
    "epsilon",
    "abs_l2_error",
    "rel_l2_error",
    "max_abs_error",
    "cosine_similarity",
    "exact_grad_norm",
    "fd_grad_norm",
    "fd_eval_count",
    "exact_grad_ms",
    "fd_grad_ms",
]


def _central_difference(eval_fn, theta: jax.Array, eps: float) -> jax.Array:
    vals = []
    for i in range(theta.size):
        step = jnp.zeros_like(theta).at[i].set(eps)
        vals.append((eval_fn(theta + step) - eval_fn(theta - step)) / (2.0 * eps))
    return jnp.asarray(vals)


def _row(
    *,
    mesh_n: int,
    n_obs: int,
    n_params: int,
    m: int,
    eps: float,
    exact_grad,
    fd_grad,
    exact_grad_ms: float,
    fd_grad_ms: float,
) -> dict:
    diff = fd_grad - exact_grad
    abs_l2 = float(jnp.linalg.norm(diff))
    exact_norm = float(jnp.linalg.norm(exact_grad))
    fd_norm = float(jnp.linalg.norm(fd_grad))
    denom = exact_norm * fd_norm
    cosine = float(jnp.dot(fd_grad, exact_grad) / denom) if denom > 0 else float("nan")
    return {
        "mesh_n": mesh_n,
        "n_vertices": mesh_n * mesh_n,
        "n_obs": n_obs,
        "n_params": n_params,
        "rational_order": m,
        "epsilon": eps,
        "abs_l2_error": abs_l2,
        "rel_l2_error": abs_l2 / exact_norm if exact_norm > 0 else float("nan"),
        "max_abs_error": float(jnp.max(jnp.abs(diff))),
        "cosine_similarity": cosine,
        "exact_grad_norm": exact_norm,
        "fd_grad_norm": fd_norm,
        "fd_eval_count": 2 * n_params,
        "exact_grad_ms": exact_grad_ms,
        "fd_grad_ms": fd_grad_ms,
    }


def _append_csv(csv_path: Path, row: dict) -> None:
    with csv_path.open("a", newline="") as f:
        csv.DictWriter(f, fieldnames=CSV_FIELDS, extrasaction="ignore").writerow(row)


def _read_rows(csv_path: str | Path) -> list[dict]:
    with Path(csv_path).open(newline="") as f:
        return list(csv.DictReader(f))


def plot_from_csv(csv_path: str | Path, out_path: str | Path) -> None:
    rows = _read_rows(csv_path)
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    meshes = {int(row["n_vertices"]) for row in rows}
    by_label: dict[str, list[dict]] = {}
    for row in rows:
        label = f"eps={float(row['epsilon']):.0e}"
        if len(meshes) > 1:
            label = f"n={int(row['n_vertices'])}, {label}"
        by_label.setdefault(label, []).append(row)

    for label, label_rows in by_label.items():
        label_rows.sort(key=lambda r: int(r["n_params"]))
        xs = [int(r["n_params"]) for r in label_rows]
        ys = [float(r["rel_l2_error"]) for r in label_rows]
        ax.plot(xs, ys, marker="o", label=label)

    ax.set(xscale="log", yscale="log")
    ax.set_xlabel("Number of parameters")
    ax.set_ylabel("Relative error")
    ax.grid(True, which="both", alpha=0.3)
    # ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path)
    print(f"Saved plot to {out_path}")


def main(
    *,
    mesh_ns: list[int],
    n_params_values: list[int],
    eps_values: list[float],
    n_obs: int,
    m: int,
    nu: float,
    sigmae: float,
    csv_path: str | Path,
    out_path: str | Path,
    append: bool,
) -> None:
    csv_path = Path(csv_path)
    if not append:
        init_csv(csv_path, CSV_FIELDS)
    print(f"Writing CSV incrementally to {csv_path}")
    print(
        f"\n{'mesh_n':>6} {'n_params':>8} {'eps':>10} {'rel_l2':>12} "
        f"{'max_abs':>12} {'fd ms':>10}"
    )
    print("-" * 68)
    for mesh_n in mesh_ns:
        with jax.default_device(jax.devices("cpu")[0]):
            mesh = gen_mesh(mesh_n)
            fem = make_fem_base(mesh)
            p_data, _, _ = _make_template_params(
                mesh, max(n_params_values), m, nu, sigmae
            )
            rc = load_rational_coeffs(m=m)
            ops_data = compute_spde_operators(mesh, fem, p_data, rc)
            Y, A = gen_observations(
                mesh, p_data, ops_data, n_obs=n_obs, n_realizations=1
            )

            for n_params in n_params_values:
                template, _, _ = _make_template_params(mesh, n_params, m, nu, sigmae)
                theta0 = jnp.zeros(n_params, dtype=jnp.float64)

                def objective(theta):
                    params = _params_from_theta(template, theta)
                    return -log_likelihood(Y, A, params, mesh, fem, rc)

                eval_fn = jax.jit(objective)
                grad_fn = jax.jit(jax.grad(objective))
                grad = grad_fn(theta0)
                jax.block_until_ready(grad)

                t0 = perf_counter()
                exact_grad = grad_fn(theta0)
                jax.block_until_ready(exact_grad)
                exact_grad_ms = (perf_counter() - t0) * 1e3

                for eps in eps_values:
                    t0 = perf_counter()
                    fd_grad = _central_difference(eval_fn, theta0, eps)
                    jax.block_until_ready(fd_grad)
                    fd_grad_ms = (perf_counter() - t0) * 1e3
                    row = _row(
                        mesh_n=mesh_n,
                        n_obs=n_obs,
                        n_params=n_params,
                        m=m,
                        eps=eps,
                        exact_grad=exact_grad,
                        fd_grad=fd_grad,
                        exact_grad_ms=exact_grad_ms,
                        fd_grad_ms=fd_grad_ms,
                    )
                    row["n_vertices"] = mesh.n
                    if append:
                        upsert_csv_rows(
                            csv_path,
                            CSV_FIELDS,
                            [row],
                            [
                                "mesh_n",
                                "n_vertices",
                                "n_params",
                                "rational_order",
                                "epsilon",
                            ],
                        )
                    else:
                        _append_csv(csv_path, row)
                    print(
                        f"{mesh_n:>6} {n_params:>8} {eps:>10.1e} "
                        f"{row['rel_l2_error']:>12.3e} {row['max_abs_error']:>12.3e} "
                        f"{fd_grad_ms:>10.1f}"
                    )
    plot_from_csv(csv_path, out_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mesh-ns", type=int, nargs="+", default=[100])
    parser.add_argument("--params", type=int, nargs="+", default=[1, 10, 25, 50, 100])
    parser.add_argument("--eps", type=float, nargs="+", default=[1e-3, 1e-4, 1e-5])
    parser.add_argument("--n-obs", type=int, default=200)
    parser.add_argument("--m", type=int, default=1)
    parser.add_argument("--nu", type=float, default=0.5)
    parser.add_argument("--sigmae", type=float, default=0.15)
    parser.add_argument("--csv", type=str, default=str(DEFAULT_CSV))
    parser.add_argument("--out", type=str, default=str(DEFAULT_OUTPUT))
    parser.add_argument("--plot-only", action="store_true")
    parser.add_argument(
        "--append",
        action="store_true",
        help="Upsert measured rows into --csv instead of starting a fresh CSV.",
    )
    args = parser.parse_args()
    if args.plot_only:
        plot_from_csv(args.csv, args.out)
    else:
        main(
            mesh_ns=args.mesh_ns,
            n_params_values=args.params,
            eps_values=args.eps,
            n_obs=args.n_obs,
            m=args.m,
            nu=args.nu,
            sigmae=args.sigmae,
            csv_path=args.csv,
            out_path=args.out,
            append=args.append,
        )
