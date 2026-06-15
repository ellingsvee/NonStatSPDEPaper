from __future__ import annotations

import csv
import os
import shutil
import subprocess
import tempfile
from dataclasses import replace
from pathlib import Path
from time import perf_counter

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("TF_GPU_ALLOCATOR", "cuda_malloc_async")

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
import scipy.sparse as sp
from scipy.io import mmwrite
from sparsejax import SparseMatrix

from examples.benchmarks._runtime_utils import (
    CPU_COLOR,
    GPU_COLOR,
    OUT_DIR,
    RSPDE_COLOR,
    append_csv,
    init_csv,
    upsert_csv_rows,
)
from examples.setup import gen_mesh, gen_observations
from fracnonstatspde.basis import Basis, make_basis
from fracnonstatspde.inference import log_likelihood
from fracnonstatspde.matrices import (
    compute_spde_operators,
    load_rational_coeffs,
    make_fem_base,
)
from fracnonstatspde.parameters import Bases, ModelConfig, Parameters, Penalties, Priors


DEFAULT_CSV = OUT_DIR / "benchmark_rspde_comparison.csv"
DEFAULT_OUTPUT = OUT_DIR / "benchmark_rspde_comparison.pdf"
R_SCRIPT = Path(__file__).with_name("rspde_iteration_benchmark.R")

CSV_FIELDS = [
    "framework",
    "device_kind",
    "n_params",
    "mesh_n",
    "n_vertices",
    "n_obs",
    "rational_order",
    "iteration_ms",
    "eval_ms",
    "grad_ms",
    "warmup_iteration_ms",
    "n_iters",
    "notes",
]


def _to_scipy(A: SparseMatrix) -> sp.coo_matrix:
    rows = np.asarray(A.indices[0])
    cols = np.asarray(A.indices[1])
    data = np.asarray(A.data)
    return sp.coo_matrix((data, (rows, cols)), shape=A.shape)


def _truncated_basis(mesh, n_coeffs: int) -> Basis:
    n_coeffs = int(n_coeffs)
    if n_coeffs < 1:
        raise ValueError("Each field needs at least one coefficient.")
    n_nonstat = n_coeffs - 1
    n_freqs = int(np.ceil(np.sqrt(n_nonstat + 1)) - 1)
    base = make_basis(mesh, max(n_freqs, 0))
    keep = slice(0, n_coeffs)
    return Basis(
        bbox=base.bbox,
        n_freqs=base.n_freqs,
        n_bases=n_nonstat,
        K=base.K[:n_nonstat],
        L=base.L[:n_nonstat],
        norm_const=base.norm_const[:n_nonstat],
        scaling_factor=base.scaling_factor,
        B_mat=base.B_mat[:, keep],
        Q_diag=base.Q_diag[:n_nonstat],
    )


def _design_matrix(basis: Basis) -> np.ndarray:
    B = np.asarray(basis.B_mat)
    if basis.n_bases == 0:
        return B
    out = B.copy()
    out[:, 1:] *= basis.scaling_factor
    return out


def _split_counts(n_params: int) -> tuple[int, int]:
    if n_params < 1:
        raise ValueError("n_params must be at least 1.")
    if n_params == 1:
        return 1, 0
    n_range = n_params // 2
    n_sigma = n_params - n_range
    return n_range, n_sigma


def _make_template_params(mesh, n_params: int, m: int, nu: float, sigmae: float):
    n_range, n_sigma = _split_counts(n_params)
    range_basis = _truncated_basis(mesh, n_range)
    sigma_basis = _truncated_basis(mesh, max(1, n_sigma))
    zero_basis = _truncated_basis(mesh, 1)
    bases = Bases(
        logkappa=range_basis,
        logsigma=sigma_basis,
        vx=zero_basis,
        vy=zero_basis,
    )
    cfg = ModelConfig(m=m, d=2, anisotropy=False, fractional_smoothness=True, m_beta=1)
    params = Parameters(
        bases=bases,
        config=cfg,
        lognu=jnp.asarray(np.log(nu), dtype=jnp.float64),
        logsigmae=jnp.asarray(np.log(sigmae), dtype=jnp.float64),
        theta_logkappa=jnp.zeros(n_range, dtype=jnp.float64),
        theta_logsigma=jnp.zeros(max(1, n_sigma), dtype=jnp.float64),
        theta_vx=jnp.zeros(1, dtype=jnp.float64),
        theta_vy=jnp.zeros(1, dtype=jnp.float64),
        penalties=Penalties(),
        priors=Priors(),
    )
    return params, range_basis, sigma_basis


def _params_from_theta(template: Parameters, theta: jax.Array) -> Parameters:
    n_range = min(template.theta_logkappa.size, theta.size)
    theta_range = theta[:n_range]
    theta_sigma = theta[n_range:]
    theta_logsigma = template.theta_logsigma
    if theta_sigma.size:
        theta_logsigma = theta_logsigma.at[: theta_sigma.size].set(theta_sigma)
    return replace(
        template,
        theta_logkappa=-theta_range,
        theta_logsigma=theta_logsigma,
    )


def _write_r_inputs(
    input_dir: Path,
    *,
    mesh,
    fem,
    A,
    Y,
    basis_by_params: dict[int, tuple[Basis, Basis]],
) -> None:
    input_dir.mkdir(parents=True, exist_ok=True)
    mmwrite(input_dir / "C.mtx", _to_scipy(fem.C))
    mmwrite(input_dir / "G.mtx", _to_scipy(fem.G_iso))
    mmwrite(input_dir / "A.mtx", _to_scipy(A))
    np.savetxt(input_dir / "Y.csv", np.asarray(Y), delimiter=",")
    np.savetxt(
        input_dir / "mesh_vertices.csv", np.asarray(mesh.vertices), delimiter=","
    )
    for n_params, (range_basis, sigma_basis) in basis_by_params.items():
        n_range, n_sigma = _split_counts(n_params)
        # rSPDE parameter designs multiply ``c(1, theta)`` internally, so the
        # exported matrices need one leading intercept column in addition to
        # the benchmarked trainable coefficients. Keep that intercept column
        # zero to compare exactly ``n_params`` free parameters.
        B_range = np.zeros((mesh.n, n_params + 1))
        B_sigma = np.zeros((mesh.n, n_params + 1))
        B_range[:, 1 : 1 + n_range] = _design_matrix(range_basis)[:, :n_range]
        if n_sigma:
            B_sigma[:, 1 + n_range : 1 + n_range + n_sigma] = _design_matrix(
                sigma_basis
            )[:, :n_sigma]
        np.savetxt(input_dir / f"B_range_{n_params}.csv", B_range, delimiter=",")
        np.savetxt(input_dir / f"B_sigma_{n_params}.csv", B_sigma, delimiter=",")


def _time_local_one(
    *,
    device_kind: str,
    device,
    mesh,
    A,
    Y,
    n_params: int,
    m: int,
    nu: float,
    sigmae: float,
    n_iters: int,
) -> tuple[dict, Basis, Basis]:
    with jax.default_device(device):
        # Build the JAX-bearing objects inside the device context. This keeps
        # sparsejax backend selection consistent with the requested device.
        fem = make_fem_base(mesh)
        template, range_basis, sigma_basis = _make_template_params(
            mesh, n_params, m, nu, sigmae
        )
        rc = load_rational_coeffs(m=m)
        Y = jax.device_put(Y, device)
        A = jax.tree_util.tree_map(
            lambda x: jax.device_put(x, device) if hasattr(x, "shape") else x, A
        )
        theta0 = jax.device_put(jnp.zeros(n_params, dtype=jnp.float64), device)

        def objective(theta):
            params = _params_from_theta(template, theta)
            return -log_likelihood(Y, A, params, mesh, fem, rc)

        eval_fn = jax.jit(objective)
        grad_fn = jax.jit(jax.grad(objective))

        t0 = perf_counter()
        val = eval_fn(theta0)
        grad = grad_fn(theta0)
        jax.block_until_ready((val, grad))
        warmup_iteration_ms = (perf_counter() - t0) * 1e3

        t0 = perf_counter()
        for _ in range(n_iters):
            val = eval_fn(theta0)
        jax.block_until_ready(val)
        eval_ms = (perf_counter() - t0) * 1e3 / n_iters

        t0 = perf_counter()
        for _ in range(n_iters):
            grad = grad_fn(theta0)
        jax.block_until_ready(grad)
        grad_ms = (perf_counter() - t0) * 1e3 / n_iters

    row = {
        "framework": "sparsejax",
        "device_kind": device_kind,
        "n_params": n_params,
        "mesh_n": "",
        "n_vertices": mesh.n,
        "n_obs": np.asarray(Y).shape[0],
        "rational_order": m,
        "iteration_ms": eval_ms + grad_ms,
        "eval_ms": eval_ms,
        "grad_ms": grad_ms,
        "warmup_iteration_ms": warmup_iteration_ms,
        "n_iters": n_iters,
        "notes": "JAX exact gradient; eval_ms + grad_ms.",
    }
    return row, range_basis, sigma_basis


def _append_r_rows(main_csv: Path, r_csv: Path, *, append: bool) -> None:
    with r_csv.open(newline="") as f:
        rows = list(csv.DictReader(f))
    if append:
        upsert_csv_rows(
            main_csv,
            CSV_FIELDS,
            rows,
            ["framework", "device_kind", "n_params", "n_vertices", "rational_order"],
        )
    else:
        for row in rows:
            append_csv(main_csv, CSV_FIELDS, row)


def _read_rows(csv_path: str | Path) -> list[dict]:
    rows = []
    with Path(csv_path).open(newline="") as f:
        for row in csv.DictReader(f):
            if not row:
                continue
            rows.append(row)
    return rows


def _framework_label(framework: str) -> str:
    return "sparsejax" if framework.lower() == "sparsejax" else framework


def plot_from_csv(csv_path: str | Path, out_path: str | Path) -> None:
    rows = _read_rows(csv_path)
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    base_style = {
        ("sparsejax", "CPU"): ("o", "-", CPU_COLOR),
        ("sparsejax", "GPU"): ("o", "-", GPU_COLOR),
        ("rspde", "CPU"): ("s", "-", RSPDE_COLOR),
    }
    n_vertices_seen = {int(row["n_vertices"]) for row in rows}
    multi_mesh = len(n_vertices_seen) > 1
    by_label: dict[str, list[dict]] = {}
    for row in rows:
        label = f"{_framework_label(row['framework'])} ({row['device_kind']})"
        if multi_mesh:
            label = f"{label}, n={int(row['n_vertices'])}"
        by_label.setdefault(label, []).append(row)

    for label, label_rows in by_label.items():
        label_rows.sort(key=lambda r: int(r["n_params"]))
        xs = [int(r["n_params"]) for r in label_rows]
        ys = [float(r["iteration_ms"]) / 1e3 for r in label_rows]
        first = label_rows[0]
        marker, linestyle, color = base_style.get(
            (first["framework"].lower(), first["device_kind"]), ("o", "-", None)
        )
        if multi_mesh and int(first["n_vertices"]) != min(n_vertices_seen):
            linestyle = ":"
        ax.plot(xs, ys, label=label, marker=marker, linestyle=linestyle, color=color)

    ax.set(xscale="log", yscale="log")
    ax.set_xlabel("Number of parameters")
    ax.set_ylabel("Per-step runtime (s)")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path)
    print(f"Saved plot to {out_path}")


def _run_rspde(
    *,
    input_dir: Path,
    output_csv: Path,
    n_params: list[int],
    m: int,
    nu: float,
    sigmae: float,
    n_iters: int,
) -> str:
    if shutil.which("Rscript") is None:
        return "Rscript not found; rSPDE rows were not produced."
    cmd = [
        "Rscript",
        str(R_SCRIPT),
        "--input-dir",
        str(input_dir),
        "--csv",
        str(output_csv),
        "--params",
        ",".join(str(p) for p in n_params),
        "--m",
        str(m),
        "--nu",
        str(nu),
        "--sigmae",
        str(sigmae),
        "--iters",
        str(n_iters),
    ]
    proc = subprocess.run(cmd, text=True, capture_output=True, check=False)
    if proc.returncode != 0:
        lines = (proc.stderr or proc.stdout).splitlines()
        detail = " ".join(line.strip() for line in lines[:6] if line.strip())
        return "Rscript failed: " + detail
    return "rSPDE rows appended."


def main(
    *,
    n_params: list[int],
    mesh_n: int,
    n_obs: int,
    m: int,
    nu: float,
    sigmae: float,
    n_iters: int,
    csv_path: str | Path,
    skip_r: bool,
    append: bool,
) -> None:
    csv_path = Path(csv_path)
    if not append:
        init_csv(csv_path, CSV_FIELDS)
    print(f"Writing CSV incrementally to {csv_path}")

    mesh = gen_mesh(mesh_n)
    fem = make_fem_base(mesh)
    p_data, _, _ = _make_template_params(mesh, max(n_params), m, nu, sigmae)
    ops_data = compute_spde_operators(mesh, fem, p_data, load_rational_coeffs(m=m))
    Y, A = gen_observations(mesh, p_data, ops_data, n_obs=n_obs, n_realizations=1)

    basis_by_params: dict[int, tuple[Basis, Basis]] = {}
    devices: list[tuple[str, jax.Device]] = [("CPU", jax.devices("cpu")[0])]
    try:
        devices.append(("GPU", jax.devices("gpu")[0]))
    except RuntimeError:
        pass
    print(
        f"\n{'framework':<10} {'device':<6} {'n_params':>8} {'n_vert':>7} "
        f"{'iter ms':>12} {'eval ms':>12} {'grad ms':>12}"
    )
    print("-" * 82)
    for p in n_params:
        for device_kind, device in devices:
            row, range_basis, sigma_basis = _time_local_one(
                device_kind=device_kind,
                device=device,
                mesh=mesh,
                A=A,
                Y=Y,
                n_params=p,
                m=m,
                nu=nu,
                sigmae=sigmae,
                n_iters=n_iters,
            )
            row["mesh_n"] = mesh_n
            if append:
                upsert_csv_rows(
                    csv_path,
                    CSV_FIELDS,
                    [row],
                    [
                        "framework",
                        "device_kind",
                        "n_params",
                        "n_vertices",
                        "rational_order",
                    ],
                )
            else:
                append_csv(csv_path, CSV_FIELDS, row)
            basis_by_params[p] = (range_basis, sigma_basis)
            print(
                f"{row['framework']:<10} {row['device_kind']:<6} {p:>8} {mesh.n:>7} "
                f"{float(row['iteration_ms']):>12.2f} {float(row['eval_ms']):>12.2f} "
                f"{float(row['grad_ms']):>12.2f}"
            )

    if skip_r:
        print("Skipping rSPDE by request.")
        return

    with tempfile.TemporaryDirectory(prefix="rspde_bench_") as tmp:
        tmpdir = Path(tmp)
        _write_r_inputs(
            tmpdir,
            mesh=mesh,
            fem=fem,
            A=A,
            Y=Y,
            basis_by_params=basis_by_params,
        )
        r_csv = tmpdir / "rspde_rows.csv"
        status = _run_rspde(
            input_dir=tmpdir,
            output_csv=r_csv,
            n_params=n_params,
            m=m,
            nu=nu,
            sigmae=sigmae,
            n_iters=n_iters,
        )
        if r_csv.exists():
            _append_r_rows(csv_path, r_csv, append=append)
            with r_csv.open(newline="") as f:
                for row in csv.DictReader(f):
                    print(
                        f"{row['framework']:<10} {row['device_kind']:<6} {int(row['n_params']):>8} "
                        f"{int(row['n_vertices']):>7} {float(row['iteration_ms']):>12.2f} "
                        f"{float(row['eval_ms']):>12.2f} {float(row['grad_ms']):>12.2f}"
                    )
        print(status)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--params", type=int, nargs="+", default=[1, 10, 25, 50, 100])
    parser.add_argument("--mesh-n", type=int, default=100)
    parser.add_argument("--n-obs", type=int, default=200)
    parser.add_argument(
        "--m", type=int, default=1, help="Rational approximation order."
    )
    parser.add_argument("--nu", type=float, default=0.5)
    parser.add_argument("--sigmae", type=float, default=0.15)
    parser.add_argument("--iters", type=int, default=1)
    parser.add_argument("--csv", type=str, default=str(DEFAULT_CSV))
    parser.add_argument("--out", type=str, default=str(DEFAULT_OUTPUT))
    parser.add_argument(
        "--plot-only",
        action="store_true",
        help="Skip benchmarking; just plot from --csv to --out.",
    )
    parser.add_argument(
        "--skip-r",
        action="store_true",
        help="Only run this package's JAX timings; do not call Rscript.",
    )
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
            n_params=args.params,
            mesh_n=args.mesh_n,
            n_obs=args.n_obs,
            m=args.m,
            nu=args.nu,
            sigmae=args.sigmae,
            n_iters=args.iters,
            csv_path=args.csv,
            skip_r=args.skip_r,
            append=args.append,
        )
        plot_from_csv(args.csv, args.out)
