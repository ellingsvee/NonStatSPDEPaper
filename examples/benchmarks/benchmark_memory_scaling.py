from __future__ import annotations

import argparse
import csv
import json
import math
import os
import resource
import subprocess
import sys
from pathlib import Path
from os import environ
from time import sleep

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("TF_GPU_ALLOCATOR", "cuda_malloc_async")

import jax
import matplotlib.pyplot as plt
import sparsejax as sj

from examples.benchmarks._runtime_utils import CPU_COLOR, GPU_COLOR, OUT_DIR, init_csv
from examples.benchmarks._runtime_utils import upsert_csv_rows
from examples.setup import (
    TrueParamsSpec,
    gen_init_params,
    gen_mesh,
    gen_observations,
    gen_true_params,
)
from fracnonstatspde.inference import log_likelihood
from fracnonstatspde.matrices import make_fem_base


DEFAULT_CSV = OUT_DIR / "benchmark_memory_scaling.csv"
DEFAULT_OUTPUT = OUT_DIR / "benchmark_memory_scaling.pdf"

CSV_FIELDS = [
    "device_kind",
    "mode",
    "label",
    "mesh_n",
    "n_vertices",
    "host_peak_mb",
    "device_peak_mb",
    "device_peak_reserved_mb",
    "status",
    "error",
]


def _move_to_device(tree, device):
    return jax.tree_util.tree_map(
        lambda x: jax.device_put(x, device) if hasattr(x, "shape") else x, tree
    )


def _build_step(Y, A, mesh, fem, rc, *, dense: bool):
    def loss(params):
        if dense:
            with sj.dense_mode():
                return -log_likelihood(Y, A, params, mesh, fem, rc)
        return -log_likelihood(Y, A, params, mesh, fem, rc)

    return jax.jit(jax.value_and_grad(loss))


def _memory_stats_mb(device) -> tuple[float, float]:
    try:
        stats = device.memory_stats()
    except Exception:
        return float("nan"), float("nan")
    if stats is None:
        return float("nan"), float("nan")
    peak = stats.get("peak_bytes_in_use")
    peak_reserved = stats.get("peak_bytes_reserved")
    peak_mb = float(peak) / 1024**2 if peak is not None else float("nan")
    reserved_mb = (
        float(peak_reserved) / 1024**2 if peak_reserved is not None else float("nan")
    )
    return peak_mb, reserved_mb


def _run_child(args: argparse.Namespace) -> int:
    device = jax.devices(args.device.lower())[0]
    with jax.default_device(device):
        mesh = gen_mesh(args.mesh_n)
        fem = make_fem_base(mesh)
        p_true, ops_true, rc = gen_true_params(mesh, fem, TrueParamsSpec(m=args.m))
        Y, A = gen_observations(
            mesh, p_true, ops_true, n_obs=args.n_obs, n_realizations=1
        )
        p_init, _, _ = gen_init_params(mesh, fem, p_true, m=args.m)

        Y = jax.device_put(Y, device)
        A = _move_to_device(A, device)
        p_init = _move_to_device(p_init, device)

        step = _build_step(Y, A, mesh, fem, rc, dense=(args.mode == "Dense"))
        value, grad = step(p_init)
        jax.block_until_ready((value, grad))
        device_peak_mb, device_peak_reserved_mb = _memory_stats_mb(device)

    host_peak_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    row = {
        "device_kind": args.device,
        "mode": args.mode,
        "label": f"{args.mode} ({args.device})",
        "mesh_n": args.mesh_n,
        "n_vertices": mesh.n,
        "host_peak_mb": host_peak_mb,
        "device_peak_mb": device_peak_mb,
        "device_peak_reserved_mb": device_peak_reserved_mb,
        "status": "ok",
        "error": "",
    }
    print(json.dumps(row), flush=True)
    return 0


def _configs(
    *,
    devices: set[str] | None = None,
    modes: set[str] | None = None,
) -> list[tuple[str, str]]:
    out = [("CPU", "Sparse"), ("CPU", "Dense")]
    try:
        jax.devices("gpu")[0]
    except RuntimeError:
        pass
    else:
        out.extend([("GPU", "Sparse"), ("GPU", "Dense")])
    return [
        (device, mode)
        for device, mode in out
        if (devices is None or device in devices) and (modes is None or mode in modes)
    ]


def _run_case(
    *,
    device: str,
    mode: str,
    mesh_n: int,
    n_obs: int,
    m: int,
) -> dict:
    cmd = [
        sys.executable,
        "-m",
        "examples.benchmarks.benchmark_memory_scaling",
        "--child",
        "--device",
        device,
        "--mode",
        mode,
        "--mesh-n",
        str(mesh_n),
        "--n-obs",
        str(n_obs),
        "--m",
        str(m),
    ]
    env = dict(environ)
    env.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    if device == "CPU":
        env["JAX_PLATFORMS"] = "cpu"
    proc, sampled_gpu_peak_mb = _run_subprocess(
        cmd, env=env, sample_gpu=device == "GPU"
    )
    if proc.returncode == 0:
        lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
        row = json.loads(lines[-1])
        if device == "GPU" and math.isfinite(sampled_gpu_peak_mb):
            device_peak_mb = _finite_float(row.get("device_peak_mb"))
            if not math.isfinite(device_peak_mb):
                row["device_peak_mb"] = sampled_gpu_peak_mb
        return row
    detail = (proc.stderr or proc.stdout).splitlines()
    return {
        "device_kind": device,
        "mode": mode,
        "label": f"{mode} ({device})",
        "mesh_n": mesh_n,
        "n_vertices": mesh_n * mesh_n,
        "host_peak_mb": float("nan"),
        "device_peak_mb": float("nan"),
        "device_peak_reserved_mb": float("nan"),
        "status": "failed",
        "error": " ".join(detail[:4])[:500],
    }


def _finite_float(value) -> float:
    try:
        out = float(value)
    except TypeError, ValueError:
        return float("nan")
    return out if math.isfinite(out) else float("nan")


def _query_gpu_used_mb() -> float:
    proc = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=memory.used",
            "--format=csv,noheader,nounits",
        ],
        text=True,
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0:
        return float("nan")
    try:
        return float(proc.stdout.splitlines()[0].split(",")[0].strip())
    except IndexError, ValueError:
        return float("nan")


def _run_subprocess(
    cmd: list[str], *, env: dict[str, str], sample_gpu: bool
) -> tuple[subprocess.CompletedProcess[str], float]:
    if not sample_gpu:
        proc = subprocess.run(cmd, text=True, capture_output=True, check=False, env=env)
        return proc, float("nan")

    baseline_mb = _query_gpu_used_mb()
    peak_mb = baseline_mb if math.isfinite(baseline_mb) else float("nan")
    proc = subprocess.Popen(
        cmd,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=env,
    )
    while proc.poll() is None:
        used_mb = _query_gpu_used_mb()
        if math.isfinite(used_mb):
            peak_mb = max(peak_mb, used_mb) if math.isfinite(peak_mb) else used_mb
        sleep(0.05)
    stdout, stderr = proc.communicate()
    used_mb = _query_gpu_used_mb()
    if math.isfinite(used_mb):
        peak_mb = max(peak_mb, used_mb) if math.isfinite(peak_mb) else used_mb
    sampled_peak_mb = (
        max(0.0, peak_mb - baseline_mb)
        if math.isfinite(peak_mb) and math.isfinite(baseline_mb)
        else float("nan")
    )
    completed = subprocess.CompletedProcess(
        cmd,
        proc.returncode,
        stdout=stdout,
        stderr=stderr,
    )
    return completed, sampled_peak_mb


def _append_csv(csv_path: Path, row: dict) -> None:
    with csv_path.open("a", newline="") as f:
        csv.DictWriter(f, fieldnames=CSV_FIELDS, extrasaction="ignore").writerow(row)


def _read_rows(csv_path: str | Path) -> list[dict]:
    rows = []
    with Path(csv_path).open(newline="") as f:
        for row in csv.DictReader(f):
            rows.append(row)
    return rows


def plot_from_csv(csv_path: str | Path, out_path: str | Path) -> None:
    rows = [r for r in _read_rows(csv_path) if r["status"] == "ok"]
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    style = {
        "Sparse (CPU)": ("o", "-", CPU_COLOR),
        "Dense (CPU)": ("s", "--", CPU_COLOR),
        "Sparse (GPU)": ("o", "-", GPU_COLOR),
        "Dense (GPU)": ("s", "--", GPU_COLOR),
    }
    y_values = []
    by_label: dict[str, list[dict]] = {}
    for row in rows:
        by_label.setdefault(row["label"], []).append(row)
    for label, label_rows in by_label.items():
        label_rows.sort(key=lambda r: int(r["n_vertices"]))
        xs = [int(r["n_vertices"]) for r in label_rows]
        ys = [_plot_memory_mb(r) / 1024.0 for r in label_rows]
        y_values.extend(y for y in ys if math.isfinite(y) and y > 0)
        marker, linestyle, color = style.get(label, ("o", "-", None))
        ax.plot(xs, ys, label=label, marker=marker, linestyle=linestyle, color=color)
    ax.set(xscale="log", yscale="log")
    if y_values:
        _, ymax = ax.get_ylim()
        ax.set_ylim(top=max(ymax, max(y_values)) * 2.8)
    ax.set_xlabel("Mesh vertices")
    ax.set_ylabel("Peak memory (GiB)")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(out_path)
    print(f"Saved plot to {out_path}")


def _plot_memory_mb(row: dict) -> float:
    if row["device_kind"] == "GPU":
        device_peak_mb = _finite_float(row.get("device_peak_mb"))
        if math.isfinite(device_peak_mb):
            return device_peak_mb
    return _finite_float(row.get("host_peak_mb"))


def main(args: argparse.Namespace) -> None:
    csv_path = Path(args.csv)
    if not args.append:
        init_csv(csv_path, CSV_FIELDS)
    print(f"Writing CSV incrementally to {csv_path}")
    print(
        f"\n{'config':<14} {'n_vert':>7} {'host peak MiB':>14} "
        f"{'device peak MiB':>15}  status"
    )
    print("-" * 72)
    for mesh_n in args.mesh_ns:
        for device, mode in _configs(
            devices=set(args.devices) if args.devices is not None else None,
            modes=set(args.modes) if args.modes is not None else None,
        ):
            row = _run_case(
                device=device, mode=mode, mesh_n=mesh_n, n_obs=args.n_obs, m=args.m
            )
            if args.append:
                upsert_csv_rows(
                    csv_path,
                    CSV_FIELDS,
                    [row],
                    ["device_kind", "mode", "mesh_n", "n_vertices"],
                )
            else:
                _append_csv(csv_path, row)
            print(
                f"{row['label']:<14} {int(row['n_vertices']):>7} "
                f"{float(row['host_peak_mb']):>14.1f} "
                f"{float(row['device_peak_mb']):>15.1f}  {row['status']}"
            )
    plot_from_csv(csv_path, args.out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mesh-ns", type=int, nargs="+", default=[10, 25, 50, 100])
    parser.add_argument("--n-obs", type=int, default=200)
    parser.add_argument("--csv", type=str, default=str(DEFAULT_CSV))
    parser.add_argument("--out", type=str, default=str(DEFAULT_OUTPUT))
    parser.add_argument("--plot-only", action="store_true")
    parser.add_argument("--devices", nargs="+", choices=["CPU", "GPU"], default=None)
    parser.add_argument("--modes", nargs="+", choices=["Sparse", "Dense"], default=None)
    parser.add_argument(
        "--append",
        action="store_true",
        help="Upsert measured rows into --csv instead of starting a fresh CSV.",
    )
    parser.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--device", choices=["CPU", "GPU"], default="CPU")
    parser.add_argument("--mode", choices=["Sparse", "Dense"], default="Sparse")
    parser.add_argument("--mesh-n", type=int, default=10)
    parser.add_argument(
        "--m", type=int, default=1, help="Rational approximation order."
    )
    args = parser.parse_args()
    if args.child:
        raise SystemExit(_run_child(args))
    if args.plot_only:
        plot_from_csv(args.csv, args.out)
    else:
        main(args)
