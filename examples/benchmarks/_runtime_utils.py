from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Callable, Literal

import jax
import matplotlib.pyplot as plt


OUT_DIR = Path("examples/benchmarks/output")
OUT_DIR.mkdir(parents=True, exist_ok=True)

CPU_COLOR = "C0"
GPU_COLOR = "C3"
RSPDE_COLOR = "C2"


@dataclass
class RuntimeConfig:
    device_kind: Literal["CPU", "GPU"]
    mode: Literal["Sparse", "Dense"]

    @property
    def label(self) -> str:
        return f"{self.mode} ({self.device_kind})"


def move_to_device(tree, device):
    return jax.tree_util.tree_map(
        lambda x: jax.device_put(x, device) if hasattr(x, "shape") else x, tree
    )


def enumerate_configs() -> list[tuple[RuntimeConfig, jax.Device]]:
    configs: list[tuple[RuntimeConfig, jax.Device]] = []
    cpu = jax.devices("cpu")[0]
    for mode in ("Sparse", "Dense"):
        configs.append((RuntimeConfig("CPU", mode), cpu))
    try:
        gpu = jax.devices("gpu")[0]
    except RuntimeError:
        gpu = None
    if gpu is not None:
        for mode in ("Sparse", "Dense"):
            configs.append((RuntimeConfig("GPU", mode), gpu))
    return configs


def init_csv(csv_path: str | Path, fields: list[str]) -> None:
    path = Path(csv_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()


def append_csv(csv_path: str | Path, fields: list[str], row: dict) -> None:
    with Path(csv_path).open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writerow(row)


def write_csv_rows(csv_path: str | Path, fields: list[str], rows: list[dict]) -> None:
    path = Path(csv_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def upsert_csv_rows(
    csv_path: str | Path,
    fields: list[str],
    new_rows: list[dict],
    key_fields: list[str],
) -> None:
    path = Path(csv_path)
    rows: list[dict] = []
    if path.exists():
        with path.open(newline="") as f:
            rows = list(csv.DictReader(f))

    def key(row: dict) -> tuple[str, ...]:
        return tuple(str(row.get(k, "")) for k in key_fields)

    new_by_key = {key(row): row for row in new_rows}
    kept = [row for row in rows if key(row) not in new_by_key]
    kept.extend(new_rows)
    write_csv_rows(path, fields, kept)


def read_csv_rows(csv_path: str | Path) -> list[dict[str, str]]:
    with Path(csv_path).open(newline="") as f:
        return list(csv.DictReader(f))


def block_until_ready(x):
    return jax.block_until_ready(x)


def time_jitted(fn: Callable, arg, n_iters: int) -> tuple[float, float, object]:
    """Return ``(per_call_ms, warmup_ms, last_result)`` for a JIT-compiled fn."""
    t0 = perf_counter()
    out = fn(arg)
    block_until_ready(out)
    warmup_ms = (perf_counter() - t0) * 1e3

    t0 = perf_counter()
    for _ in range(n_iters):
        out = fn(arg)
    block_until_ready(out)
    runtime_ms = (perf_counter() - t0) * 1e3 / n_iters
    return runtime_ms, warmup_ms, out


def plot_runtime_rows(
    rows: list[dict],
    out_path: str | Path,
    *,
    y_field: str,
    ylabel: str,
) -> None:
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    by_label: dict[str, list[dict]] = {}
    for row in rows:
        by_label.setdefault(row["label"], []).append(row)

    style = {
        "Sparse (CPU)": ("o", "-", CPU_COLOR),
        "Dense (CPU)": ("s", "--", CPU_COLOR),
        "Sparse (GPU)": ("o", "-", GPU_COLOR),
        "Dense (GPU)": ("s", "--", GPU_COLOR),
    }
    for label, label_rows in by_label.items():
        label_rows.sort(key=lambda r: int(r["n_vertices"]))
        xs = [int(r["n_vertices"]) for r in label_rows]
        ys = [float(r[y_field]) / 1e3 for r in label_rows]
        marker, linestyle, color = style.get(label, ("o", "-", None))
        ax.plot(xs, ys, label=label, marker=marker, linestyle=linestyle, color=color)

    ax.set(xscale="log", yscale="log")
    ax.set_xlabel("Mesh vertices")
    ax.set_ylabel(ylabel)
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path)
    print(f"Saved plot to {out_path}")
