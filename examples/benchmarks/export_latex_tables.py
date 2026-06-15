"""Export benchmark CSVs to LaTeX longtables."""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path


DEFAULT_INPUT_DIR = Path("examples/benchmarks/output")
DEFAULT_OUTPUT_DIR = DEFAULT_INPUT_DIR / "latex_tables"


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def _escape(text: object) -> str:
    s = str(text)
    return (
        s.replace("\\", "\\textbackslash{}")
        .replace("&", "\\&")
        .replace("%", "\\%")
        .replace("$", "\\$")
        .replace("#", "\\#")
        .replace("_", "\\_")
        .replace("{", "\\{")
        .replace("}", "\\}")
        .replace("~", "\\textasciitilde{}")
        .replace("^", "\\textasciicircum{}")
    )


def _float(x: str) -> float:
    try:
        return float(x)
    except Exception:
        return float("nan")


def _fmt(x: str | float, digits: int = 3) -> str:
    v = _float(str(x))
    if math.isnan(v):
        return "--"
    if v == 0:
        return "0"
    if abs(v) < 1e-3 or abs(v) >= 1e4:
        return f"{v:.{digits}e}"
    return f"{v:.{digits}f}".rstrip("0").rstrip(".")


def _seconds(ms: str) -> str:
    return _fmt(_float(ms) / 1000.0)


def _gib(mib: str) -> str:
    return _fmt(_float(mib) / 1024.0)


def _framework_label(framework: str) -> str:
    return "sparsejax" if framework.lower() == "sparsejax" else framework


def _write_longtable(
    path: Path,
    *,
    caption: str,
    label: str,
    headers: list[str],
    rows: list[list[str]],
) -> None:
    align = "l" * len(headers)
    with path.open("w") as f:
        f.write("% Auto-generated from benchmark CSVs.\n")
        f.write("% Requires \\usepackage{booktabs,longtable}.\n")
        f.write(f"\\begin{{longtable}}{{{align}}}\n")
        f.write(f"\\caption{{{_escape(caption)}}}\\label{{{_escape(label)}}}\\\\\n")
        f.write("\\toprule\n")
        f.write(" & ".join(_escape(h) for h in headers) + " \\\\\n")
        f.write("\\midrule\n")
        f.write("\\endfirsthead\n")
        f.write("\\toprule\n")
        f.write(" & ".join(_escape(h) for h in headers) + " \\\\\n")
        f.write("\\midrule\n")
        f.write("\\endhead\n")
        f.write("\\midrule\n")
        f.write(f"\\multicolumn{{{len(headers)}}}{{r}}{{Continued on next page}}\\\\\n")
        f.write("\\midrule\n")
        f.write("\\endfoot\n")
        f.write("\\bottomrule\n")
        f.write("\\endlastfoot\n")
        for row in rows:
            f.write(" & ".join(_escape(cell) for cell in row) + " \\\\\n")
        f.write("\\end{longtable}\n")


def _runtime_table(input_dir: Path, output_dir: Path) -> Path | None:
    path = input_dir / "benchmark_runtime_scaling.csv"
    if not path.exists():
        return None
    rows = sorted(
        _read_csv(path),
        key=lambda r: (int(r["n_vertices"]), r["device_kind"], r["mode"]),
    )
    table = [
        [
            r["label"],
            r["n_vertices"],
            _seconds(r["per_step_ms"]),
            _seconds(r["warmup_ms"]),
        ]
        for r in rows
    ]
    out = output_dir / "benchmark_runtime_scaling.tex"
    _write_longtable(
        out,
        caption="Full optimization-iteration runtime scaling.",
        label="tab:benchmark-runtime-scaling",
        headers=["Configuration", "Vertices", "Iteration (s)", "Warmup (s)"],
        rows=table,
    )
    return out


def _loglik_grad_table(input_dir: Path, output_dir: Path) -> Path | None:
    path = input_dir / "benchmark_loglik_grad_scaling.csv"
    if not path.exists():
        return None
    rows = sorted(
        _read_csv(path),
        key=lambda r: (int(r["n_vertices"]), r["phase"], r["device_kind"], r["mode"]),
    )
    table = [
        [
            r["label"],
            r["phase"].replace("_", " "),
            r["n_vertices"],
            _seconds(r["runtime_ms"]),
            _seconds(r["warmup_ms"]),
        ]
        for r in rows
    ]
    out = output_dir / "benchmark_loglik_grad_scaling.tex"
    _write_longtable(
        out,
        caption="Separate log-likelihood and gradient runtimes.",
        label="tab:benchmark-loglik-grad-scaling",
        headers=["Configuration", "Phase", "Vertices", "Runtime (s)", "Warmup (s)"],
        rows=table,
    )
    return out


def _sparse_ops_table(input_dir: Path, output_dir: Path) -> Path | None:
    path = input_dir / "benchmark_sparse_ops.csv"
    if not path.exists():
        return None
    rows = sorted(
        _read_csv(path),
        key=lambda r: (
            int(r["n_vertices"]),
            r["device_kind"],
            r["operation"],
            r["phase"],
        ),
    )
    table = [
        [
            r["device_kind"],
            r["operation"].replace("_", " "),
            r["phase"],
            r["n_vertices"],
            r["nnz"],
            _fmt(r["runtime_ms"]),
            _fmt(r["warmup_ms"]),
        ]
        for r in rows
    ]
    out = output_dir / "benchmark_sparse_ops.tex"
    _write_longtable(
        out,
        caption="Sparse primitive runtimes.",
        label="tab:benchmark-sparse-ops",
        headers=[
            "Device",
            "Operation",
            "Phase",
            "Vertices",
            "NNZ",
            "Runtime (ms)",
            "Warmup (ms)",
        ],
        rows=table,
    )
    return out


def _memory_table(input_dir: Path, output_dir: Path) -> Path | None:
    path = input_dir / "benchmark_memory_scaling.csv"
    if not path.exists():
        return None
    rows = sorted(
        _read_csv(path),
        key=lambda r: (int(r["n_vertices"]), r["device_kind"], r["mode"]),
    )
    table = [
        [
            r["label"],
            r["n_vertices"],
            _gib(r["host_peak_mb"]),
            _gib(r["device_peak_mb"]),
            r["status"],
        ]
        for r in rows
    ]
    out = output_dir / "benchmark_memory_scaling.tex"
    _write_longtable(
        out,
        caption="Peak memory use for one full optimization iteration.",
        label="tab:benchmark-memory-scaling",
        headers=[
            "Configuration",
            "Vertices",
            "Host peak (GiB)",
            "Device peak (GiB)",
            "Status",
        ],
        rows=table,
    )
    return out


def _fd_accuracy_table(input_dir: Path, output_dir: Path) -> Path | None:
    path = input_dir / "benchmark_finite_difference_accuracy.csv"
    if not path.exists():
        return None
    rows = sorted(
        _read_csv(path),
        key=lambda r: (int(r["n_vertices"]), int(r["n_params"]), float(r["epsilon"])),
    )
    table = [
        [
            r["n_vertices"],
            r["n_params"],
            _fmt(r["epsilon"], digits=1),
            _fmt(r["rel_l2_error"]),
            _fmt(r["max_abs_error"]),
            r["fd_eval_count"],
            _seconds(r["fd_grad_ms"]),
        ]
        for r in rows
    ]
    out = output_dir / "benchmark_finite_difference_accuracy.tex"
    _write_longtable(
        out,
        caption="Finite-difference gradient error relative to exact AD.",
        label="tab:benchmark-fd-accuracy",
        headers=[
            "Vertices",
            "Parameters",
            "Step",
            "Rel. L2 error",
            "Max abs. error",
            "FD evals",
            "FD time (s)",
        ],
        rows=table,
    )
    return out


def _rspde_table(input_dir: Path, output_dir: Path) -> Path | None:
    path = input_dir / "benchmark_rspde_comparison.csv"
    if not path.exists():
        return None
    rows = sorted(
        _read_csv(path),
        key=lambda r: (
            int(r["n_vertices"]),
            int(r["n_params"]),
            r["framework"],
            r["device_kind"],
        ),
    )
    table = [
        [
            _framework_label(r["framework"]),
            r["device_kind"],
            r["n_vertices"],
            r["n_params"],
            _seconds(r["iteration_ms"]),
            _seconds(r["eval_ms"]),
            _seconds(r["grad_ms"]),
        ]
        for r in rows
    ]
    out = output_dir / "benchmark_rspde_comparison.tex"
    _write_longtable(
        out,
        caption="sparsejax exact AD and rSPDE finite-difference optimization iteration runtimes.",
        label="tab:benchmark-rspde-comparison",
        headers=[
            "Framework",
            "Device",
            "Vertices",
            "Parameters",
            "Iteration (s)",
            "Eval. (s)",
            "Grad. (s)",
        ],
        rows=table,
    )
    return out


def export_all(input_dir: Path, output_dir: Path) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    exporters = [
        _runtime_table,
        _loglik_grad_table,
        _sparse_ops_table,
        _memory_table,
        _fd_accuracy_table,
        _rspde_table,
    ]
    written = [out for export in exporters if (out := export(input_dir, output_dir))]
    master = output_dir / "benchmark_tables_all.tex"
    with master.open("w") as f:
        f.write("% Auto-generated. Requires \\usepackage{booktabs,longtable}.\n")
        for out in written:
            f.write(f"\\input{{{out.name}}}\n\n")
    written.append(master)
    return written


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()
    for path in export_all(args.input_dir, args.output_dir):
        print(path)
