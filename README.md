# Fractional and Non-stationary SPDE

An implementation of the model described in Non-stationary Spatial Modeling using Fractional SPDEs.

## Installation

Make sure you have the following installed on your system:

- `Python3 >=3.12`: See NOTE or [Download Python](https://www.python.org/downloads/)
- SuiteSparse [See Official GitHub repo](https://github.com/DrTimothyAldenDavis/SuiteSparse)
- CUDA and cuDSS (for GPU)
- `uv`: Recommended package manager. See [Installing uv](https://docs.astral.sh/uv/getting-started/installation/).

> NOTE: See [Installing python](https://docs.astral.sh/uv/guides/install-python/) for installing Python using `uv`.

Install the Python dependencies and build the package with `uv`:

```bash
uv sync --all-extras
uv build
```

The fractional/sparse linear algebra is provided by the `sparsejax`
dependency, which builds a native (Rust + CUDA) extension during install. If you
edit `sparsejax` itself, rebuild with `uv sync --reinstall && uv build`.

## Examples

The `examples/` directory contains the simulation study, real-data case
studies, and benchmarks from the paper. See [`examples/README.md`](examples/README.md).
