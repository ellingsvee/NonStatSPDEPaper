# Fractional Non-Stationary SPDE Models

A Python implementation based on the paper *"Non-stationary Spatial Modeling Using Fractional SPDEs"*.

## Installation

Use the [uv](https://github.com/astral-sh/uv) package manager to install dependencies, and run code.

```bash
uv sync
```
**Note**: This package requires R's `fmesher` package for mesh generation. Ensure R is installed and the `fmesher` package is available via `rpy2`.

## Example

Three example notebook demonstrate the key features:

- **[example.ipynb](example.ipynb)**: Complete workflow with mesh construction, parameter estimation, and prediction

## Repository Structure

```
FracNonStatSPDE/
├── spde/              # Core SPDE implementation
│   ├── model.py       # Main SPDEModel class
│   ├── mesh.py        # Mesh generation and management
│   ├── parameters.py  # Parameter handling and priors
│   ├── matrices.py    # SPDE matrix assembly
│   ├── inference.py   # Likelihood and prediction
│   └── ...
├── custom_autograd/   # Custom PyTorch autograd operations
├── utils/             # Utility scripts
└── example.ipynb     # Tutorial notebook
```

## Notes

- This is a research implementation focused on the core methodology
- Simulation study and case study scripts are not included

## License

This project is licensed under the MIT License. See the [LICENSE](LICENCE) file for details.
