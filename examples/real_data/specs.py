from __future__ import annotations

import json
from dataclasses import dataclass, field, fields, replace
from pathlib import Path
from typing import Any

from examples.simulation_study.param_specs import (
    DEFAULT_MODELS,
    InitSpec,
    JitterSpec,
    ModelSpec,
    OptimizationSpec,
    PenaltySpec,
    PlotSpec,
    PriorSpec,
)

ROOT = Path(__file__).resolve().parents[2]
SPECS_DIR = Path(__file__).resolve().parent / "specs"


@dataclass(frozen=True)
class DataSourceSpec:
    kind: str
    data_path: str
    legacy_mesh_path: str | None = None


@dataclass(frozen=True)
class PreprocessSpec:
    center: str = "location"
    scale: str = "none"
    drop_nan_locations: bool = True
    plot_sample: int = 0
    noise_sd: float = 0.0
    noise_seed: int = 123


@dataclass(frozen=True)
class SplitSpec:
    seed: int = 1
    n_total: int | None = None
    n_train: int | None = 1_000
    n_pred: int | None = 1_000


@dataclass(frozen=True)
class MeshSpec:
    source: str = "legacy"
    fallback_source: str = "locations"


@dataclass(frozen=True)
class FitSpec:
    m: int = 2
    m_beta: int = 1
    anisotropy: bool = True
    initial_range: float = 1.0
    initial_sigma: float = 1.0
    initial_sigmae: float = 0.1
    form: str = "marginal"


@dataclass(frozen=True)
class EvaluationSpec:
    n_obs_values: tuple[int, ...] = (10, 25, 50, 100, 250)
    subset_seed: int = 1
    max_realizations: int | None = None
    add_observation_noise_to_scores: bool = True
    refit: bool = False


@dataclass(frozen=True)
class RealDataSpec:
    name: str
    data: DataSourceSpec
    preprocess: PreprocessSpec = field(default_factory=PreprocessSpec)
    split: SplitSpec = field(default_factory=SplitSpec)
    mesh: MeshSpec = field(default_factory=MeshSpec)
    fit: FitSpec = field(default_factory=FitSpec)
    init: InitSpec = field(default_factory=InitSpec)
    jitter: JitterSpec = field(default_factory=JitterSpec)
    priors: PriorSpec = field(default_factory=PriorSpec)
    penalties: PenaltySpec = field(default_factory=PenaltySpec)
    optimization: OptimizationSpec = field(default_factory=OptimizationSpec)
    evaluation: EvaluationSpec = field(default_factory=EvaluationSpec)
    plots: PlotSpec = field(default_factory=PlotSpec)
    models: tuple[ModelSpec, ...] = DEFAULT_MODELS
    output_root: str = "examples/real_data/output"

    @property
    def processed_path(self) -> Path:
        return resolve_path(self.output_root) / self.name / "processed.pkl"

    @property
    def results_dir(self) -> Path:
        return resolve_path(self.output_root) / self.name / "fits"

    @property
    def analysis_dir(self) -> Path:
        return resolve_path(self.output_root) / self.name / "analysis"

    @property
    def cv_dir(self) -> Path:
        return resolve_path(self.output_root) / self.name / "case_study_cv"


_SECTIONS = {
    "data": DataSourceSpec,
    "preprocess": PreprocessSpec,
    "split": SplitSpec,
    "mesh": MeshSpec,
    "fit": FitSpec,
    "init": InitSpec,
    "jitter": JitterSpec,
    "priors": PriorSpec,
    "penalties": PenaltySpec,
    "optimization": OptimizationSpec,
    "evaluation": EvaluationSpec,
    "plots": PlotSpec,
}


def resolve_path(path: str | Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else ROOT / p


def _dataclass_from_dict(cls, raw: dict[str, Any]):
    names = {f.name for f in fields(cls)}
    return cls(**{k: v for k, v in raw.items() if k in names})


def _model_from_dict(raw: str | dict[str, Any]) -> ModelSpec:
    if isinstance(raw, str):
        by_name = {m.name: m for m in DEFAULT_MODELS}
        if raw not in by_name:
            raise ValueError(f"Unknown model {raw!r}. Available: {sorted(by_name)}")
        return by_name[raw]
    return ModelSpec(
        name=str(raw["name"]),
        nu=float(raw["nu"]),
        n_freqs=int(raw["n_freqs"]),
        fit_nu=bool(raw["fit_nu"]),
        c_ns_range=raw.get("c_ns_range"),
        c_ns_sd=raw.get("c_ns_sd"),
        c_ns_anisotropy=raw.get("c_ns_anisotropy"),
    )


def spec_from_dict(raw: dict[str, Any]) -> RealDataSpec:
    kwargs: dict[str, Any] = {"name": raw["name"]}
    for section, cls in _SECTIONS.items():
        if section in raw:
            kwargs[section] = _dataclass_from_dict(cls, raw[section])
    if "models" in raw:
        kwargs["models"] = tuple(_model_from_dict(m) for m in raw["models"])
    if "output_root" in raw:
        kwargs["output_root"] = str(raw["output_root"])
    return RealDataSpec(**kwargs)


def load_spec(name_or_path: str | Path) -> RealDataSpec:
    path = Path(name_or_path)
    if path.suffix != ".json":
        path = path.with_suffix(".json")
    if not path.is_absolute() and len(path.parts) == 1:
        path = SPECS_DIR / path.name
    with path.open() as f:
        return spec_from_dict(json.load(f))


def with_quick_overrides(spec: RealDataSpec) -> RealDataSpec:
    """Return a small version useful for smoke tests and local debugging."""

    return replace(
        spec,
        split=replace(spec.split, n_total=140, n_train=60, n_pred=40),
        mesh=replace(spec.mesh, source="locations", fallback_source="locations"),
        optimization=replace(spec.optimization, max_iter=2, lbfgs_iter=0, log_every=1),
        evaluation=replace(
            spec.evaluation,
            n_obs_values=(5, 10),
            max_realizations=2,
            refit=True,
        ),
        penalties=replace(spec.penalties, calibrate_ns=False),
        models=(spec.models[0], spec.models[1]),
        output_root="examples/real_data/output_quick",
    )
