from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from examples.simulation_study.param_specs import DEFAULT_MODELS, ModelSpec
from examples.simulation_study.runner import ExperimentConfig

EXPERIMENTS_PATH = Path(__file__).resolve().parent / "experiments.json"

_MODELS_BY_NAME = {model.name: model for model in DEFAULT_MODELS}


def _model_from_config(value: str | dict[str, Any] | ModelSpec) -> ModelSpec:
    if isinstance(value, ModelSpec):
        return value

    if isinstance(value, str):
        try:
            return _MODELS_BY_NAME[value]
        except KeyError as exc:
            names = ", ".join(_MODELS_BY_NAME)
            raise ValueError(f"Unknown model {value!r}. Available: {names}") from exc

    def _opt_float(key: str) -> float | None:
        raw = value.get(key)
        return None if raw is None else float(raw)

    raw_m = value.get("m")
    return ModelSpec(
        name=str(value["name"]),
        nu=float(value["nu"]),
        n_freqs=int(value["n_freqs"]),
        fit_nu=bool(value["fit_nu"]),
        c_ns_range=_opt_float("c_ns_range"),
        c_ns_sd=_opt_float("c_ns_sd"),
        c_ns_anisotropy=_opt_float("c_ns_anisotropy"),
        m=None if raw_m is None else int(raw_m),
    )


def _experiment_from_config(config: dict[str, Any]) -> ExperimentConfig:
    models = tuple(_model_from_config(m) for m in config.get("models", DEFAULT_MODELS))
    kwargs = {
        "name": config["name"],
        "sweep_name": config["sweep_name"],
        "sweep_values": list(config["sweep_values"]),
        "n_reps": int(config.get("n_reps", 20)),
        "models": models,
        "spec_name": config.get("spec_name", "default"),
    }
    if "output_dir" in config:
        kwargs["output_dir"] = Path(config["output_dir"])
    return ExperimentConfig(**kwargs)


def load_experiments(path: str | Path = EXPERIMENTS_PATH) -> list[ExperimentConfig]:
    with Path(path).open() as f:
        raw = json.load(f)
    if not isinstance(raw, list):
        raise ValueError(f"Expected a list of experiments in {path}")
    return [_experiment_from_config(config) for config in raw]


def get_experiment(name: str, path: str | Path = EXPERIMENTS_PATH) -> ExperimentConfig:
    matches = [exp for exp in load_experiments(path) if exp.name == name]
    if not matches:
        names = ", ".join(exp.name for exp in load_experiments(path))
        raise ValueError(f"Unknown experiment {name!r}. Available: {names}")
    return matches[0]
