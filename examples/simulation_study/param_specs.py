from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields, is_dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np

from examples.setup import TrueParamsSpec, nominal_correlation_range
from fracnonstatspde.parameters import Penalties, Priors
from fracnonstatspde.prior import PCPrior, make_beta_prior

SPECS_DIR = Path(__file__).resolve().parent / "specs"

_THETA_FIELDS = ("theta_logkappa", "theta_logsigma", "theta_vx", "theta_vy")


@dataclass(frozen=True)
class ModelSpec:
    name: str
    nu: float
    n_freqs: int
    fit_nu: bool
    c_ns_range: float | None = None
    c_ns_sd: float | None = None
    c_ns_anisotropy: float | None = None
    m: int | None = None

    @property
    def fractional(self) -> bool:
        return not float(self.nu).is_integer()

    @property
    def stationary(self) -> bool:
        return self.n_freqs == 0


DEFAULT_MODELS: tuple[ModelSpec, ...] = (
    ModelSpec("frac_non_stat", nu=0.5, n_freqs=2, fit_nu=True),
    ModelSpec("frac_stat", nu=0.5, n_freqs=0, fit_nu=True),
    ModelSpec("non_frac_non_stat", nu=1.0, n_freqs=2, fit_nu=False),
    ModelSpec("non_frac_stat", nu=1.0, n_freqs=0, fit_nu=False),
)


@dataclass(frozen=True)
class DataSpec:
    mesh_size: int = 100
    domain_x: tuple[float, float] = (0.0, 10.0)
    domain_y: tuple[float, float] = (0.0, 10.0)
    extension_factor: float = 2.0
    extension_range: float | None = None
    extension_distance: float | None = None
    outer_mesh_size: int | None = None
    outer_mesh_factor: float = 2.0
    n_obs: int = 1_000
    n_pred: int = 1_000
    n_realizations: int = 10
    sigmae: float = 0.15
    data_seed: int = 42
    sim_seed: int = 1


@dataclass(frozen=True)
class FitModelSpec:
    m: int | None = None
    m_beta: int | None = None
    anisotropy: bool | None = None


@dataclass(frozen=True)
class InitSpec:
    lognu: float = float(np.log(0.99))
    logsigmae: float = float(np.log(0.3))
    logkappa0: float | None = None
    logsigma0: float | None = None
    v0: float = 1e-2


@dataclass(frozen=True)
class JitterSpec:
    """Per-replicate randomization of the stationary init values.

    When ``enabled``, the stationary parameters (``lognu``, ``logsigmae``,
    ``theta_logkappa[0]``, ``theta_logsigma[0]``) are perturbed multiplicatively
    on the natural scale: each is sampled as ``log(exp(init_value) * (1 + u))``
    with ``u ~ Uniform(-fraction, +fraction)``. ``theta_vx[0]`` / ``theta_vy[0]``
    and all higher-frequency basis coefficients are left at their default init.
    """

    enabled: bool = False
    fraction: float = 0.5


@dataclass(frozen=True)
class PriorSpec:
    nu_upper_bound: float = 2.0
    nu_mean: float = 1.0
    nu_hpd_length: float = 1.8
    sigmae_bound: float = 1.0
    sigmae_alpha: float = 0.05
    range_bound: float = 1.0
    range_alpha: float = 0.05
    sigma_bound: float = 3.0
    sigma_alpha: float = 0.05
    anisotropy_bound: float = 10.0
    anisotropy_alpha: float = 0.05

    def make_priors(self) -> Priors:
        return Priors(
            nu=make_beta_prior(
                upper_bound=self.nu_upper_bound,
                mean=self.nu_mean,
                hpd_length=self.nu_hpd_length,
            ),
            sigmae=PCPrior(
                bound=self.sigmae_bound,
                use_upper_bound=True,
                alpha=self.sigmae_alpha,
            ),
            range=PCPrior(
                bound=self.range_bound,
                use_upper_bound=False,
                alpha=self.range_alpha,
            ),
            sigma=PCPrior(
                bound=self.sigma_bound,
                use_upper_bound=True,
                alpha=self.sigma_alpha,
            ),
            anisotropy=PCPrior(
                bound=self.anisotropy_bound,
                use_upper_bound=True,
                alpha=self.anisotropy_alpha,
            ),
        )


@dataclass(frozen=True)
class PenaltySpec:
    range: float = 1.0
    sd: float = 1.0
    anisotropy: float = 1.0
    mean_covariates: float = 1.0
    calibrate_ns: bool = True
    c_ns_range: float = 3.0
    c_ns_sd: float = 3.0
    c_ns_anisotropy: float = 20.0
    ns_alpha: float = 0.05
    ns_samples: int = 20_000
    ns_seed: int = 0

    def make_penalties(self) -> Penalties:
        return Penalties(
            range=self.range,
            sd=self.sd,
            anisotropy=self.anisotropy,
            mean_covariates=self.mean_covariates,
        )


@dataclass(frozen=True)
class OptimizationSpec:
    max_iter: int = 20
    lbfgs_iter: int = 100
    lr: float = 0.05
    ftol_rel: float = 1e-6
    gtol: float = 1e-6
    log_every: int = 20


@dataclass(frozen=True)
class PlotSpec:
    make_plots: bool = True
    quiver_stride: int = 5
    crop_to_domain: bool = True
    plot_true_sd: bool = False
    iso_corr_n_pts_x: int = 10
    iso_corr_n_pts_y: int = 10
    iso_corr_scale: float = 1.0
    quiver_length_scale: float = 3.0
    marg_sd_batch: int = 128
    plot_dpi: int = 300


@dataclass(frozen=True)
class SimulationStudySpec:
    true: TrueParamsSpec = field(default_factory=lambda: make_default_true_spec())
    data: DataSpec = field(default_factory=DataSpec)
    fit: FitModelSpec = field(default_factory=FitModelSpec)
    init: InitSpec = field(default_factory=InitSpec)
    jitter: JitterSpec = field(default_factory=JitterSpec)
    priors: PriorSpec = field(default_factory=PriorSpec)
    penalties: PenaltySpec = field(default_factory=PenaltySpec)
    optimization: OptimizationSpec = field(default_factory=OptimizationSpec)
    plots: PlotSpec = field(default_factory=PlotSpec)


_SPEC_CLASSES = {
    "true": TrueParamsSpec,
    "data": DataSpec,
    "fit": FitModelSpec,
    "init": InitSpec,
    "jitter": JitterSpec,
    "priors": PriorSpec,
    "penalties": PenaltySpec,
    "optimization": OptimizationSpec,
    "plots": PlotSpec,
}

_SWEEP_ALIASES = {
    "mesh_size": "data.mesh_size",
    "domain_x": "data.domain_x",
    "domain_y": "data.domain_y",
    "extension_factor": "data.extension_factor",
    "extension_range": "data.extension_range",
    "extension_distance": "data.extension_distance",
    "outer_mesh_size": "data.outer_mesh_size",
    "outer_mesh_factor": "data.outer_mesh_factor",
    "n_obs": "data.n_obs",
    "n_pred": "data.n_pred",
    "n_realizations": "data.n_realizations",
    "sigmae": "data.sigmae",
    "data_seed": "data.data_seed",
    "sim_seed": "data.sim_seed",
    "m": "fit.m",
    "m_beta": "fit.m_beta",
    "anisotropy": "fit.anisotropy",
    "max_iter": "optimization.max_iter",
    "lbfgs_iter": "optimization.lbfgs_iter",
    "lr": "optimization.lr",
    "ftol_rel": "optimization.ftol_rel",
    "gtol": "optimization.gtol",
    "log_every": "optimization.log_every",
    "calibrate_ns": "penalties.calibrate_ns",
    "ns_samples": "penalties.ns_samples",
    "ns_seed": "penalties.ns_seed",
    "c_ns_range": "penalties.c_ns_range",
    "c_ns_sd": "penalties.c_ns_sd",
    "c_ns_anisotropy": "penalties.c_ns_anisotropy",
}


def _resolve_path(name_or_path: str | Path) -> Path:
    p = Path(name_or_path)
    if p.suffix != ".json":
        p = p.with_suffix(".json")
    if p.is_absolute() or len(p.parts) > 1:
        return p
    return SPECS_DIR / p.name


def _dataclass_from_dict(cls, d: dict[str, Any]):
    names = {f.name for f in fields(cls)}
    kwargs = {k: v for k, v in d.items() if k in names}
    if cls is DataSpec:
        for k in ("domain_x", "domain_y"):
            if k in kwargs:
                kwargs[k] = tuple(float(x) for x in kwargs[k])
    return cls(**kwargs)


def _normalize_true_dict(d: dict[str, Any]) -> dict[str, Any]:
    out = dict(d)
    for k in _THETA_FIELDS:
        if out.get(k) is not None:
            out[k] = [float(x) for x in out[k]]
    return out


def _spec_from_dict(d: dict[str, Any]) -> SimulationStudySpec:
    # Legacy flat files represented only TrueParamsSpec. Treat those as the
    # truth section and fill the rest from current defaults.
    if "true" not in d and any(k in d for k in _field_names(TrueParamsSpec)):
        return SimulationStudySpec(true=_dataclass_from_dict(TrueParamsSpec, d))

    kwargs = {}
    for name, cls in _SPEC_CLASSES.items():
        value = d.get(name)
        if value is None:
            continue
        if name == "true":
            value = _normalize_true_dict(value)
        kwargs[name] = _dataclass_from_dict(cls, value)
    return SimulationStudySpec(**kwargs)


def _field_names(cls) -> set[str]:
    return {f.name for f in fields(cls)}


def save_spec(
    spec: SimulationStudySpec | TrueParamsSpec, name_or_path: str | Path
) -> Path:
    path = _resolve_path(name_or_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(spec, TrueParamsSpec):
        spec = SimulationStudySpec(true=spec)
    d = asdict(spec)
    d["true"] = _normalize_true_dict(d["true"])
    with path.open("w") as f:
        json.dump(d, f, indent=2)
    return path


def load_spec(name_or_path: str | Path = "default") -> SimulationStudySpec:
    path = _resolve_path(name_or_path)
    if not path.exists():
        if path == _resolve_path("default"):
            save_spec(make_default_spec(), "default")
        else:
            raise FileNotFoundError(f"No spec at {path}. Available: {list_specs()}")
    with path.open() as f:
        return _spec_from_dict(json.load(f))


def list_specs() -> list[str]:
    if not SPECS_DIR.exists():
        return []
    return sorted(p.stem for p in SPECS_DIR.glob("*.json"))


def _coerce_value(current: Any, value: Any) -> Any:
    if current is None:
        return value
    if isinstance(current, bool):
        if isinstance(value, str):
            return value.strip().lower() in {"1", "true", "yes", "on"}
        return bool(value)
    if isinstance(current, int) and not isinstance(current, bool):
        return int(value)
    if isinstance(current, float):
        return float(value)
    if isinstance(current, tuple):
        return tuple(float(x) for x in value)
    return value


def override_spec(
    spec: SimulationStudySpec, name: str, value: Any
) -> SimulationStudySpec:
    """Return ``spec`` with a scalar override applied.

    ``name`` may be a short sweep alias such as ``n_obs`` or ``m``, or a dotted
    dataclass path such as ``data.n_obs``, ``optimization.lr``, or ``true.nu``.
    """

    path = _SWEEP_ALIASES.get(name, name).split(".")
    if len(path) != 2:
        raise ValueError(
            f"Unknown sweep field {name!r}. Use a known alias or '<section>.<field>'."
        )
    section_name, field_name = path
    section = getattr(spec, section_name, None)
    if section is None or not is_dataclass(section):
        raise ValueError(f"Unknown spec section in sweep field {name!r}.")
    if not hasattr(section, field_name):
        raise ValueError(f"Unknown field in sweep field {name!r}.")
    current = getattr(section, field_name)
    if current is None and section_name == "fit" and hasattr(spec.true, field_name):
        current = getattr(spec.true, field_name)
    new_section = replace(section, **{field_name: _coerce_value(current, value)})
    return replace(spec, **{section_name: new_section})


def fit_model_config(spec: SimulationStudySpec) -> FitModelSpec:
    return FitModelSpec(
        m=spec.true.m if spec.fit.m is None else spec.fit.m,
        m_beta=spec.true.m_beta if spec.fit.m_beta is None else spec.fit.m_beta,
        anisotropy=(
            spec.true.anisotropy if spec.fit.anisotropy is None else spec.fit.anisotropy
        ),
    )


def mesh_kwargs(spec: SimulationStudySpec) -> dict[str, Any]:
    data = spec.data
    corr_range = (
        nominal_correlation_range(spec.true)
        if data.extension_range is None
        else float(data.extension_range)
    )
    extension_distance = (
        float(data.extension_factor) * corr_range
        if data.extension_distance is None
        else float(data.extension_distance)
    )
    return {
        "domain_x": data.domain_x,
        "domain_y": data.domain_y,
        "extension_distance": extension_distance,
        "outer_n": data.outer_mesh_size,
        "outer_mesh_factor": data.outer_mesh_factor,
    }


def make_default_true_spec() -> TrueParamsSpec:
    rng = np.random.default_rng(1)
    _ = rng.normal(scale=0.3, size=8)
    theta_logkappa = [float(np.log(0.5))] + [
        float(x) for x in rng.normal(scale=0.3, size=8)
    ]
    theta_vx = [1.0] + [float(x) for x in rng.normal(scale=0.4, size=8)]
    theta_vy = [1.0] + [float(x) for x in rng.normal(scale=0.4, size=8)]
    theta_logsigma = [float(np.log(1.0))] + [0.0] * 8

    return TrueParamsSpec(
        nu=0.5,
        n_freqs=2,
        m=1,
        m_beta=1,
        anisotropy=True,
        theta_logkappa=theta_logkappa,
        theta_logsigma=theta_logsigma,
        theta_vx=theta_vx,
        theta_vy=theta_vy,
    )


def make_default_spec() -> SimulationStudySpec:
    return SimulationStudySpec(true=make_default_true_spec())
