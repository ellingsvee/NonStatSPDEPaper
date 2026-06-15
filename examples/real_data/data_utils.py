from __future__ import annotations

import pickle
import sys
import types
from pathlib import Path
from typing import Any

import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np

from fracnonstatspde.mesh import Bbox, Mesh, triangulate

from examples.real_data.specs import RealDataSpec, resolve_path


class _LegacyMesh:
    def __setstate__(self, state):
        self.__dict__.update(state)


class _DummyGeometry:
    def __init__(self, *args, **kwargs):
        self.args = args
        self.kwargs = kwargs

    def __setstate__(self, state):
        self.state = state


def _install_legacy_pickle_stubs() -> None:
    """Install enough modules to unpickle old mesh objects without old deps."""

    for name in (
        "spde",
        "spde.mesh",
        "spde3",
        "spde3.mesh",
        "shapely",
        "shapely.io",
        "shapely.geometry",
        "shapely.geometry.polygon",
    ):
        sys.modules.setdefault(name, types.ModuleType(name))

    sys.modules["spde"].mesh = sys.modules["spde.mesh"]
    sys.modules["spde3"].mesh = sys.modules["spde3.mesh"]
    sys.modules["spde.mesh"].Mesh = _LegacyMesh
    sys.modules["spde3.mesh"].Mesh = _LegacyMesh
    sys.modules["shapely"].io = sys.modules["shapely.io"]
    sys.modules["shapely.io"].from_wkb = lambda *args, **kwargs: _DummyGeometry(
        *args, **kwargs
    )
    sys.modules["shapely.geometry"].Polygon = _DummyGeometry
    sys.modules["shapely.geometry.polygon"].Polygon = _DummyGeometry


def load_legacy_mesh(path: str | Path) -> Mesh:
    _install_legacy_pickle_stubs()
    with Path(path).open("rb") as f:
        old = pickle.load(f)

    vertices = np.asarray(old.vertices, dtype=np.float64)
    simplices = np.asarray(old.simplices, dtype=np.int64)
    centroids = vertices[simplices].mean(axis=1)
    mask = np.asarray(getattr(old, "mask", np.ones(vertices.shape[0], dtype=bool)))
    loc_domain = getattr(old, "loc_domain", None)
    if loc_domain is not None:
        loc_domain = np.asarray(loc_domain, dtype=np.float64)

    return Mesh(
        n=int(vertices.shape[0]),
        vertices=vertices,
        simplices=simplices,
        centroids=centroids,
        mask=mask,
        bbox=Bbox(
            xmin=float(vertices[:, 0].min()),
            xmax=float(vertices[:, 0].max()),
            ymin=float(vertices[:, 1].min()),
            ymax=float(vertices[:, 1].max()),
        ),
        loc_domain=loc_domain,
    )


def mesh_from_locations(locs: np.ndarray) -> Mesh:
    return triangulate(np.asarray(locs, dtype=np.float64))


def load_locs_and_y(spec: RealDataSpec) -> tuple[np.ndarray, np.ndarray]:
    if spec.data.kind != "processed_pickle":
        raise ValueError(f"Unsupported data kind {spec.data.kind!r}.")

    with resolve_path(spec.data.data_path).open("rb") as f:
        raw = pickle.load(f)
    locs = np.asarray(raw["locs"], dtype=np.float64)
    y = np.asarray(raw["Y"], dtype=np.float64)
    if y.ndim == 1:
        y = y[:, None]
    return locs, y


def preprocess_y(
    y: np.ndarray, spec: RealDataSpec
) -> tuple[np.ndarray, dict[str, Any]]:
    y = np.asarray(y, dtype=np.float64)
    finite_rows = np.all(np.isfinite(y), axis=1)
    if not spec.preprocess.drop_nan_locations:
        finite_rows = np.ones(y.shape[0], dtype=bool)
    y = y[finite_rows]

    center_mode = spec.preprocess.center
    if center_mode in {False, None, "none"}:
        center = 0.0
    elif center_mode in {True, "global"}:
        center = float(np.nanmean(y))
    elif center_mode == "location":
        center = np.nanmean(y, axis=1, keepdims=True)
    elif center_mode == "sample":
        center = np.nanmean(y, axis=0, keepdims=True)
    else:
        raise ValueError(f"Unsupported center mode {center_mode!r}.")
    y0 = y - center

    scale_mode = spec.preprocess.scale
    if scale_mode in {False, None, "none"}:
        scale = 1.0
    elif scale_mode in {True, "global"}:
        scale = float(np.nanstd(y0))
    elif scale_mode == "location":
        scale = np.nanstd(y0, axis=1, keepdims=True)
    else:
        raise ValueError(f"Unsupported scale mode {scale_mode!r}.")

    scale = np.asarray(scale, dtype=np.float64)
    scale = np.where(np.isfinite(scale) & (scale > 0.0), scale, 1.0)
    y_out = y0 / scale

    if spec.preprocess.noise_sd > 0.0:
        rng = np.random.default_rng(spec.preprocess.noise_seed)
        y_out = y_out + rng.normal(
            loc=0.0, scale=spec.preprocess.noise_sd, size=y_out.shape
        )

    center_arr = np.asarray(center)
    scale_arr = np.asarray(scale)
    meta = {
        "center_mode": center_mode,
        "scale_mode": scale_mode,
        "center": (
            center_arr.reshape(-1).tolist()
            if center_arr.size > 1
            else float(center_arr)
        ),
        "scale": (
            scale_arr.reshape(-1).tolist() if scale_arr.size > 1 else float(scale_arr)
        ),
        "noise_sd": float(spec.preprocess.noise_sd),
        "noise_seed": int(spec.preprocess.noise_seed),
        "finite_rows": finite_rows,
    }
    return y_out, meta


def make_split(n: int, spec: RealDataSpec) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(spec.split.seed)
    order = rng.permutation(n)
    n_train = n if spec.split.n_train is None else min(int(spec.split.n_train), n)
    remaining = max(0, n - n_train)
    n_pred = (
        remaining
        if spec.split.n_pred is None
        else min(int(spec.split.n_pred), remaining)
    )
    train_idx = np.sort(order[:n_train])
    pred_idx = np.sort(order[n_train : n_train + n_pred])
    return train_idx, pred_idx


def subset_locations(
    locs: np.ndarray, y: np.ndarray, spec: RealDataSpec
) -> tuple[np.ndarray, np.ndarray]:
    if spec.split.n_total is None or int(spec.split.n_total) >= locs.shape[0]:
        return locs, y
    rng = np.random.default_rng(spec.split.seed)
    idx = np.sort(
        rng.choice(locs.shape[0], size=int(spec.split.n_total), replace=False)
    )
    return locs[idx], y[idx]


def build_mesh(locs: np.ndarray, spec: RealDataSpec) -> Mesh:
    if spec.mesh.source == "legacy" and spec.data.legacy_mesh_path is not None:
        try:
            return load_legacy_mesh(resolve_path(spec.data.legacy_mesh_path))
        except Exception:
            if spec.mesh.fallback_source != "locations":
                raise
    if spec.mesh.source not in {"locations", "legacy"}:
        raise ValueError(f"Unsupported mesh source {spec.mesh.source!r}.")
    return mesh_from_locations(locs)


def save_processed(spec: RealDataSpec, out_path: Path | None = None) -> Path:
    locs_raw, y_raw = load_locs_and_y(spec)
    y, meta = preprocess_y(y_raw, spec)
    locs = locs_raw[np.asarray(meta["finite_rows"], dtype=bool)]
    locs, y = subset_locations(locs, y, spec)
    mesh = build_mesh(locs, spec)
    train_idx, pred_idx = make_split(locs.shape[0], spec)

    out = out_path or spec.processed_path
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("wb") as f:
        pickle.dump(
            {
                "name": spec.name,
                "locs": locs,
                "Y": y,
                "mesh": mesh,
                "train_idx": train_idx,
                "pred_idx": pred_idx,
                "preprocess": meta,
                "plot_sample": spec.preprocess.plot_sample,
                "source_data_path": spec.data.data_path,
                "legacy_mesh_path": spec.data.legacy_mesh_path,
            },
            f,
            protocol=pickle.HIGHEST_PROTOCOL,
        )
    return out


def load_processed(path: str | Path) -> dict[str, Any]:
    with Path(path).open("rb") as f:
        return pickle.load(f)


def plot_split(processed: dict[str, Any], out_path: Path) -> None:
    locs = np.asarray(processed["locs"])
    y = np.asarray(processed["Y"])
    train_idx = np.asarray(processed["train_idx"], dtype=int)
    pred_idx = np.asarray(processed["pred_idx"], dtype=int)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    sample_idx = int(processed.get("plot_sample", 0))
    sample_idx = max(0, min(sample_idx, y.shape[1] - 1))
    all_vals = y[:, sample_idx]
    sc = axes[0].scatter(locs[:, 0], locs[:, 1], c=all_vals, s=8, cmap="viridis")
    axes[0].set_title(f"Processed response sample {sample_idx}")
    fig.colorbar(sc, ax=axes[0], fraction=0.046)
    axes[1].scatter(locs[train_idx, 0], locs[train_idx, 1], s=8, label="fit")
    if pred_idx.size:
        axes[1].scatter(locs[pred_idx, 0], locs[pred_idx, 1], s=8, label="predict")
    axes[1].set_title("Fit/prediction split")
    axes[1].legend()
    for ax in axes:
        ax.set_aspect("equal", adjustable="box")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def as_jax_y(y: np.ndarray):
    arr = jnp.asarray(y)
    return arr if arr.ndim == 2 else arr[:, None]
