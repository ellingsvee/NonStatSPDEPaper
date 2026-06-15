from __future__ import annotations

from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.path import Path as MplPath
from scipy.spatial import Delaunay, QhullError

from sparsejax import SparseMatrix


@dataclass(frozen=True)
class Bbox:
    xmin: float
    xmax: float
    ymin: float
    ymax: float

    @property
    def width(self) -> float:
        return self.xmax - self.xmin

    @property
    def height(self) -> float:
        return self.ymax - self.ymin

    @property
    def area(self) -> float:
        return self.width * self.height


@dataclass
class Mesh:
    n: int
    vertices: np.ndarray  # (n, 2) float
    simplices: np.ndarray  # (n_tri, 3) int
    centroids: np.ndarray  # (n_tri, 2) float
    mask: np.ndarray  # (n,) bool
    bbox: Bbox
    loc_domain: np.ndarray | None = None


@dataclass
class FmesherResult:
    fm_vertices: np.ndarray
    fm_simplices: np.ndarray
    fm_int_bndry: np.ndarray
    fm_ext_bndry: np.ndarray


def _to_numpy_2d(a) -> np.ndarray:
    out = np.asarray(a)
    if out.ndim != 2:
        raise ValueError(f"Expected a 2D array, got shape={out.shape}.")
    return out


def _points_in_polygon(points: np.ndarray, polygon: np.ndarray) -> np.ndarray:
    poly_path = MplPath(polygon)
    return poly_path.contains_points(points, radius=1e-12)


def _build_delaunay(points: np.ndarray, qhull_options: str | None) -> Delaunay:
    option_candidates: list[str | None] = [qhull_options, None, "QJ", "Qz", "QJ Qz"]
    tried: set[str | None] = set()
    for options in option_candidates:
        if options in tried:
            continue
        tried.add(options)
        try:
            return Delaunay(points, qhull_options=options)
        except QhullError:
            continue
    raise ValueError("Could not construct Delaunay triangulation.")


def domain_bounds(mesh: Mesh) -> tuple[tuple[float, float], tuple[float, float]]:
    if mesh.loc_domain is None:
        return (mesh.bbox.xmin, mesh.bbox.xmax), (mesh.bbox.ymin, mesh.bbox.ymax)
    domain = np.asarray(mesh.loc_domain)
    return (
        (float(domain[:, 0].min()), float(domain[:, 0].max())),
        (float(domain[:, 1].min()), float(domain[:, 1].max())),
    )


def physical_bbox(mesh: Mesh) -> Bbox:
    """Return the bbox of the physical (non-extended) domain."""
    if mesh.loc_domain is None:
        return mesh.bbox
    domain = np.asarray(mesh.loc_domain)
    return Bbox(
        xmin=float(domain[:, 0].min()),
        xmax=float(domain[:, 0].max()),
        ymin=float(domain[:, 1].min()),
        ymax=float(domain[:, 1].max()),
    )


def validate_non_degenerate(mesh: Mesh) -> None:
    v = mesh.vertices
    s = mesh.simplices
    v0, v1, v2 = v[s[:, 0]], v[s[:, 1]], v[s[:, 2]]
    e0 = v2 - v1
    e1 = v0 - v2
    cross = np.cross(e0, e1)
    if np.any(0.5 * np.abs(cross) == 0.0):
        raise ValueError("Degenerate mesh generated.")


def triangulate(
    vertices,
    domain_polygon=None,
    *,
    qhull_options: str | None = None,
    dtype=np.float64,
    validate: bool = True,
) -> Mesh:
    points = _to_numpy_2d(vertices).astype(dtype)
    if points.shape[1] != 2:
        raise ValueError(f"Expected vertices to have shape (n, 2), got {points.shape}.")

    tri = _build_delaunay(points, qhull_options=qhull_options)
    simplices = tri.simplices.astype(np.int64)
    centroids = points[simplices].mean(axis=1)

    poly: np.ndarray | None = None
    if domain_polygon is None:
        mask = np.ones(points.shape[0], dtype=bool)
    else:
        poly = _to_numpy_2d(domain_polygon).astype(dtype)
        if poly.shape[1] != 2:
            raise ValueError(
                f"Expected domain_polygon to have shape (m, 2), got {poly.shape}."
            )
        mask = _points_in_polygon(points, poly)

    bbox = Bbox(
        xmin=float(points[:, 0].min()),
        xmax=float(points[:, 0].max()),
        ymin=float(points[:, 1].min()),
        ymax=float(points[:, 1].max()),
    )

    mesh = Mesh(
        n=points.shape[0],
        vertices=points,
        simplices=simplices,
        centroids=centroids,
        mask=mask,
        bbox=bbox,
        loc_domain=poly,
    )

    if validate:
        validate_non_degenerate(mesh)

    return mesh


def triangulate_from_fmesher(
    fm_vertices,
    fm_int_bndry,
    *,
    dtype=np.float64,
    validate: bool = True,
) -> Mesh:
    pts = _to_numpy_2d(fm_vertices)
    idx = np.asarray(fm_int_bndry, dtype=np.int64).reshape(-1)
    domain = pts[idx, :2]
    return triangulate(
        vertices=pts[:, :2],
        domain_polygon=domain,
        dtype=dtype,
        validate=validate,
    )


def run_fmesher(
    max_edge,
    *,
    loc_domain=None,
    loc=None,
    cutoff=None,
    offset=None,
) -> FmesherResult:
    try:
        import rpy2.robjects as ro
        from rpy2.robjects import numpy2ri
        from rpy2.robjects.packages import importr

        numpy2ri.activate()
        importr("base")
        importr("fmesher")
    except Exception as exc:
        raise ImportError(
            "run_fmesher requires rpy2 and a working R installation with fmesher."
        ) from exc

    max_edge_np = np.asarray(max_edge, dtype=float)
    if np.any(max_edge_np == 0.0):
        raise ValueError("max_edge cannot be zero.")

    ro.globalenv["max_edge"] = max_edge_np

    if loc is None:
        ro.r("loc <- NULL")
    else:
        ro.globalenv["loc"] = _to_numpy_2d(loc)
        loc_domain = None

    if loc_domain is None:
        ro.r("loc_domain <- NULL")
    else:
        ro.globalenv["loc_domain"] = _to_numpy_2d(loc_domain)

    if offset is None:
        ro.r("offset <- NULL")
    else:
        offset_np = np.asarray(offset, dtype=float)
        offset_np[offset_np == 0.0] = 1e-10
        ro.globalenv["offset"] = offset_np
        ro.r("offset <- as.numeric(offset)")

    if cutoff is None:
        ro.r("cutoff <- NULL")
    else:
        ro.globalenv["cutoff"] = np.asarray(cutoff, dtype=float)
        ro.r("cutoff <- as.numeric(cutoff)")

    if loc is None:
        ro.r(
            """
            max_edge <- as.numeric(max_edge)
            m <- fm_mesh_2d(loc.domain = loc_domain, max.edge = max_edge, cutoff = cutoff, offset = offset)
            """
        )
    else:
        ro.r(
            """
            max_edge <- as.numeric(max_edge)
            m <- fm_mesh_2d(loc = loc, max.edge = max_edge, cutoff = cutoff, offset = offset)
            """
        )

    fm_vertices = np.asarray(ro.r("m$loc"), dtype=float)
    fm_simplices = np.asarray(ro.r("m$graph$tv - 1L"), dtype=np.int64)
    try:
        fm_int_bndry = np.asarray(ro.r("m$segm$int$idx - 1L"), dtype=np.int64).reshape(
            -1
        )
    except Exception:
        fm_int_bndry = np.array([], dtype=np.int64)
    try:
        fm_ext_bndry = np.asarray(ro.r("m$segm$bnd$idx - 1L"), dtype=np.int64).reshape(
            -1
        )
    except Exception:
        fm_ext_bndry = np.array([], dtype=np.int64)

    return FmesherResult(
        fm_vertices=fm_vertices,
        fm_simplices=fm_simplices,
        fm_int_bndry=fm_int_bndry,
        fm_ext_bndry=fm_ext_bndry,
    )


def mesh_from_fmesher(
    max_edge,
    *,
    loc_domain=None,
    loc=None,
    cutoff=None,
    offset=None,
    dtype=np.float64,
    validate: bool = True,
) -> Mesh:
    fm = run_fmesher(
        max_edge=max_edge,
        loc_domain=loc_domain,
        loc=loc,
        cutoff=cutoff,
        offset=offset,
    )
    if fm.fm_int_bndry.size > 0:
        return triangulate_from_fmesher(
            fm_vertices=fm.fm_vertices,
            fm_int_bndry=fm.fm_int_bndry,
            dtype=dtype,
            validate=validate,
        )
    return triangulate(
        vertices=fm.fm_vertices[:, :2],
        dtype=dtype,
        validate=validate,
    )


def create_observation_matrix(
    mesh: Mesh,
    locs,
    *,
    qhull_options: str | None = None,
) -> SparseMatrix:
    points = _to_numpy_2d(locs).astype(mesh.vertices.dtype)
    tri = _build_delaunay(mesh.vertices, qhull_options=qhull_options)

    simplices = tri.find_simplex(points)
    if np.any(simplices < 0):
        n_outside = int(np.sum(simplices < 0))
        raise ValueError(
            f"{n_outside} observation point(s) are outside the triangulation."
        )

    transform = tri.transform[simplices]
    delta = points - transform[:, 2]
    bary_coords = np.einsum("ijk,ik->ij", transform[:, :2, :], delta)
    bary_coords = np.c_[bary_coords, 1.0 - bary_coords.sum(axis=1)]

    rows = np.repeat(np.arange(points.shape[0]), 3)
    cols = tri.simplices[simplices].ravel()
    data = bary_coords.ravel()

    return SparseMatrix.from_coo(
        data,
        rows,
        cols,
        shape=(points.shape[0], mesh.n),
    )


def plot_mesh(
    mesh: Mesh,
    weights=None,
    *,
    crop_to_domain: bool = True,
    cmap: str = "viridis",
    vmin: float | None = None,
    vmax: float | None = None,
    xlim: tuple[float, float] | None = None,
    ylim: tuple[float, float] | None = None,
    symmetric_cbar: bool = True,
    colorbar: bool = True,
    only_inside_mask: bool = False,
    title: str | None = None,
    linewidth: float = 0.6,
    save_path=None,
    show: bool = True,
) -> None:
    vertices = np.asarray(mesh.vertices)
    simplices = np.asarray(mesh.simplices)
    mask = np.asarray(mesh.mask, dtype=bool)
    if crop_to_domain and mesh.loc_domain is not None:
        domain_xlim, domain_ylim = domain_bounds(mesh)
        if xlim is None:
            xlim = domain_xlim
        if ylim is None:
            ylim = domain_ylim

    plt.figure()

    if weights is None:
        plt.triplot(
            vertices[:, 0],
            vertices[:, 1],
            simplices,
            color="black",
            linewidth=linewidth,
        )
    else:
        vals = np.asarray(weights).copy()
        if vals.ndim != 1 or vals.shape[0] != mesh.n:
            raise ValueError(f"weights must have shape ({mesh.n},), got {vals.shape}.")

        if only_inside_mask:
            vals[~mask] = np.nan

        if symmetric_cbar:
            scale_vals = (
                vals[mask] if crop_to_domain and mesh.loc_domain is not None else vals
            )
            max_abs_value = np.nanmax(np.abs(scale_vals))
            vmin, vmax = -max_abs_value, max_abs_value
        else:
            scale_vals = (
                vals[mask] if crop_to_domain and mesh.loc_domain is not None else vals
            )
            if vmin is None:
                vmin = float(np.nanmin(scale_vals))
            if vmax is None:
                vmax = float(np.nanmax(scale_vals))

        plt.tripcolor(
            vertices[:, 0],
            vertices[:, 1],
            simplices,
            vals,
            shading="gouraud",
            cmap=cmap,
            vmin=vmin,
            vmax=vmax,
        )
        if colorbar:
            plt.colorbar()

    plt.gca().set_aspect("equal", adjustable="box")
    if xlim is not None:
        plt.xlim(xlim)
    if ylim is not None:
        plt.ylim(ylim)
    if title is not None:
        plt.title(title)

    if save_path is not None:
        plt.savefig(save_path, bbox_inches="tight", pad_inches=0.01)
    if show:
        plt.show()
    else:
        plt.close()
